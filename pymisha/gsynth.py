"""Genome synthesis functions (gsynth.*)."""

from __future__ import annotations

import contextlib as _contextlib
import logging as _logging
import math as _math
import operator as _operator
import os as _os
import sys as _sys
import warnings as _warnings
import zipfile as _zipfile
from dataclasses import dataclass as _dataclass
from dataclasses import field as _field
from dataclasses import replace as _dc_replace
from typing import Any as _Any
from typing import cast

import numpy as _numpy
import pandas as _pd
import yaml as _yaml  # type: ignore[import-untyped]

from ._db_trash import _replaced_output
from ._safe_pickle import restricted_load
from ._shared import _checkroot, _config_limit, _df2pymisha, _map_forked, _pymisha
from .extract import _maybe_load_intervals_set, gextract
from .intervals import gintervals_all

_logger = _logging.getLogger(__name__)

# Canonical names: "misha" (binary), "fasta", "vector". "seq" is the
# legacy PyMisha alias for "misha".
_OUTPUT_FORMAT_ALIASES = {"misha": "misha", "seq": "misha",
                          "fasta": "fasta", "vector": "vector"}
_OUTPUT_FORMAT_CODES = {"misha": 0, "fasta": 1, "vector": 2}


def _normalize_output_format(fmt: str) -> str:
    """Map a user-supplied output_format to its canonical name.

    Accepts R-style ``"misha"``, legacy PyMisha ``"seq"``, ``"fasta"`` and
    ``"vector"``. Raises ``ValueError`` for anything else.
    """
    try:
        return _OUTPUT_FORMAT_ALIASES[fmt]
    except KeyError as exc:
        valid = ", ".join(sorted(set(_OUTPUT_FORMAT_ALIASES)))
        raise ValueError(
            f"Invalid output_format {fmt!r}; expected one of: {valid}"
        ) from exc


def _stat_or_none(path: str) -> _os.stat_result | None:
    try:
        return _os.stat(path)
    except (OSError, ValueError):
        return None


def _check_not_db_file(output: str, output_format: str) -> None:
    """Raise when *output*, or the .fai the FASTA writer puts next to it, is a file of the
    working database: one of its sequence files (for a FASTA genome, the FASTA and its .fai)
    or its chrom_sizes.txt (R's .gsynth_check_not_db_file). Files are compared by device and
    inode, so a link or another spelling of the path is caught too. Nothing is opened or
    changed."""
    from . import _shared

    paths = [output, output + ".fai"] if output_format == "fasta" else [output]
    outs = [(path, st) for path in paths if (st := _stat_or_none(path)) is not None]
    if not outs:
        return
    groot = str(_shared._GROOT)
    seq_dir = _os.path.join(groot, "seq")
    chrom_sizes = _os.path.join(groot, "chrom_sizes.txt")
    targets = [_os.path.realpath(path) for path, _ in outs]
    # Outside the sequence directory an output can only be chrom_sizes.txt, the FASTA or index of a
    # FASTA genome, or the target of a sequence file that is a link of the same name. Every file
    # of the sequence directory is compared only for an output in it or with other hard links.
    names = dict.fromkeys(["genome.fa", "genome.fa.fai", *(_os.path.basename(path) for path, _ in outs),
                           *map(_os.path.basename, targets)])
    db_files = [chrom_sizes, *(_os.path.join(seq_dir, name) for name in names)]
    in_seq = _os.path.realpath(seq_dir) + _os.sep
    if any(t.startswith(in_seq) for t in targets) or any(st.st_nlink > 1 for _, st in outs):
        db_files = [chrom_sizes, *(_os.path.join(d, f) for d, _, files in _os.walk(seq_dir) for f in files)]
    db_ids: dict[tuple[int, int], str] = {}
    for db_file in db_files:
        st = _stat_or_none(db_file)
        if st is not None:
            db_ids.setdefault((st.st_dev, st.st_ino), db_file)
    for _, st in outs:
        hit = db_ids.get((st.st_dev, st.st_ino))
        if hit is not None:
            if _os.path.islink(hit):
                hit = _os.path.realpath(hit)
            raise ValueError(f"Cannot write the output to {output}: it would overwrite {hit}, a file of the "
                             "current database")


@_contextlib.contextmanager
def _output_files(output: str | None, output_format: str, index: bool = True) -> _Any:
    """Where a gsynth function writes: yields (format code, output file, its .fai file), the files
    under temporary names that are renamed when the block completes, so that a call that fails
    leaves what was at *output* as it was. Without an output the format is "vector". The .fai name is
    empty for a format other than "fasta", and with *index* False."""
    if output is None or output_format == "vector":
        yield _OUTPUT_FORMAT_CODES["vector"], "", ""
        return
    path = str(output)
    parent = _os.path.dirname(path)
    if parent:
        _os.makedirs(parent, exist_ok=True)
    with _replaced_output(path) as out:
        try:
            if output_format == "fasta" and index:
                with _replaced_output(path + ".fai") as fai:
                    try:
                        yield _OUTPUT_FORMAT_CODES[output_format], out, fai
                    except _pymisha.error as exc:
                        exc.args = tuple(str(a).replace(fai, path + ".fai") for a in exc.args)
                        raise
            else:
                yield _OUTPUT_FORMAT_CODES[output_format], out, ""
        except _pymisha.error as exc:    # name the output, not its temporary name
            exc.args = tuple(str(a).replace(out, path) for a in exc.args)
            raise


def _int_seed(seed: _Any) -> int | None:
    """*seed* as an int of 64 bits (60427.0 is 60427), None as it is."""
    if seed is None:
        return None
    try:
        value = _operator.index(seed)
    except TypeError:
        if not isinstance(seed, (float, _numpy.floating)) or not float(seed).is_integer():
            raise TypeError(f"seed must be an integer, got {seed!r}") from None
        value = int(seed)
    if not -2**63 <= value < 2**63:
        raise ValueError(f"seed must be an integer of at most 64 bits, got {seed!r}")
    return value


# ---------------------------------------------------------------------------
# Model dataclass
# ---------------------------------------------------------------------------

@_dataclass
class GsynthModel:
    """Trained stratified Markov model for genome synthesis.

    Stores the transition probabilities (as CDFs) for a k-th order Markov
    chain, optionally stratified by one or more genomic track dimensions.
    Each of the ``4^k`` possible k-mer contexts maps to a probability
    distribution over the four nucleotides (A, C, G, T), independently for
    every flat bin in the stratification grid.  The model is created by
    :func:`gsynth_train` and consumed by :func:`gsynth_sample`.

    Attributes
    ----------
    k : int
        Markov order (context length).  Default 5 for backward compatibility.
    n_dims : int
        Number of stratification dimensions.
    dim_sizes : list of int
        Number of bins per dimension.
    dim_specs : list of dict
        Per-dimension specification (expr, breaks, num_bins, bin_map).
    total_bins : int
        Product of all dim_sizes (total flat bins).
    model_data : dict
        Contains ``'counts'`` (list of 2-D arrays, one per flat bin, shape
        ``(4^k, 4)``) and ``'cdf'`` (same layout, cumulative probabilities).
    total_kmers : int
        Total k-mers counted during training.
    per_bin_kmers : numpy.ndarray
        K-mers per flat bin.
    min_obs : int
        Bins with fewer k-mers than this are sparse: their CDF is NaN.
    sparse_bins : numpy.ndarray
        1-based flat bins with fewer than ``min_obs`` k-mers (read-only).
    sparse_coords : pandas.DataFrame or None
        The 1-based bin of each sparse bin in every dimension, one column per
        ``expr``; only for models with 2+ dimensions and 1 to 50 sparse bins,
        else None (read-only).
    total_masked : int
        Positions skipped due to mask.
    total_n : int
        Positions skipped due to N bases.
    pseudocount : float
        Pseudocount used for CDF normalization (Dirichlet concentration
        ``alpha``).
    prior_mode : str
        How the per-bin Dirichlet prior was chosen during training.
        One of ``"marginal"``, ``"uniform"``, ``"global"``, or
        ``"explicit"``.
    prior_matrix : numpy.ndarray or None
        Resolved per-bin prior, shape ``(total_bins, 4)``. Each row sums
        to 1. :func:`gsynth_load` gives a model saved without a prior a
        uniform one (0.25 each), as R misha does; ``None`` means uniform
        too.
    marginal_fallbacks : int
        Number of bins whose posterior was forced back to uniform
        (``prior_mode='marginal'`` and a bin had zero observations).

    See Also
    --------
    gsynth_train : Create a ``GsynthModel`` from genome sequences.
    gsynth_sample : Generate synthetic sequences from a model.
    gsynth_save : Persist a model to disk.
    gsynth_load : Restore a model from disk.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> model = pm.gsynth_train()
    >>> model.n_dims
    0
    >>> model.total_bins
    1
    """

    k: int = 5
    n_dims: int = 0
    dim_sizes: list[int] = _field(default_factory=list)
    dim_specs: list[dict[str, _Any]] = _field(default_factory=list)
    total_bins: int = 0
    model_data: dict[str, _Any] = _field(default_factory=dict)
    total_kmers: int = 0
    per_bin_kmers: _Any = None  # numpy array
    total_masked: int = 0
    total_n: int = 0
    pseudocount: float = 1.0
    min_obs: int = 0
    iterator: int | None = None
    prior_mode: str = "uniform"
    prior_matrix: _Any = None  # numpy array (total_bins, 4) or None
    marginal_fallbacks: int = 0

    @property
    def num_kmers(self) -> int:
        """Number of k-mer contexts (4^k)."""
        return int(4 ** self.k)

    @property
    def sparse_bins(self) -> _numpy.ndarray:
        """1-based flat bins with fewer than ``min_obs`` k-mers."""
        if self.per_bin_kmers is None:
            return _numpy.array([], dtype=_numpy.int64)
        return _numpy.flatnonzero(_numpy.asarray(self.per_bin_kmers) < self.min_obs) + 1

    @property
    def sparse_coords(self) -> _pd.DataFrame | None:
        """The 1-based per-dimension bins of ``sparse_bins`` (2+ dimensions, 1-50 sparse bins)."""
        sb = self.sparse_bins
        if self.n_dims < 2 or not 0 < len(sb) <= 50:
            return None
        coords = _numpy.unravel_index(sb - 1, self.dim_sizes, order="F")  # first dim fastest
        return _pd.DataFrame(_numpy.column_stack(coords) + 1,
                             columns=[s["expr"] for s in self.dim_specs])

    def __repr__(self) -> str:
        lines = [
            f"Synthetic Genome Markov-{self.k} Model",
            f"  Markov order: {self.k}",
            f"  Dimensions: {self.n_dims}",
            f"  Total bins: {self.total_bins}",
            f"  Dim sizes:  {self.dim_sizes}",
            f"  Total k-mers: {self.total_kmers:,}",
            f"  Masked positions: {self.total_masked:,}",
            f"  N positions: {self.total_n:,}",
            f"  Pseudocount: {self.pseudocount}",
        ]
        if self.min_obs > 0:
            lines.append(f"  Min observations: {self.min_obs}")
        sparse = self.sparse_bins
        if len(sparse) > 0:
            lines.append(f"  Sparse bins (< {self.min_obs} obs): {len(sparse)} bins marked as NA")
            if len(sparse) <= 10:
                lines.append(f"    Bin indices: {', '.join(str(b) for b in sparse)}")
        prior_line = f"  Prior: {self.prior_mode}"
        if self.prior_matrix is not None:
            mean_pi = _numpy.asarray(self.prior_matrix).mean(axis=0)
            prior_line += (
                f" (mean pi: A={mean_pi[0]:.3f} C={mean_pi[1]:.3f} "
                f"G={mean_pi[2]:.3f} T={mean_pi[3]:.3f})"
            )
        if self.marginal_fallbacks > 0:
            prior_line += (
                f"; {self.marginal_fallbacks} bin(s) fell back to uniform"
            )
        lines.append(prior_line)
        for i, spec in enumerate(self.dim_specs):
            lines.append(f"  Dim {i + 1}: expr='{spec.get('expr', '')}', "
                         f"bins={spec.get('num_bins', '?')}")
        return "\n".join(lines)


def _find_bins(values: _numpy.ndarray, breaks: _numpy.ndarray) -> _numpy.ndarray:
    """0-based bins of *values* as R's ``findInterval(rightmost.closed = TRUE)``.

    Bins are ``[breaks[i], breaks[i+1])`` and the last one is closed on both ends, so a value
    equal to ``breaks[0]`` is in bin 0 (unlike gdist's ``(b_i, b_{i+1}]``). Values outside
    the breaks and NaN get -1.
    """
    idx = _numpy.searchsorted(breaks, values, side="right") - 1
    idx[values == breaks[-1]] = len(breaks) - 2
    idx[idx >= len(breaks) - 1] = -1  # above the last break, or NaN (sorted last)
    return idx.astype(_numpy.int32)


# ---------------------------------------------------------------------------
# gsynth_bin_map — pure Python
# ---------------------------------------------------------------------------

def gsynth_bin_map(breaks: list[float] | _numpy.ndarray, merge_ranges: list[dict[str, _Any]]) -> _numpy.ndarray:
    """Compute bin mapping for merging sparse bins.

    Converts value-based merge specifications into an integer index array that
    redirects source bins to target bins. This is useful when certain
    stratification bins have too few observations to learn reliable transition
    probabilities -- their counts can be folded into a neighbouring,
    better-populated bin.

    Parameters
    ----------
    breaks : array-like
        Sorted bin boundaries (length = ``num_bins + 1``).
    merge_ranges : list of dict
        Each dict has:

        - ``"from"`` : float or tuple of (lo, hi) -- source value or range to
          remap.  A scalar ``v`` is shorthand for ``(v, inf)``.
        - ``"to"`` : tuple of (lo, hi) or float -- the bin that receives the
          merged counts: its two breaks, or a single value the bin holds.

    Returns
    -------
    numpy.ndarray
        Integer array of length ``num_bins``, where ``bin_map[i]`` is the
        0-based target bin index for source bin ``i``.  Unmapped bins map to
        themselves (identity).

    Raises
    ------
    ValueError
        If *breaks* has fewer than 2 elements, an entry lacks ``"from"`` or
        ``"to"``, a ``"to"`` range is not a bin of *breaks* (within 1e-10), or
        a single ``"to"`` value is outside *breaks*.

    See Also
    --------
    gsynth_train : Accepts ``bin_merge`` specifications per dimension.

    Examples
    --------
    >>> from pymisha import gsynth_bin_map
    >>> breaks = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    >>> gsynth_bin_map(breaks, [{"from": (0.4, 0.5), "to": (0.3, 0.4)}])
    array([0, 1, 2, 3, 3], dtype=int32)

    Multiple merges -- fold both tails into the centre:

    >>> breaks = [0.0, 0.25, 0.5, 0.75, 1.0]
    >>> gsynth_bin_map(breaks, [
    ...     {"from": (0.0, 0.25), "to": (0.25, 0.5)},
    ...     {"from": (0.75, 1.0), "to": (0.5, 0.75)},
    ... ])
    array([1, 1, 2, 2], dtype=int32)
    """
    breaks = _numpy.asarray(breaks, dtype=float)
    num_bins = len(breaks) - 1
    if num_bins < 1:
        raise ValueError("breaks must have at least 2 elements")

    bin_map = _numpy.arange(num_bins, dtype=_numpy.int32)

    for spec in merge_ranges:
        if not isinstance(spec, dict) or spec.get("from") is None or spec.get("to") is None:
            raise ValueError("Each merge_ranges entry must be a dict with 'from' and 'to' keys")
        from_val, to_val = spec["from"], spec["to"]

        # Determine target bin
        if _numpy.isscalar(to_val):  # the bin holding the value; the last bin is closed
            to_lo = float(to_val)  # type: ignore[arg-type]
            if not breaks[0] <= to_lo <= breaks[-1]:
                raise ValueError(f"Target value {to_lo:g} is outside the breaks")
            target_bin = min(int(_numpy.searchsorted(breaks, to_lo, side="right")) - 1, num_bins - 1)
        else:
            if len(to_val) != 2:
                raise ValueError("'to' must be a single value or a (lo, hi) range")
            to_lo, to_hi = float(to_val[0]), float(to_val[1])
            # R's tolerance; == for the infinite breaks
            same_lo, same_hi = ((breaks == v) | (_numpy.abs(breaks - v) < 1e-10) if _numpy.isfinite(v)
                                else breaks == v for v in (to_lo, to_hi))
            found = _numpy.flatnonzero(same_lo[:-1] & same_hi[1:])
            if not len(found):
                raise ValueError(f"Target range ({to_lo:g}, {to_hi:g}) does not match any bin defined by breaks")
            target_bin = int(found[0])

        # Determine source bins
        if _numpy.isscalar(from_val):
            from_lo = float(from_val)  # type: ignore[arg-type]
            from_hi = float("inf")
        else:
            from_lo, from_hi = float(from_val[0]), float(from_val[1])

        # Map source bins to target
        for i in range(num_bins):
            bin_lo = breaks[i]
            bin_hi = breaks[i + 1]
            bin_mid = (bin_lo + bin_hi) / 2.0
            if from_lo <= bin_mid <= from_hi:
                bin_map[i] = target_bin

    return bin_map


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

# Sentinel passed to the C++ backend when no iterator constraint applies
# (0D models, gsynth_random, legacy models). Equals INT64_MAX, which makes
# `pos < bin_start + iter_size` true for every reachable position.
def _resolve_iter_size(iterator: int) -> int:
    """An iterator as the positive int it must be."""
    iter_int = int(iterator)
    if iter_int <= 0:
        raise ValueError(f"iterator must be a positive integer, got {iter_int}")
    return iter_int


def _canonic_keep_touching(intervals: _pd.DataFrame) -> _pd.DataFrame:
    """*intervals* with overlapping intervals unified, touching ones kept apart (R's
    ``gintervals.canonic(intervals, unify_touching_intervals = FALSE)``)."""
    from .intervals import gintervals_canonic

    if not isinstance(intervals, _pd.DataFrame) or not len(intervals):
        return intervals
    res = gintervals_canonic(intervals, unify_touching_intervals=False)
    if res is None:
        return intervals
    res = res.reset_index(drop=True)
    res.attrs = {}
    return res


def _implicit_binsize(exprs: list[str]) -> int | None:
    """The bin size of the iterator that *exprs* imply when no iterator is given (that of
    their dense tracks), or None when that iterator is not a fixed-bin one (R's
    C_gsynth_implicit_binsize). As gextract, physical tracks set it when the expressions hold
    any; otherwise the sources of their virtual tracks do."""
    from . import _shared
    from .expr import _parse_expr_vars
    from .extract import _infer_iterator_from_vtracks
    from .tracks import _track_core_info

    track_names = _shared._track_names_set()
    vtrack_names = set(_shared._VTRACKS)
    tracks: set[str] = set()
    vtracks: set[str] = set()
    for e in exprs:
        _, expr_tracks, expr_vtracks, _ = _parse_expr_vars(e, track_names, vtrack_names)
        tracks.update(expr_tracks)
        vtracks.update(expr_vtracks)
    if tracks:
        sizes = set()
        for track in tracks:
            info = _track_core_info(track, brief=True)
            bs = info.get("bin_size") or info.get("bin.size")
            if info.get("type") != "dense" or bs is None:
                return None
            sizes.add(int(float(bs)))
        return sizes.pop() if len(sizes) == 1 else None
    if vtracks:
        it = _infer_iterator_from_vtracks(vtracks)
        return it if isinstance(it, int) and not isinstance(it, bool) else None
    return None


def _model_iterator(model: GsynthModel, iterator: int | None = None, hint: str = "") -> int:
    """The iterator of a model, for gsynth_sample and gsynth_score."""
    if iterator is None:
        iterator = model.iterator
    if iterator is None:
        raise ValueError(
            "The model has no iterator: it was trained without an explicit iterator, or saved by "
            "a version of gsynth_save that did not store it. Set it to the iterator used in "
            f"gsynth_train (e.g. model.iterator = 200){hint}."
        )
    return _resolve_iter_size(iterator)


def _compute_flat_indices(
    per_dim_indices: _numpy.ndarray,
    dim_sizes: list[int] | _numpy.ndarray,
) -> _numpy.ndarray:
    """Flatten per-dimension 1-based bin indices to 1-based flat indices.

    Matches R ``.compute_flat_indices`` semantics. Strides are
    ``(1, s0, s0*s1, ..., s0*s1*...*s_{n-2})``: dimension 0 is
    fastest-varying (column-major).
    Rows containing any sentinel ``-1`` propagate to ``-1`` in the output.

    Parameters
    ----------
    per_dim_indices : ndarray, shape (n_positions, n_dims)
        1-based per-dimension bin indices. Any value ``< 1`` is treated
        as invalid (``-1`` is the canonical sentinel; ``0`` also works).
    dim_sizes : list[int]
        Number of bins in each dimension.

    Returns
    -------
    ndarray, shape (n_positions,)
        1-based flat indices. ``-1`` where any dimension was invalid.
    """
    per_dim = _numpy.asarray(per_dim_indices, dtype=_numpy.int64)
    if per_dim.ndim == 1:
        per_dim = per_dim.reshape(-1, 1)
    n_positions, n_dims = per_dim.shape
    if n_dims != len(dim_sizes):
        raise ValueError(
            f"per_dim_indices has {n_dims} columns but dim_sizes has {len(dim_sizes)} entries"
        )

    flat = _numpy.full(n_positions, -1, dtype=_numpy.int64)
    valid = (per_dim >= 1).all(axis=1)
    if not valid.any():
        return flat

    sizes = _numpy.asarray(dim_sizes, dtype=_numpy.int64)
    # strides = (1, s0, s0*s1, ...)
    strides = _numpy.concatenate(([1], _numpy.cumprod(sizes[:-1]))).astype(_numpy.int64)
    valid_per_dim = per_dim[valid]
    # flat_1based = sum((idx_d - 1) * stride_d) + 1
    flat_valid = (valid_per_dim - 1) @ strides + 1
    flat[valid] = flat_valid
    return flat


def _cell_merge_normalize(
    cell_merge: _Any,
    n_dims: int,
) -> list[dict[str, list[float]]]:
    """Normalize cell_merge user input to a list-of-dicts canonical form.

    Accepts None / empty list / list-of-dicts / pandas DataFrame.
    Mirrors R synth.R .cell_merge_normalize.
    """
    if cell_merge is None:
        return []
    if isinstance(cell_merge, list) and len(cell_merge) == 0:
        return []

    if isinstance(cell_merge, _pd.DataFrame):
        from_cols = [f"from_{d}" for d in range(1, n_dims + 1)]
        to_cols = [f"to_{d}" for d in range(1, n_dims + 1)]
        missing = [c for c in from_cols + to_cols if c not in cell_merge.columns]
        if missing:
            raise ValueError(
                f"cell_merge DataFrame missing required columns: {', '.join(missing)}"
            )
        out: list[dict[str, list[float]]] = []
        for _, row in cell_merge.iterrows():
            out.append({
                "from": [float(row[c]) for c in from_cols],
                "to": [float(row[c]) for c in to_cols],
            })
        return out

    if not isinstance(cell_merge, list):
        raise ValueError("cell_merge must be a list of entries or a DataFrame")

    out_list: list[dict[str, list[float]]] = []
    for i, entry in enumerate(cell_merge, start=1):
        if not isinstance(entry, dict) or "from" not in entry or "to" not in entry:
            raise ValueError(
                f"cell_merge entry {i} must be a dict with 'from' and 'to' keys"
            )
        try:
            from_vec = list(entry["from"])
            to_vec = list(entry["to"])
        except TypeError as exc:
            raise ValueError(
                f"cell_merge entry {i}: 'from' and 'to' must each have length {n_dims} (n_dims)"
            ) from exc
        if len(from_vec) != n_dims or len(to_vec) != n_dims:
            raise ValueError(
                f"cell_merge entry {i}: 'from' and 'to' must each have length {n_dims} (n_dims)"
            )
        out_list.append({"from": [float(x) for x in from_vec], "to": [float(x) for x in to_vec]})
    return out_list


def _cell_merge_sample_bin_maps(
    model: _Any,
    bin_merge: list[_Any] | None,
) -> list[_numpy.ndarray]:
    """Compute sample-time per-dim bin_maps honouring optional bin_merge overrides.

    Mirrors R synth.R .cell_merge_sample_bin_maps. Each element is a length-num_bins
    1-based bin_map (input bin -> target bin).
    """
    n_dims = model.n_dims
    if bin_merge is not None and (not isinstance(bin_merge, list) or len(bin_merge) != n_dims):
        raise ValueError(
            f"bin_merge must be a list with {n_dims} elements (one per dimension)"
        )

    out: list[_numpy.ndarray] = []
    for d in range(n_dims):
        spec = model.dim_specs[d]
        dim_merge = None if bin_merge is None else bin_merge[d]
        if dim_merge is None:
            # Pymisha stores bin_map as 0-based (gsynth_bin_map output) when a
            # training-time bin_merge was given, else None (no remap). Either
            # way, convert to a 1-based identity-or-remap map of length num_bins.
            stored = spec.get("bin_map")
            num_bins = int(spec["num_bins"])
            if stored is None:
                out.append(_numpy.arange(1, num_bins + 1, dtype=_numpy.int64))
            else:
                out.append(_numpy.asarray(stored, dtype=_numpy.int64) + 1)
        else:
            # gsynth_bin_map returns a 0-based map of length num_bins;
            # we want 1-based to match R semantics inside cell_merge.
            bm_0based = gsynth_bin_map(spec["breaks"], dim_merge)
            bm_1based = _numpy.asarray(bm_0based, dtype=_numpy.int64) + 1
            out.append(bm_1based)
    return out


def gsynth_cell_merge(
    model: GsynthModel,
    cell_merge: list[dict[str, _Any]] | _pd.DataFrame,
    bin_merge: list[_Any] | None = None,
) -> _pd.DataFrame:
    """Resolve per-joint-cell CDF redirects to flat indices.

    Each ``cell_merge`` entry redirects one source training cell (joint
    Cartesian position across all stratification dimensions) to a target
    training cell whose Cartesian position cannot be expressed as a per-axis
    merge. Use with :func:`gsynth_sample` (``cell_merge=`` argument) to
    redirect under-trained joint cells to a nearest-sufficient neighbor at
    sample time, without retraining.

    Parameters
    ----------
    model : GsynthModel
        Trained stratified model (``n_dims >= 1``).
    cell_merge : list[dict] or DataFrame
        Each entry has ``from`` and ``to`` keys, each a length-``n_dims``
        vector in value space. DataFrame form expects columns
        ``from_1, to_1, ..., from_<n_dims>, to_<n_dims>``.
    bin_merge : list, optional
        Sample-time bin_merge override (same shape as
        :func:`gsynth_sample`'s ``bin_merge``). Source/target values are
        looked up after applying these per-dim merges, so coordinates
        reference the cells whose CDFs actually exist at sample time.

    Returns
    -------
    DataFrame
        One row per redirect with columns
        ``source_flat, target_flat, from_1, to_1, ..., from_<n_dims>, to_<n_dims>``.
        ``source_flat`` / ``target_flat`` are 1-based flat indices into
        ``model.model_data['cdf']``.

    Raises
    ------
    TypeError
        If ``model`` is not a :class:`GsynthModel`.
    ValueError
        On 0D model, malformed ``cell_merge``, or out-of-range values.

    See Also
    --------
    gsynth_sample : Applies the redirect via ``cell_merge=``.
    gsynth_bin_map : Per-axis bin merging.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> model = pm.gsynth_train({"expr": "dense_track", "breaks": [0, 0.05, 0.1, 0.2, 1]},
    ...                         iterator=200)
    >>> pm.gsynth_cell_merge(model, [{"from": [0.15], "to": [0.07]}])
       source_flat  target_flat  from_1  to_1
    0            3            2       3     2
    """
    if not isinstance(model, GsynthModel):
        raise TypeError("model must be a GsynthModel")
    n_dims = model.n_dims
    if n_dims is None or n_dims < 1:
        raise ValueError("gsynth_cell_merge requires a stratified model (n_dims >= 1)")

    entries = _cell_merge_normalize(cell_merge, n_dims)
    cols = ["source_flat", "target_flat"]
    for d in range(1, n_dims + 1):
        cols.extend([f"from_{d}", f"to_{d}"])

    if not entries:
        empty = {c: _pd.Series(dtype="int64") for c in cols}
        return _pd.DataFrame(empty, columns=cols)

    sample_bin_maps = _cell_merge_sample_bin_maps(model, bin_merge)
    dim_sizes = list(model.dim_sizes)

    n_entries = len(entries)
    source_dims = _numpy.full((n_entries, n_dims), -1, dtype=_numpy.int64)
    target_dims = _numpy.full((n_entries, n_dims), -1, dtype=_numpy.int64)

    for d in range(n_dims):
        spec = model.dim_specs[d]
        breaks = _numpy.asarray(spec["breaks"], dtype=float)
        num_bins = int(spec["num_bins"])

        from_vals = _numpy.array([e["from"][d] for e in entries], dtype=float)
        to_vals = _numpy.array([e["to"][d] for e in entries], dtype=float)

        # 1-based bins; 0 = outside the breaks
        from_bins = _find_bins(from_vals, breaks).astype(_numpy.int64) + 1
        to_bins = _find_bins(to_vals, breaks).astype(_numpy.int64) + 1

        bad_from = (from_bins < 1) | (from_bins > num_bins)
        bad_to = (to_bins < 1) | (to_bins > num_bins)
        if bad_from.any():
            bad = _numpy.where(bad_from)[0] + 1
            raise ValueError(
                f"cell_merge: 'from' values out of range in dimension {d + 1} "
                f"(entries {', '.join(str(int(x)) for x in bad)})"
            )
        if bad_to.any():
            bad = _numpy.where(bad_to)[0] + 1
            raise ValueError(
                f"cell_merge: 'to' values out of range in dimension {d + 1} "
                f"(entries {', '.join(str(int(x)) for x in bad)})"
            )

        # Remap through sample-time bin_map (1-based -> 1-based).
        bm = sample_bin_maps[d]  # 1-based length-num_bins
        source_dims[:, d] = bm[from_bins - 1]
        target_dims[:, d] = bm[to_bins - 1]

    source_flat = _compute_flat_indices(source_dims, dim_sizes)
    target_flat = _compute_flat_indices(target_dims, dim_sizes)

    out = {
        "source_flat": source_flat.astype(_numpy.int64),
        "target_flat": target_flat.astype(_numpy.int64),
    }
    for d in range(n_dims):
        out[f"from_{d + 1}"] = source_dims[:, d].astype(_numpy.int64)
        out[f"to_{d + 1}"] = target_dims[:, d].astype(_numpy.int64)
    return _pd.DataFrame(out, columns=cols)


def _nan_cdf_bins(cdf_list: list[_numpy.ndarray]) -> _numpy.ndarray:
    """1-based flat bins whose CDF is NaN: the sparse bins, for gsynth_sample as for gsynth_score."""
    return _numpy.array([b + 1 for b, c in enumerate(cdf_list) if _is_nan_cdf(c)], dtype=_numpy.int64)


def _is_nan_cdf(cdf: _numpy.ndarray) -> bool:
    """Whether every row of a bin's CDF is NaN. The last column is 1 also in a NaN row that
    training left (with pseudocount=0, a context the bin does not have), and a bin that lacks
    only some contexts is not sparse."""
    return bool(_numpy.isnan(cdf[:, 0]).all())


def _apply_cell_merge_to_cdf_list(
    model: GsynthModel,
    cell_merge: list[dict[str, _Any]] | _pd.DataFrame | None,
    bin_merge: list[_Any] | None,
    sparse: _numpy.ndarray,
) -> list[_numpy.ndarray]:
    """Return the cdf_list to sample from: *sparse* bins uniform, contexts a bin does not have
    marginal, then cell_merge redirects applied.

    Always returns a shallow copy of ``model.model_data["cdf"]`` so the model
    is never mutated.

    Emits warnings for:

    - self-redirects (``source_flat == target_flat``) -- dropped
    - duplicate source cells across entries -- last entry wins
    - a target cell that is a sparse bin
    """
    cdf_list = list(model.model_data["cdf"])
    # Sparse bins (NaN CDF) are sampled uniformly: from a NaN row the C++ sampler would draw only T.
    # All of them, not only those hit as R does, so a sparse cell_merge target is uniform too.
    # Unlike R, a bin of fewer than min_obs k-mers whose CDF gsynth_forbid_kmer rebuilt is not
    # uniform, so the forbidden k-mer stays out of it.
    if len(sparse) > 0:
        uniform = _numpy.tile([0.25, 0.5, 0.75, 1.0], (model.num_kmers, 1))
        for b in sparse:
            cdf_list[b - 1] = uniform
    # A context a bin does not have (a NaN row, with pseudocount=0) is reached from the bases drawn
    # without one: the base after it is drawn from the marginal too, else it would always be T
    unseen = [_numpy.isnan(c).any(axis=1) for c in cdf_list]
    if any(rows.any() for rows in unseen):
        marginal = _marginal_cdf(model)
        if marginal is None:
            marginal = _numpy.array([0.25, 0.5, 0.75, 1.0])
        cdf_list = [_numpy.where(rows[:, None], marginal, c) for rows, c in zip(unseen, cdf_list, strict=True)]
    if cell_merge is None:
        return cdf_list

    resolved = gsynth_cell_merge(model, cell_merge, bin_merge=bin_merge)
    if len(resolved) == 0:
        return cdf_list

    # Drop self-redirects.
    self_mask = resolved["source_flat"] == resolved["target_flat"]
    if self_mask.any():
        _warnings.warn(
            f"cell_merge: dropped {int(self_mask.sum())} self-redirect(s)",
            UserWarning,
            stacklevel=3,
        )
        resolved = resolved[~self_mask]

    if resolved["target_flat"].isin(sparse).any():
        _warnings.warn(
            "cell_merge: at least one target cell is itself a sparse bin (uniform fallback).",
            UserWarning,
            stacklevel=3,
        )

    # Duplicate source -> last entry wins.
    dup_mask = resolved["source_flat"].duplicated(keep="last")
    if dup_mask.any():
        _warnings.warn(
            f"cell_merge: duplicate source cell in {int(dup_mask.sum())} entr(ies); "
            "later entries win",
            UserWarning,
            stacklevel=3,
        )
        resolved = resolved[~dup_mask]

    # Apply redirects: source/target are 1-based.
    for _, row in resolved.iterrows():
        src = int(row["source_flat"]) - 1
        tgt = int(row["target_flat"]) - 1
        cdf_list[src] = cdf_list[tgt]

    return cdf_list


def _extract_bin_data(
    dim_specs: list[dict[str, _Any]],
    intervals: _pd.DataFrame | None,
    iterator: int | None,
    sample_bin_merge: list[_Any] | None = None,
    device: _Any = None,
) -> tuple[
    _numpy.ndarray, _numpy.ndarray, _numpy.ndarray, list[float], _numpy.ndarray | None, list[int],
    _numpy.ndarray, _numpy.ndarray,
]:
    """Extract track values and compute flat bin indices.

    Parameters
    ----------
    dim_specs : list of dict
        Per-dimension specification from the model.
    intervals : DataFrame
        Genomic intervals.
    iterator : int or None
        Iterator bin size.
    sample_bin_merge : list or None
        Optional sampling-time bin merge overrides, one per dimension.
        Each element is either ``None`` (use training-time bin_merge) or
        a list of merge-range dicts passed to :func:`gsynth_bin_map`.
    device : str, torch.device or None
        Evaluate the expressions with torch on this device (``gextract(device=)``); an
        expression it does not support is evaluated by :func:`gextract`.

    Returns
    -------
    bin_indices : numpy.ndarray (int32)
        Flat bin index per iterator position.
    iter_starts : numpy.ndarray (int64)
        Start position per iterator position.
    iter_chroms : numpy.ndarray (int32)
        Chrom index per iterator position.
    breaks : list of float
        Flat bin boundaries for the C++ layer (num_bins+1).
    bin_map : numpy.ndarray or None
        Combined bin mapping for the C++ layer, or None.
    dim_sizes : list of int
        Number of bins per dimension.
    iter_ends : numpy.ndarray (int64)
        End position per iterator position.
    iter_ivids : numpy.ndarray (int32)
        The row of *intervals* (0-based) each iterator position belongs to.
    """
    if not dim_specs:
        # 0D model: single bin
        _checkroot()
        all_intervals = intervals if intervals is not None else gintervals_all()
        bin_indices = _numpy.zeros(len(all_intervals), dtype=_numpy.int32)
        iter_starts = all_intervals["start"].to_numpy(dtype=_numpy.int64)

        # Resolve chromids via misha's internal chromkey order (same approach as
        # the multi-D branch below). Previously iter_chroms was hardcoded to
        # zero, so the C++ backend (PMGsynth.cpp) would route every iterator
        # entry to chrom_bins[0] and leave chrom_bins[c] empty for every other
        # chromosome. Intervals on any chromosome other than chromkey ID 0 were
        # then silently dropped in training (no k-mers counted) and fell back
        # to uniform random sampling instead of using the trained Markov CDF.
        all_chroms = gintervals_all()
        chrom_to_id = {str(name): i for i, name in enumerate(all_chroms["chrom"])}
        iter_chroms = _numpy.array(
            [chrom_to_id.get(str(c), -1) for c in all_intervals["chrom"]],
            dtype=_numpy.int32,
        )
        # every position is in the single bin, whatever the iterator: each interval is one bin
        iter_ends = all_intervals["end"].to_numpy(dtype=_numpy.int64)
        iter_ivids = _numpy.arange(len(all_intervals), dtype=_numpy.int32)
        return bin_indices, iter_starts, iter_chroms, [0.0, 1.0], None, [1], iter_ends, iter_ivids

    # Extract track values for each dimension
    dim_data = []
    dim_sizes = []

    for d_idx, spec in enumerate(dim_specs):
        expr = spec["expr"]
        breaks = _numpy.asarray(spec["breaks"], dtype=float)
        n_bins = len(breaks) - 1
        dim_sizes.append(n_bins)

        # Extract track values using the iterator
        df = None
        if device is not None:
            try:
                df = gextract(expr, intervals=intervals, iterator=iterator, device=device)
            except NotImplementedError:
                device = None
        if device is None:
            df = gextract(expr, intervals=intervals, iterator=iterator)
        if df is None or len(df) == 0:
            raise ValueError(f"No data extracted for expression '{expr}'")

        # Get values column (last non-interval column)
        val_cols = [c for c in df.columns if c not in {"chrom", "start", "end", "intervalID"}]
        if not val_cols:
            raise ValueError(f"No value column in extraction for '{expr}'")
        values = df[val_cols[0]].to_numpy(dtype=float)

        bin_idx = _find_bins(values, breaks)

        # A sample-time bin_merge replaces the training-time bin_map (0-based; None = no
        # merging), which a loaded model keeps without its bin_merge.
        if sample_bin_merge is not None and d_idx < len(sample_bin_merge) and sample_bin_merge[d_idx] is not None:
            bm = gsynth_bin_map(breaks, sample_bin_merge[d_idx]) if sample_bin_merge[d_idx] else None
        else:
            bm = spec.get("bin_map")
        if bm is not None:
            bm = _numpy.asarray(bm, dtype=_numpy.int64)
            valid = bin_idx >= 0
            bin_idx[valid] = bm[bin_idx[valid]]

        dim_data.append({
            "bin_idx": bin_idx,
            "n_bins": n_bins,
            "starts": df["start"].to_numpy(dtype=_numpy.int64),
            "ends": df["end"].to_numpy(dtype=_numpy.int64),
            "ivids": df["intervalID"].to_numpy(dtype=_numpy.int64) - 1,
            "chroms": df["chrom"].to_numpy(),
        })

    # Compute flat bin index: idx = d0 + d0_size * (d1 + d1_size * d2 ...)
    n = len(dim_data[0]["bin_idx"])
    flat_idx = _numpy.zeros(n, dtype=_numpy.int64)
    global_valid = _numpy.ones(n, dtype=bool)
    total_bins = 1
    for _i, dd in enumerate(dim_data):
        if len(dd["bin_idx"]) != n:
            raise ValueError("All dimensions must extract the same number of positions")
        if not (_numpy.array_equal(dd["starts"], dim_data[0]["starts"])
                and _numpy.array_equal(dd["ends"], dim_data[0]["ends"])):
            raise ValueError("The expressions of the dimensions have different iterator intervals: give an iterator")
        idx_arr = dd["bin_idx"].astype(_numpy.int64, copy=False)
        valid = idx_arr >= 0
        global_valid &= valid
        flat_idx += _numpy.where(valid, idx_arr, 0) * total_bins
        total_bins *= dd["n_bins"]
    flat_idx = flat_idx.astype(_numpy.int32, copy=False)
    flat_idx[~global_valid] = -1

    # Convert chrom strings to integer IDs
    iter_starts = dim_data[0]["starts"]
    chrom_strs = dim_data[0]["chroms"]

    # Build chrom name -> id mapping
    _checkroot()
    all_chroms = gintervals_all()
    chrom_to_id = {name: i for i, name in enumerate(all_chroms["chrom"])}
    iter_chroms = _numpy.array(  # type: ignore[assignment]
        [chrom_to_id.get(str(c), -1) for c in chrom_strs], dtype=_numpy.int32
    )

    # Create flat breaks for C++: just [0, 1, 2, ..., total_bins]
    flat_breaks: list[float] = [float(x) for x in range(total_bins + 1)]

    # Each iterator interval with the row of `intervals` it belongs to: a position takes its bin
    # from its own interval's iterator intervals only
    iter_ends = dim_data[0]["ends"]
    iter_ivids = dim_data[0]["ivids"].astype(_numpy.int32)

    return flat_idx, iter_starts, iter_chroms, flat_breaks, None, dim_sizes, iter_ends, iter_ivids


# ---------------------------------------------------------------------------
# Chunks: gsynth_train and gsynth_sample process their intervals in chunks of
# whole rows, one after the other or in parallel processes
# ---------------------------------------------------------------------------

def _compute_total_bases(intervals: _pd.DataFrame) -> int:
    """Compute total bases covered by intervals DataFrame."""
    return int((intervals["end"] - intervals["start"]).sum())


def _max_chunk_bases(max_chunk_size: int | None, iterator: int | None) -> int:
    """The most bases a chunk holds: *max_chunk_size*, by default CONFIG['max_data_size'] times
    *iterator* (1 when None), so that the iterator bins of a chunk fit in one gextract."""
    if max_chunk_size is None:
        return _config_limit("max_data_size") * (iterator or 1)
    if max_chunk_size < 1:
        raise ValueError(f"max_chunk_size must be a positive number of bases, got {max_chunk_size}")
    return int(max_chunk_size)


def _chunk_intervals(intervals: _pd.DataFrame, max_bases: int, iterator: int | None = None) -> list[_pd.DataFrame]:
    """*intervals* in chunks of consecutive whole rows, in order, each of at most *max_bases*
    bases; a row of more is a chunk of its own. A row's bases are those of the *iterator* bins it
    spans (bins x iterator), or its length when *iterator* is None."""
    starts = intervals["start"].to_numpy(dtype=_numpy.int64)
    ends = intervals["end"].to_numpy(dtype=_numpy.int64)
    it = iterator or 1
    sizes = _numpy.where(ends > starts, ((ends - 1) // it - starts // it + 1) * it, 0)
    cuts = [0]
    total = 0
    for i, size in enumerate(sizes.tolist()):
        if total and total + size > max_bases:
            cuts.append(i)
            total = 0
        total += size
    if len(cuts) == 1:
        return [intervals]
    cuts.append(len(intervals))
    return [intervals.iloc[a:b].reset_index(drop=True) for a, b in zip(cuts, cuts[1:], strict=False)]


def _n_workers(allow_parallel: bool, num_cores: int | None, n_chunks: int) -> int:
    """The number of processes that run *n_chunks* chunks: 1 (this process) unless parallel."""
    if not allow_parallel or n_chunks <= 1:
        return 1
    if num_cores is None:
        from . import _shared

        num_cores = _shared._process_cpu_count()
    return max(1, min(int(num_cores), n_chunks))


def _map_chunks(fn: _Any, items: list[_Any], n_workers: int) -> list[_Any]:
    """fn(item) for each of *items*, in order: one after the other in this process when
    *n_workers* is 1, else in at most *n_workers* forked processes."""
    if n_workers <= 1:
        return [fn(item) for item in items]
    return _map_forked(fn, items, n_workers)


def _generate_chunk_seeds(seed: int | None, n_chunks: int) -> list[int]:
    """A seed for each chunk, drawn from *seed* or, when it is None, from numpy's global generator
    (which numpy.random.seed sets): the draws of a chunk do not depend on the process that runs
    it."""
    # (RandomState takes 32 bits; a seed of them is used as it is)
    rng = _numpy.random if seed is None else _numpy.random.RandomState(seed % 2**32)
    return [int(rng.randint(0, 2**31 - 1)) for _ in range(n_chunks)]


def _worker_train_chunk(chunk_intervals: _pd.DataFrame, parsed_specs: list[dict[str, _Any]],
                        mask: _pd.DataFrame | None, iterator: int | None, pseudocount: float,
                        k: int) -> dict[str, _Any]:
    """The k-mer counts and totals of one chunk of gsynth_train: a dict with 'counts',
    'total_kmers', 'per_bin_kmers', 'total_masked' and 'total_n'."""
    bin_indices, iter_starts, iter_chroms, flat_breaks, bin_map, _, iter_ends, _ = \
        _extract_bin_data(parsed_specs, chunk_intervals, iterator)

    # The CDF computed here (with a uniform prior) is discarded: _merge_train_results computes it
    # from the counts of all the chunks, with the requested prior
    py_mask = _df2pymisha(mask) if mask is not None else None
    result = _pymisha.pm_gsynth_train(
        _df2pymisha(chunk_intervals),
        bin_indices,
        iter_starts,
        iter_ends,
        iter_chroms,
        flat_breaks,
        bin_map,
        py_mask,
        float(pseudocount),
        int(k),
        "uniform",
        None,
    )

    return {
        "counts": result["counts"],
        "total_kmers": int(result["total_kmers"]),
        "per_bin_kmers": result["per_bin_kmers"],
        "total_masked": int(result["total_masked"]),
        "total_n": int(result["total_n"]),
    }


def _sum_train_results(chunk_results: _Any, total_bins: int, k: int) -> dict[str, _Any]:
    """The sums of the counts and totals of *chunk_results* (an iterable of results of
    _worker_train_chunk, consumed one at a time), as a result of the same form."""
    counts = [_numpy.zeros((4 ** k, 4), dtype=_numpy.uint64) for _ in range(total_bins)]
    per_bin_kmers = _numpy.zeros(total_bins, dtype=_numpy.uint64)
    total_kmers = total_masked = total_n = 0
    for cr in chunk_results:
        total_kmers += cr["total_kmers"]
        per_bin_kmers += cr["per_bin_kmers"]
        total_masked += cr["total_masked"]
        total_n += cr["total_n"]
        for b in range(total_bins):
            counts[b] += cr["counts"][b]
    return {"counts": counts, "total_kmers": total_kmers, "per_bin_kmers": per_bin_kmers,
            "total_masked": total_masked, "total_n": total_n}


def _merge_train_results(
    chunk_results: _Any,
    total_bins: int,
    pseudocount: float,
    k: int = 5,
    prior_mode: str = "uniform",
    prior_matrix: _numpy.ndarray | None = None,
) -> dict[str, _Any]:
    """Merge training results from multiple chunks.

    Sums count arrays across chunks, resolves the per-bin Dirichlet prior
    on the merged counts, and recomputes CDFs from the posterior
    ``P(a|c,b) = (N + alpha * pi_a(b)) / (sum_a N + alpha)``, as the C++
    model computes them (pm_gsynth_train), so that the model does not
    depend on the chunks.

    Parameters
    ----------
    chunk_results : iterable of dict
        Each dict has 'counts', 'total_kmers', 'per_bin_kmers',
        'total_masked', 'total_n'.
    total_bins : int
        Total number of flat bins.
    pseudocount : float
        Dirichlet concentration alpha.
    k : int
        Markov order.
    prior_mode : str
        One of 'uniform', 'marginal', 'global', 'explicit'.
    prior_matrix : numpy.ndarray, optional
        Required when *prior_mode* is 'explicit'. Shape ``(total_bins, 4)``.

    Returns
    -------
    dict
        Merged result with 'counts', 'cdf', 'total_kmers',
        'per_bin_kmers', 'total_masked', 'total_n', 'prior',
        'marginal_fallbacks'.
    """
    merged = _sum_train_results(chunk_results, total_bins, k)
    merged_counts = merged["counts"]

    # Resolve per-bin prior pi(b) -----------------------------------------
    pi = _numpy.full((total_bins, 4), 0.25, dtype=_numpy.float64)
    marginal_fallbacks = 0
    if prior_mode == "uniform":
        pass  # already 0.25
    elif prior_mode == "marginal":
        for b in range(total_bins):
            sums = merged_counts[b].sum(axis=0)
            total = sums.sum()
            if total > 0:
                pi[b] = sums / total
            else:
                marginal_fallbacks += 1
    elif prior_mode == "global":
        sums = _numpy.zeros(4, dtype=_numpy.float64)
        for b in range(total_bins):
            sums += merged_counts[b].sum(axis=0)
        total = sums.sum()
        if total > 0:
            pi[:] = sums / total
    elif prior_mode == "explicit":
        if prior_matrix is None:
            raise ValueError(
                "prior_mode='explicit' requires prior_matrix"
            )
        prior_matrix = _numpy.asarray(prior_matrix, dtype=float)
        if prior_matrix.shape != (total_bins, 4):
            raise ValueError(
                f"explicit prior_matrix must have shape ({total_bins}, 4), "
                f"got {prior_matrix.shape}"
            )
        for b in range(total_bins):
            row = prior_matrix[b].copy()
            s = row.sum()
            if not s <= 0:
                pi[b] = row / s
    else:
        raise ValueError(f"Unknown prior_mode: {prior_mode!r}")

    # Posterior CDF: (N + alpha*pi) / (sum_a N + alpha), in single precision as the C++ model
    # keeps it (0/0, an unseen context with no pseudocount, is NaN there too)
    merged_cdf = []
    with _numpy.errstate(invalid="ignore", divide="ignore"):
        for b in range(total_bins):
            counts_b = merged_counts[b].astype(_numpy.float64)
            denom = counts_b.sum(axis=1, keepdims=True) + pseudocount
            probs = (counts_b + pseudocount * pi[b]) / denom
            cdf = _numpy.cumsum(probs, axis=1).astype(_numpy.float32).astype(_numpy.float64)
            cdf[:, -1] = 1.0
            merged_cdf.append(cdf)

    return {**merged, "cdf": merged_cdf, "prior": pi, "marginal_fallbacks": marginal_fallbacks}


def _warn_sparse_used(sparse: _numpy.ndarray, min_obs: int, bin_indices: _numpy.ndarray) -> None:
    """R's warning when sampling reaches *sparse* (1-based) bins; *bin_indices* are 0-based."""
    if len(sparse) == 0:
        return
    used = _numpy.intersect1d(_numpy.asarray(bin_indices) + 1, sparse)
    if len(used) > 0:
        _warnings.warn(
            f"{len(used)} sparse bins (with < {min_obs} observations) will be used during "
            "sampling.\nThese bins will use uniform base distribution. Consider using bin_merge "
            "to merge them.",
            UserWarning,
            stacklevel=3,
        )


def _marginal_cdf(model: GsynthModel) -> _numpy.ndarray | None:
    """The CDF of the model's marginal base distribution, or None when it cannot be had.

    A base the Markov chain cannot place from a context (the first k of an interval, a base
    after an N) is drawn from this distribution instead of uniformly. It is the counts of
    every bin and context of the trained model, summed per base; a model that holds no counts,
    or only zeros, has none and those bases stay uniform.
    """
    counts = model.model_data.get("counts") if isinstance(model.model_data, dict) else None
    if not counts:
        return None
    total = _numpy.zeros(4, dtype=float)
    for per_bin in counts:
        if per_bin is None:
            continue
        arr = _numpy.asarray(per_bin, dtype=float)
        if arr.ndim == 2 and arr.shape[1] == 4:
            total += arr.sum(axis=0)
    if not _numpy.isfinite(total).all() or total.sum() <= 0:
        return None
    cdf = _numpy.cumsum(total / total.sum())
    cdf[-1] = 1.0
    return cdf


def _worker_sample_chunk(args: tuple[_Any, ...]) -> tuple[list[str], _numpy.ndarray]:
    """The sequences of one chunk of gsynth_sample, and the flat bins (0-based) it used.

    *args* is (chunk_intervals, dim_specs, cdf_list, iterator, mask_copy, n_samples, chunk_seed,
    bin_merge, k, preserve_n, fallback_cdf).
    """
    (chunk_intervals, dim_specs, cdf_list, iterator, mask_copy, n_samples, chunk_seed,
     sample_bin_merge, k, preserve_n, fallback_cdf) = args

    bin_indices, iter_starts, _, flat_breaks, _, _, iter_ends, iter_ivids = \
        _extract_bin_data(dim_specs, chunk_intervals, iterator,
                          sample_bin_merge=sample_bin_merge)

    # Prepare mask_copy
    py_mask_copy = _df2pymisha(mask_copy) if mask_copy is not None else None

    # Call C++ backend (vector mode)
    seqs = list(_pymisha.pm_gsynth_sample(
        cdf_list,
        flat_breaks,
        bin_indices,
        iter_starts,
        iter_ends,
        iter_ivids,
        _df2pymisha(chunk_intervals),
        py_mask_copy,
        "",   # output_path and fai_path empty -> vector mode
        "",
        2,    # fmt_code = vector
        int(n_samples),
        chunk_seed,
        int(k),
        bool(preserve_n),
        fallback_cdf,  # bases without a valid context or bin: the model's marginal
    ))
    return seqs, _numpy.unique(bin_indices)


# ---------------------------------------------------------------------------
# gsynth_train
# ---------------------------------------------------------------------------


_PRIOR_NAMED = {"uniform", "marginal", "global"}


def _resolve_prior_arg(
    prior: str | _numpy.ndarray | _pd.DataFrame,
) -> tuple[str, _numpy.ndarray | None]:
    """Normalise the *prior* argument to ``(prior_mode, prior_matrix)``.

    Returns ``(prior_mode, None)`` for named modes; for an array-like
    *prior* returns ``("explicit", numpy_array)`` shaped ``(total_bins, 4)``
    in ``float64``. Validation of bin count is deferred to the C++ side
    once the bin layout is known.
    """
    if isinstance(prior, str):
        if prior not in _PRIOR_NAMED:
            raise ValueError(
                f"prior must be one of {sorted(_PRIOR_NAMED)} or a numpy "
                f"array, got {prior!r}"
            )
        return prior, None

    if isinstance(prior, _pd.DataFrame):
        prior = prior.to_numpy()
    arr = _numpy.asarray(prior, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(
            f"explicit prior must be a 2D array with 4 columns, got "
            f"shape {arr.shape}"
        )
    if not (_numpy.isfinite(arr).all() and (arr >= 0).all()):
        raise ValueError("explicit prior must be non-negative and finite")
    empty = _numpy.flatnonzero(arr.sum(axis=1) <= 0)
    if len(empty):      # as R
        raise ValueError(f"every row of an explicit prior must sum to more than 0: row {empty[0]} (0-based) does not")
    return "explicit", arr


def _mark_sparse_bins(model: GsynthModel) -> GsynthModel:
    """Set the CDF of every bin with fewer than ``min_obs`` k-mers to NaN, with R's warning."""
    sparse = model.sparse_bins
    if len(sparse) > 0:
        cdf = model.model_data["cdf"]
        for b in sparse:
            cdf[b - 1] = _numpy.full_like(cdf[b - 1], _numpy.nan)
        _warnings.warn(
            f"{len(sparse)} out of {model.total_bins} bins have fewer than {model.min_obs} "
            "observations and are marked as NA.\nUse bin_merge to merge sparse bins before "
            "sampling, or they will use uniform sampling.",
            UserWarning,
            stacklevel=3,
        )
    return model


def gsynth_train(
    *dim_specs: dict[str, _Any],
    mask: _pd.DataFrame | None = None,
    intervals: _pd.DataFrame | None = None,
    iterator: int | None = None,
    pseudocount: float = 1.0,
    min_obs: int = 0,
    k: int = 5,
    prior: str | _numpy.ndarray | _pd.DataFrame = "marginal",
    allow_parallel: bool = True,
    num_cores: int | None = None,
    max_chunk_size: int | None = None,
) -> GsynthModel:
    """Train a stratified Markov model from genome sequences.

    Computes a k-th order Markov model optionally stratified by bins of one or
    more track expressions (e.g., GC content and CpG dinucleotide frequency).
    The resulting :class:`GsynthModel` can be used with :func:`gsynth_sample`
    to generate synthetic genomes that preserve the k-mer statistics of the
    original genome within each stratification bin.

    Both the forward-strand (k+1)-mer and its reverse complement are counted
    for every valid position, ensuring strand-symmetric transition
    probabilities.  Positions containing N bases are skipped and counted
    separately in the returned model's ``total_n`` attribute.

    When called with no dimension specifications, trains a single unstratified
    (0-D) model.

    The intervals are processed in chunks of whole rows (see
    *max_chunk_size*), one after the other or in parallel processes. The
    k-mer counts of the chunks are summed before the CDF is computed, so the
    model does not depend on the chunks.

    Parameters
    ----------
    *dim_specs : dict
        Each positional argument is a dict specifying a stratification
        dimension with the following keys:

        - ``"expr"`` (str): Track expression for this dimension (required).
        - ``"breaks"`` (array-like): Sorted bin boundaries (required).
          Length must be at least 2.
        - ``"bin_merge"`` (list of dict, optional): Merge specifications for
          sparse bins, in the format accepted by :func:`gsynth_bin_map`.
    mask : DataFrame, optional
        Intervals to exclude from training.  A (k+1)-mer that overlaps the
        mask does not contribute to k-mer counts, as in
        :func:`gseq_kmer_dist`; such (k+1)-mers are tallied in
        ``total_masked``.
    intervals : DataFrame, optional
        Genomic intervals to train on.  If ``None``, uses all chromosomes.
        Overlapping intervals are unified first, so each position is counted
        once; a (k+1)-mer that crosses from an interval into an adjacent one
        is not counted.
    iterator : int, optional
        Iterator bin size for track extraction.  Determines the resolution
        at which track values are evaluated.  It is stored in the model
        (``model.iterator``) and used by :func:`gsynth_sample` and
        :func:`gsynth_score`.  If ``None``, the iterator the dimension
        expressions imply is used, and its bin size (that of their dense
        tracks) is stored.
    pseudocount : float, default 1.0
        Pseudocount added to all k-mer counts to avoid zero probabilities
        in the CDF.
    min_obs : int, default 0
        Minimum number of (k+1)-mer observations required per bin. Bins with
        fewer are marked sparse (``model.sparse_bins``): their CDF is set to
        NaN, with a warning. Where a bin's CDF is NaN, :func:`gsynth_sample`
        draws bases uniformly unless ``bin_merge`` redirects the bin, and
        :func:`gsynth_score` follows its ``sparse_policy``.
        :func:`gsynth_forbid_kmer` rebuilds the CDF of every bin, sparse ones
        included.
    k : int, default 5
        Markov order (context length).  Must be in ``[1, 10]``.  The model
        stores ``4^k`` context states; higher values capture longer-range
        dependencies but require more training data and memory.
    prior : str or array-like, default ``"marginal"``
        Per-bin Dirichlet prior used in the posterior
        ``P(a|c,b) = (N + alpha * pi_a(b)) / (sum_a N + alpha)`` (with
        ``alpha = pseudocount``). Accepted values:

        - ``"marginal"`` (default) -- per-bin empirical base composition
          computed from post-merge counts; bins with zero observations
          fall back to uniform.
        - ``"global"`` -- pooled empirical base composition broadcast to
          every bin.
        - ``"uniform"`` -- ``1/4`` each base for every bin (legacy
          symmetric Laplace smoothing).
        - array-like, shape ``(total_bins, 4)`` -- explicit per-bin
          ``pi``, non-negative and finite. Each row is renormalised to sum
          to 1; a row that sums to 0 is an error.
    allow_parallel : bool, default True
        Whether several chunks run in parallel processes.  When ``False``,
        they run one after the other in this process.
    num_cores : int, optional
        The most chunks that run at once.  If ``None``, defaults to the
        CPUs the process may run on.  It does not change the chunks.
    max_chunk_size : int, optional
        The most bases a chunk holds.  The intervals (after overlapping ones
        are unified) are cut, in order, into chunks of consecutive whole rows
        of at most *max_chunk_size* bases, a row counting the iterator bins it
        spans times the iterator (its length when there are no dimensions or
        no fixed iterator bin size).  A row of more bases is a chunk of its
        own: rows are not split.  Defaults to ``CONFIG['max_data_size']``
        times the iterator (times 1 without a fixed iterator bin size), so
        that the track values of a chunk fit in one extraction; a single row
        of more bins than ``CONFIG['max_data_size']`` still exceeds it.

    Returns
    -------
    GsynthModel
        Trained model containing transition CDFs, dimension metadata, and
        training statistics.

    Raises
    ------
    TypeError
        If a dimension spec is not a dict.
    ValueError
        If a dimension spec is missing ``"expr"`` or ``"breaks"``, or if
        *breaks* has fewer than 2 elements, or if no data is extracted for
        a given expression, or if *k* is not in ``[1, 10]``.

    See Also
    --------
    gsynth_sample : Sample synthetic sequences from a trained model.
    gsynth_random : Generate random sequences without a model.
    gsynth_save : Persist a trained model to disk.
    gsynth_load : Restore a model from disk.
    gsynth_bin_map : Compute bin-merge mappings for sparse bins.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()

    Train an unstratified (0-D) model over the whole genome:

    >>> model_0d = pm.gsynth_train()
    >>> model_0d.n_dims
    0
    """
    _checkroot()

    # Validate k
    if not isinstance(k, int) and isinstance(k, float) and k != int(k):
        raise ValueError(f"k must be an integer, got {k}")
    k = int(k)
    min_obs = int(min_obs)
    if k < 1 or k > 10:
        raise ValueError(f"Markov order k must be in [1, 10], got {k}")

    # Resolve prior argument.
    prior_mode, prior_matrix_arg = _resolve_prior_arg(prior)

    # Validate dimension specs
    parsed_specs = []
    for i, spec in enumerate(dim_specs):
        if not isinstance(spec, dict):
            raise TypeError(f"Dimension spec {i + 1} must be a dict")
        if "expr" not in spec:
            raise ValueError(f"Dimension spec {i + 1} must have an 'expr' element")
        if "breaks" not in spec:
            raise ValueError(f"Dimension spec {i + 1} must have a 'breaks' element")
        breaks = _numpy.sort(_numpy.asarray(spec["breaks"], dtype=float))    # as R
        if len(breaks) < 2:
            raise ValueError(
                f"Dimension spec {i + 1} breaks must have at least 2 elements"
            )
        parsed_specs.append({
            "expr": spec["expr"],
            "breaks": breaks.tolist(),
            "num_bins": len(breaks) - 1,
            "bin_merge": spec.get("bin_merge"),
            "bin_map": None,
        })

    # Extract bin data
    if intervals is None:
        intervals = gintervals_all()

    intervals = _maybe_load_intervals_set(intervals)
    # A position covered by several intervals is counted once. Touching intervals stay apart:
    # a (k+1)-mer that crosses from one into the next is not counted, as before.
    intervals = _canonic_keep_touching(intervals)

    # Without an iterator the bins are those the expressions imply (the bin size of their dense
    # tracks): the model keeps that bin size, which gsynth_sample and gsynth_score need
    if iterator is not None and parsed_specs:
        iterator = _resolve_iter_size(iterator)
    elif parsed_specs:
        iterator = _implicit_binsize([sp["expr"] for sp in parsed_specs])

    # Compute per-dimension bin_map for storage
    for _i, spec in enumerate(parsed_specs):
        if spec["bin_merge"]:
            spec["bin_map"] = gsynth_bin_map(
                spec["breaks"], spec["bin_merge"]
            ).tolist()

    dim_sizes = [sp["num_bins"] for sp in parsed_specs] if parsed_specs else [1]
    total_bins = 1
    for ds in dim_sizes:
        total_bins *= int(ds)
    if prior_matrix_arg is not None and prior_matrix_arg.shape[0] != total_bins:
        raise ValueError(
            f"explicit prior must have {total_bins} rows (one per "
            f"flat bin), got {prior_matrix_arg.shape[0]}"
        )

    # Chunks of whole rows: a (k+1)-mer never crosses from one interval into the next, so the
    # summed counts of the chunks are those of all the intervals at once
    size_iter = iterator if parsed_specs else None
    chunks = _chunk_intervals(intervals, _max_chunk_bases(max_chunk_size, size_iter), size_iter)
    n_workers = _n_workers(allow_parallel, num_cores, len(chunks))
    if len(chunks) > 1:
        _logger.info("Training on %s bases in %d chunks, %d at a time...",
                     f"{_compute_total_bases(intervals):,}", len(chunks), n_workers)

    def train_group(group: list[_pd.DataFrame]) -> dict[str, _Any]:
        # a process sums the counts of its chunks as it goes: one chunk's counts at a time
        return _sum_train_results(
            (_worker_train_chunk(chunk, parsed_specs, mask, iterator, pseudocount, k) for chunk in group),
            total_bins, k)

    groups = [chunks[i::n_workers] for i in range(n_workers)]
    result = _merge_train_results(
        _map_chunks(train_group, groups, n_workers), total_bins, pseudocount, k=k,
        prior_mode=prior_mode, prior_matrix=prior_matrix_arg,
    )

    return _mark_sparse_bins(GsynthModel(
        k=k,
        n_dims=len(parsed_specs),
        dim_sizes=dim_sizes,
        dim_specs=parsed_specs,
        total_bins=total_bins,
        model_data={
            "counts": result["counts"],
            "cdf": result["cdf"],
        },
        total_kmers=int(result["total_kmers"]),
        per_bin_kmers=result["per_bin_kmers"],
        total_masked=int(result["total_masked"]),
        total_n=int(result["total_n"]),
        pseudocount=pseudocount,
        min_obs=min_obs,
        iterator=iterator,
        prior_mode=prior_mode,
        prior_matrix=result["prior"],
        marginal_fallbacks=int(result["marginal_fallbacks"]),
    ))


# ---------------------------------------------------------------------------
# gsynth_sample
# ---------------------------------------------------------------------------

def gsynth_sample(
    model: GsynthModel,
    output: str | None = None,
    *,
    output_format: str = "misha",
    intervals: _pd.DataFrame | None = None,
    iterator: int | None = None,
    mask_copy: _pd.DataFrame | None = None,
    preserve_n: bool = True,
    n_samples: int = 1,
    seed: int | None = None,
    bin_merge: list[_Any] | None = None,
    cell_merge: list[dict[str, _Any]] | _pd.DataFrame | None = None,
    allow_parallel: bool = True,
    num_cores: int | None = None,
    max_chunk_size: int | None = None,
    device: _Any = None,
) -> _Any:
    """Sample synthetic genome sequences from a trained model.

    Generates a synthetic genome by sampling from a trained stratified
    Markov model.  For each genomic position the sampler looks up the
    current k-mer context and the position's stratification bin, then draws
    the next nucleotide from the corresponding CDF.  The result preserves
    the k-mer statistics of the original genome within each bin.

    A base the chain cannot place from a context - the first k bases of an
    interval, a base less than k bases after an N, and a base after a context
    that its bin does not have (with ``pseudocount=0``) - is drawn from the
    model's marginal base distribution (the k-mer counts of every bin and
    context, summed per base). A model that holds no counts has no marginal,
    and those bases are drawn uniformly.

    The intervals are sampled in chunks of whole rows (see
    *max_chunk_size*), one after the other or in parallel processes, and the
    sequences of the chunks are joined. With several chunks,
    file output is written from the sequences held in memory.

    Parameters
    ----------
    model : GsynthModel
        Trained Markov model from :func:`gsynth_train`.
    output : str, optional
        Output file path.  If ``None``, sequences are returned in memory
        (equivalent to ``output_format="vector"``).
        A path where the output, or with ``output_format="fasta"`` its
        ``.fai``, would overwrite a file of the working database (its
        ``chrom_sizes.txt`` or a sequence file, through a link too)
        raises ``ValueError`` before anything is done.
    output_format : {"misha", "fasta", "vector"}, default "misha"
        Output format:

        - ``"misha"`` -- misha binary ``.seq`` format. ``"seq"`` is
          accepted as a legacy alias.
        - ``"fasta"`` -- FASTA text format.
        - ``"vector"`` -- return sequences as a Python list of strings, in the
          order of the rows of *intervals*; the files are in genome order
          (the ``"vector"`` format does not write to file).
    intervals : DataFrame, optional
        Genomic intervals to synthesise.  If ``None``, uses all chromosomes.
        The bins of each interval come from its own iterator windows, so the
        result for an interval does not depend on the other intervals.
    iterator : int, optional
        Iterator bin size for track extraction during bin-index computation.
        Defaults to ``model.iterator``; a stratified model with neither is an
        error (set ``model.iterator`` to the iterator used in
        :func:`gsynth_train`). An unstratified model needs none.
    mask_copy : DataFrame, optional
        Intervals where the original reference sequence is preserved
        verbatim instead of being sampled.  Useful for keeping repetitive
        or regulatory regions intact.  Should be non-overlapping and sorted
        by start position within each chromosome.
    preserve_n : bool, default True
        When ``True`` (default), positions whose original reference is
        ``N`` (or lowercase ``n``) are written to the output verbatim
        rather than filled with a random ACGT base. Case is preserved.
        ``mask_copy`` regions take precedence: inside a ``mask_copy``
        interval the original byte is copied regardless. Set to
        ``False`` to recover the pre-0.1.34 behaviour of fabricating
        ACGT at every position.
    n_samples : int, default 1
        Number of independent samples to generate per interval.  When
        ``n_samples > 1`` and ``output_format="fasta"``, headers include a
        ``_sampleN`` suffix.  When ``output_format="vector"``, the returned
        list has length ``n_intervals * n_samples``.
    seed : int, optional
        Random seed for reproducibility.  If ``None``, the draws follow
        numpy's global generator, so ``numpy.random.seed`` reproduces them.
        With several chunks (see *max_chunk_size*), each chunk draws from a
        seed of its own, drawn from *seed* (or numpy's generator): the
        sequences are the same whatever *allow_parallel* and *num_cores*,
        but differ from those of other chunks of the same intervals.
        Calls with the same seed use the same random numbers, also with
        different models, so their sequences are correlated: give each call
        a seed of its own for independent draws.
    bin_merge : list, optional
        Sampling-time bin merge overrides, one element per model dimension.
        Each element is either ``None`` (use the training-time bin_merge)
        or a list of merge-range dicts as accepted by
        :func:`gsynth_bin_map`.  This allows redirecting sparse bins to
        better-populated ones at sampling time without retraining the
        model.
    cell_merge : list[dict] or DataFrame, optional
        Per-joint-cell CDF redirects applied on top of ``bin_merge``. Each
        entry redirects one source training cell to a target training cell
        whose Cartesian position cannot be expressed as a per-axis merge.
        See :func:`gsynth_cell_merge` for the spec format.

        Self-redirects (``source_flat == target_flat``) are dropped with a
        warning. Duplicate source cells across entries also warn; the last
        entry wins. The redirect is applied via list-element copy on the
        in-process ``cdf_list``, so there is no array duplication (though
        parallel workers re-pickle the cdf_list and lose this saving).
    allow_parallel : bool, default True
        Whether several chunks run in parallel processes.  When ``False``,
        they run one after the other in this process.
    num_cores : int, optional
        The most chunks that run at once.  If ``None``, defaults to the
        CPUs the process may run on.  It does not change the chunks or the
        sequences.
    max_chunk_size : int, optional
        The most bases a chunk holds.  The intervals, in genome order, are
        cut into chunks of consecutive whole rows of at most *max_chunk_size*
        bases, a row counting the iterator bins it spans times the iterator
        (its length for an unstratified model).  A row of more bases is a
        chunk of its own: rows are not split.  Defaults to
        ``CONFIG['max_data_size']`` times the iterator (times 1 for an
        unstratified model), so that the track values of a chunk fit in one
        extraction; a single row of more bins than
        ``CONFIG['max_data_size']`` still exceeds it.
    device : str or torch.device, optional
        Sample with torch on this device (``"cuda"``, ``"cpu"``) and return
        a tensor of codes there, shape ``(n, L)``, A=0, C=1, G=2, T=3 and
        N=4, for example as the windows of :func:`gseq_extract_edited`.  The
        intervals must have one length and lie inside their chromosomes, and
        *output* must be ``None``.  The rows are in the order of the call
        without *device* (that of the rows of *intervals*, the *n_samples*
        samples of an interval one after the other) and follow the same rules: the bins,
        *mask_copy*, *preserve_n* (an N or n of the reference is kept, as
        N), *bin_merge* and *cell_merge*.  The draws
        come from torch's generator seeded with *seed*, so they differ from
        those of the C++ sampler without *device*, and from one device type
        to another; on one device a seed gives the same sequences.  The
        model's expressions are evaluated with ``gextract(device=)`` where it
        supports them (Dense and Sparse tracks, most vtrack functions), else
        by :func:`gextract` on the CPU (``kmer.frac``, for example).
        *allow_parallel*, *num_cores* and *max_chunk_size* are not used.

    Returns
    -------
    list of str, tensor or None
        List of nucleotide strings when *output* is ``None`` or
        *output_format* is ``"vector"``; a tensor with *device*.  ``None``
        otherwise (output is written to file).

    Notes
    -----
    **Speed on a device.**  With *device* one position of every interval is
    sampled per step, so the time grows with the length of the longest
    interval: it pays for many short intervals, and is far slower than the
    CPU for long ones (10 intervals of 1 Mb took 213 s on an A10 against
    0.3 s).

    **Sampling from a chosen cell.**  A *bin_merge* that maps every bin of
    each dimension to one bin samples every interval from that cell of the
    model, whatever the track values at its position.  For a model
    stratified by G+C and then CpG content, the cell holding the values
    0.45 and 0.015::

        bin_merge = [[{"from": (-np.inf, np.inf), "to": 0.45}],
                     [{"from": (-np.inf, np.inf), "to": 0.015}]]

    Positions whose value is outside the model's breaks, or NaN, still have
    no bin and are drawn from the model's marginal base distribution, so give the breaks the whole range of
    the expressions (for example 0 and 1 for fractions).

    **Gaps of different lengths.**  To replace the sequence between kept
    sites, sample the whole windows with the sites in *mask_copy*: every
    gap is sampled, whatever its length, and its first bases follow the
    kept bases before it.  The intervals between the sites
    (``gintervals_diff(windows, sites)``) given to the sampler without
    *device* return one string per gap, of its length; each starts with
    *k* bases of the model's marginal distribution, independent of its flanks.

    Raises
    ------
    TypeError
        If *model* is not a :class:`GsynthModel`.
    ValueError
        If *output* is a file of the working database.

    See Also
    --------
    gsynth_train : Train the model consumed by this function.
    gsynth_random : Generate random sequences without a model.
    gsynth_save : Persist a model for later sampling.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> model = pm.gsynth_train()
    >>> seqs = pm.gsynth_sample(
    ...     model,
    ...     intervals=pm.gintervals(["1"], [0], [1000]),
    ...     seed=60427,
    ... )
    >>> len(seqs[0])
    1000

    Sampled with torch, as codes on the device; 3 samples of each window,
    two sites of the reference kept in every sample:

    >>> import pytest
    >>> torch = pytest.importorskip("torch")
    >>> iv = pm.gintervals(["1", "1"], [0, 5000], [1000, 6000])
    >>> sites = pm.gintervals(["1", "1"], [100, 5600], [150, 5700])
    >>> x = pm.gsynth_sample(model, intervals=iv, mask_copy=sites, n_samples=3, seed=60427, device="cpu")
    >>> x.shape, x.dtype
    (torch.Size([6, 1000]), torch.uint8)
    """
    seed = _int_seed(seed)
    if device is not None:
        return _sample_device(model, output, intervals, iterator, mask_copy, preserve_n, n_samples,
                              seed, bin_merge, cell_merge, device)

    _checkroot()

    if not isinstance(model, GsynthModel):
        raise TypeError("model must be a GsynthModel")

    output_format = _normalize_output_format(output_format)
    if output is not None and output_format != "vector":
        _check_not_db_file(str(output), output_format)

    if bin_merge is not None and (
        not isinstance(bin_merge, list) or len(bin_merge) != model.n_dims
    ):
        raise ValueError(
            f"bin_merge must be a list with {model.n_dims} elements "
            "(one per dimension)"
        )

    model_k = model.k

    # The iterator used in training (model.iterator) sets the stratification windows. An
    # unstratified model needs none: every position is in its one bin.
    if model.n_dims > 0:
        iterator = _model_iterator(model, iterator)

    if intervals is None:
        intervals = gintervals_all()

    intervals = _maybe_load_intervals_set(intervals)

    # Sparse bins sampled uniformly, then per-joint-cell CDF redirects (cell_merge) on top of
    # bin_merge. Returns a (possibly modified) shallow copy of model.model_data["cdf"];
    # both paths below (several chunks, one chunk) consume this same list.
    sparse = _nan_cdf_bins(model.model_data["cdf"])
    cdf_list = _apply_cell_merge_to_cdf_list(model, cell_merge, bin_merge, sparse)
    fallback_cdf = _marginal_cdf(model)

    # In genome order, as the C++ sampler outputs them: the chunks then join in its order
    ordered = _genome_order(intervals)
    size_iter = iterator if model.n_dims > 0 else None
    chunks = _chunk_intervals(ordered, _max_chunk_bases(max_chunk_size, size_iter), size_iter)

    if len(chunks) > 1:
        n_workers = _n_workers(allow_parallel, num_cores, len(chunks))
        _logger.info("Sampling %s bases in %d chunks, %d at a time...",
                     f"{_compute_total_bases(intervals):,}", len(chunks), n_workers)

        # a seed for each chunk, whichever process samples it
        chunk_seeds = _generate_chunk_seeds(seed, len(chunks))
        worker_args = [
            (chunk, model.dim_specs, cdf_list, iterator, mask_copy, n_samples,
             chunk_seeds[i], bin_merge, model_k, preserve_n, fallback_cdf)
            for i, chunk in enumerate(chunks)
        ]
        chunk_results = _map_chunks(_worker_sample_chunk, worker_args, n_workers)

        # Concatenate all sequence lists
        all_seqs = [s for seqs, _ in chunk_results for s in seqs]
        _warn_sparse_used(sparse, model.min_obs,
                          _numpy.concatenate([used for _, used in chunk_results]))

        # Handle output mode
        if output is None or output_format == "vector":
            return _in_row_order(all_seqs, intervals)

        # ponytail: the sequences of all the chunks are held in memory before they are written;
        # append each chunk's to the file as it ends if that is too much
        with _output_files(output, output_format) as (_, output_path, fai_path):
            if output_format == "fasta":
                _write_fasta(output_path, fai_path, ordered, all_seqs, n_samples)
            else:
                # the bytes of every sequence one after the other, as the C++ writer writes them
                with open(output_path, "wb") as f:
                    for seq in all_seqs:
                        f.write(seq.encode("latin-1"))
        return None

    # One chunk: the C++ sampler writes the output itself, drawing from *seed* as is

    # Extract bin data for model dimensions
    bin_indices, iter_starts, _, flat_breaks, _, _, iter_ends, iter_ivids = \
        _extract_bin_data(model.dim_specs, intervals, iterator,
                          sample_bin_merge=bin_merge)
    _warn_sparse_used(sparse, model.min_obs, bin_indices)

    # Prepare mask_copy
    py_mask_copy = _df2pymisha(mask_copy) if mask_copy is not None else None

    # Call C++ backend
    with _output_files(output, output_format) as (fmt_code, output_path, fai_path):
        _raw = _pymisha.pm_gsynth_sample(
            cdf_list,
            flat_breaks,
            bin_indices,
            iter_starts,
            iter_ends,
            iter_ivids,
            _df2pymisha(intervals),
            py_mask_copy,
            output_path,
            fai_path,
            fmt_code,
            int(n_samples),
            seed,
            int(model_k),
            bool(preserve_n),
            fallback_cdf,  # bases without a valid context or bin: the model's marginal
        )
    return _in_row_order(_raw, intervals) if _raw is not None else None


def _sample_device(model: GsynthModel, output: str | None, intervals: _Any, iterator: int | None,
                   mask_copy: _Any, preserve_n: bool, n_samples: int, seed: int | None,
                   bin_merge: list[_Any] | None, cell_merge: _Any, device: _Any) -> _Any:
    """gsynth_sample(device=...): sampled with torch (_gpu_synth) in genome order, returned in row order."""
    from . import _gpu_synth

    if output is not None:
        raise ValueError("device returns the sequences as a tensor; output must be None")
    _checkroot()
    if not isinstance(model, GsynthModel):
        raise TypeError("model must be a GsynthModel")
    if bin_merge is not None and (not isinstance(bin_merge, list) or len(bin_merge) != model.n_dims):
        raise ValueError(f"bin_merge must be a list with {model.n_dims} elements (one per dimension)")
    iv: _Any = gintervals_all() if intervals is None else _maybe_load_intervals_set(intervals)
    if len(set((iv["end"] - iv["start"]).tolist())) > 1:
        raise ValueError("device needs intervals of one length")
    from ._gpu import _device, _torch

    if len(iv) == 0:
        return _torch().empty(0, 0, dtype=_torch().uint8, device=_device(device))
    order = _genome_rows(iv)
    iv = iv.iloc[order].reset_index(drop=True)
    sizes = dict(zip(gintervals_all()["chrom"].astype(str), gintervals_all()["end"].astype(int), strict=True))
    from .intervals import _normalize_chroms

    size = _numpy.array([sizes.get(c, -1) for c in _normalize_chroms(iv["chrom"].astype(str).tolist())])
    if ((iv["start"].to_numpy() < 0) | (iv["end"].to_numpy() > size)).any():
        raise ValueError("device needs intervals inside their chromosomes")
    if model.n_dims > 0:
        iterator = _model_iterator(model, iterator)
    sparse = _nan_cdf_bins(model.model_data["cdf"])
    cdf_list = _apply_cell_merge_to_cdf_list(model, cell_merge, bin_merge, sparse)
    bin_indices, iter_starts, _, _, _, _, iter_ends, iter_ivids = _extract_bin_data(
        model.dim_specs, iv, iterator, sample_bin_merge=bin_merge, device=device)
    _warn_sparse_used(sparse, model.min_obs, bin_indices)
    if mask_copy is not None:
        mask_copy = _maybe_load_intervals_set(mask_copy)
        # checked by the converter the CPU sampler reads it with (and R): an infinite or missing
        # coordinate, or an interval outside its chromosome, is an error
        _pymisha.pm_intervals_covered_bp(_df2pymisha(mask_copy))
    n_samples = max(1, int(n_samples))
    codes = _gpu_synth.sample(cdf_list, model.k, (bin_indices, iter_starts, iter_ends, iter_ivids), iv,
                              mask_copy, preserve_n, n_samples, seed, device,
                              fallback_cdf=_marginal_cdf(model))
    if (order[1:] > order[:-1]).all():
        return codes
    sampled = (_numpy.argsort(order)[:, None] * n_samples + _numpy.arange(n_samples)).ravel()
    return codes[_torch().as_tensor(sampled, device=codes.device)]


def _genome_rows(intervals: _pd.DataFrame) -> _numpy.ndarray:
    """The rows of *intervals* by chromosome, in the database's order, then by start (stable): the
    order in which the C++ sampler and gsynth_replace_kmer go over them."""
    from .intervals import _normalize_chroms

    order = {c: i for i, c in enumerate(gintervals_all()["chrom"].astype(str))}
    chrom_ids = [order.get(c, len(order)) for c in _normalize_chroms(intervals["chrom"].tolist())]
    rows: _numpy.ndarray = _numpy.lexsort((intervals["start"].to_numpy(), chrom_ids))
    return rows


def _genome_order(intervals: _pd.DataFrame) -> _pd.DataFrame:
    """*intervals* in the order of _genome_rows."""
    return intervals.iloc[_genome_rows(intervals)].reset_index(drop=True)


def _in_row_order(sequences: list[str], intervals: _pd.DataFrame) -> list[str]:
    """*sequences*, which are in genome order, in the order of the rows of *intervals*: the samples
    of a row, one or more, stay together."""
    per_row = len(sequences) // max(1, len(intervals))
    out = [""] * len(sequences)
    for i, row in enumerate(_genome_rows(intervals)):
        out[row * per_row:(row + 1) * per_row] = sequences[i * per_row:(i + 1) * per_row]
    return out


def _write_fasta(output_path: str, fai_path: str, intervals: _pd.DataFrame, sequences: list[str],
                 n_samples: int) -> None:
    """Write sequences to a FASTA file and its .fai, as the C++ sampler writes them.

    *intervals* are in the order the sequences were sampled (genome order, see _genome_order);
    an interval outside its chromosome has no sequence. A header is the chromosome name, or
    chrom:start-end when the interval is not the whole chromosome, followed by _sample<i> when
    *n_samples* > 1; sequence lines are 60 bases long.
    """
    from .intervals import _normalize_chroms

    sizes = dict(zip(gintervals_all()["chrom"].astype(str), gintervals_all()["end"].astype(int), strict=True))
    chroms = _normalize_chroms(intervals["chrom"].tolist())
    width = 60
    fai: list[str] = []
    seq_idx = 0
    with open(output_path, "wb") as f:
        offset = 0
        for chrom, start, end in zip(chroms, intervals["start"], intervals["end"], strict=True):
            chrom_size = sizes.get(chrom, 0)
            start = max(0, int(start))
            end = min(chrom_size, int(end))
            if chrom_size <= 0 or end <= start:
                continue
            name = chrom if (start == 0 and end == chrom_size) else f"{chrom}:{start}-{end}"
            for s in range(n_samples):
                header = f"{name}_sample{s + 1}" if n_samples > 1 else name
                seq = sequences[seq_idx].encode("latin-1")
                seq_idx += 1
                head = f">{header}\n".encode()
                f.write(head)
                offset += len(head)
                fai.append(f"{header}\t{len(seq)}\t{offset}\t{min(width, len(seq)) if seq else 0}"
                           f"\t{min(width, len(seq)) + 1 if seq else 0}\n")
                for i in range(0, len(seq), width):
                    line = seq[i:i + width] + b"\n"
                    f.write(line)
                    offset += len(line)
    with open(fai_path, "w") as f:
        f.writelines(fai)



# ---------------------------------------------------------------------------
# gsynth_score
# ---------------------------------------------------------------------------

_DNA_BASE_CODE = _numpy.full(256, -1, dtype=_numpy.int8)
for _b, _c in ((b"A", 0), (b"C", 1), (b"G", 2), (b"T", 3),
               (b"a", 0), (b"c", 1), (b"g", 2), (b"t", 3)):
    _DNA_BASE_CODE[_b[0]] = _c


def _encode_codes(seq_bytes: _numpy.ndarray) -> _numpy.ndarray:
    """Encode an ASCII byte array to int8 codes (0-3 for ACGT, -1 for N)."""
    return _numpy.asarray(_DNA_BASE_CODE[seq_bytes])


def _build_log_p_from_cdf(
    cdf_list: list[_numpy.ndarray],
) -> tuple[list[_numpy.ndarray], list[bool]]:
    """Convert per-bin cumulative CDFs to per-bin log-probability matrices
    and detect sparse bins.

    A sparse bin (fewer than ``min_obs`` k-mers) has a NaN CDF (:func:`_is_nan_cdf`).
    """
    log_p_list: list[_numpy.ndarray] = []
    bin_is_sparse: list[bool] = []
    for cdf in cdf_list:
        cdf = _numpy.asarray(cdf, dtype=_numpy.float64)
        sparse = _is_nan_cdf(cdf)
        probs = _numpy.empty_like(cdf)
        probs[:, 0] = cdf[:, 0]
        probs[:, 1:] = _numpy.diff(cdf, axis=1)
        with _numpy.errstate(divide="ignore"):
            log_p = _numpy.log(probs)
        # as a float, as R misha's gsynth.score holds it
        log_p_list.append(log_p.astype(_numpy.float32).astype(_numpy.float64))
        bin_is_sparse.append(sparse)
    return log_p_list, bin_is_sparse


def _interval_lookup_arr(intervals: _pd.DataFrame, chrom: str) -> _numpy.ndarray:
    """Return an int64 (N, 2) array of (start, end) for *chrom*, sorted."""
    if intervals is None or len(intervals) == 0:
        return _numpy.empty((0, 2), dtype=_numpy.int64)
    rows = intervals[intervals["chrom"].astype(str) == str(chrom)]
    if rows.empty:
        return _numpy.empty((0, 2), dtype=_numpy.int64)
    arr = rows[["start", "end"]].to_numpy(dtype=_numpy.int64)
    return _numpy.asarray(arr[arr[:, 0].argsort()])


def gsynth_score(
    model: GsynthModel,
    track: str,
    *,
    description: str | None = None,
    intervals: _pd.DataFrame | None = None,
    mask: _pd.DataFrame | None = None,
    resolution: int | None = None,
    sparse_policy: str = "NA",
    n_policy: str = "NA",
    overwrite: bool = False,
) -> None:
    """Score reference sequence under a trained Markov model.

    For every base pair *p* in the requested intervals the function looks
    up the trained log-probability ``log P(seq[p] | seq[p-k..p-1], bin)``
    where the stratification bin is taken from the iterator window whose
    leftmost-context position contains ``p - k`` (matching the training
    convention). The per-bp log-probabilities are summed into output bins
    of width *resolution* and written to a new misha dense track.

    Parameters
    ----------
    model : GsynthModel
        Trained model from :func:`gsynth_train`.
    track : str
        Name of the output track (must not already exist unless
        ``overwrite=True``).
    description : str, optional
        Human-readable description stored as a track attribute.
    intervals : DataFrame, optional
        Regions to score. Defaults to all chromosomes. Overlapping intervals
        are unified first, so each position is scored once. The stratum of
        a position comes from the iterator windows of its own interval,
        extended upstream by one ``model.iterator``: a window cut by the
        interval end (or by the start of the extension) is evaluated on its
        part inside, so its bin may differ from the one training saw on the
        whole window. Intervals aligned to multiples of ``model.iterator``
        avoid this.
    mask : DataFrame, optional
        Optional intervals to NA-out in the output (e.g. repeats). Every
        output bin containing a masked bp becomes ``NaN``.
    resolution : int, optional
        Output bin size in bp. Defaults to ``model.iterator``. ``1``
        produces a per-bp track. A stratified model needs
        ``model.iterator`` in any case; an unstratified one only when
        *resolution* is not given.
    sparse_policy : {"NA", "uniform"}, default "NA"
        How to score positions whose stratification bin is marked sparse
        in the trained model. ``"NA"`` (default) propagates NA;
        ``"uniform"`` contributes ``log(1/4)`` per bp.
    n_policy : {"NA", "uniform"}, default "NA"
        How to score positions whose k-mer context contains an N.
        ``"NA"`` (default) or ``"uniform"`` (``log(1/4)`` per bp). The
        predicted base itself is always NA when N: the model has no
        ``log P`` for non-ACGT bases.
    overwrite : bool, default False
        If ``True``, replace an existing track of the same name.

    Returns
    -------
    None
        The output is written as a misha dense track.

    Raises
    ------
    TypeError
        If *model* is not a :class:`GsynthModel`.
    ValueError
        If arguments are invalid (e.g. *resolution* not positive,
        ``model.iterator`` missing, *sparse_policy* / *n_policy*
        unknown).

    See Also
    --------
    gsynth_train : Train the model.
    gsynth_sample : Sample sequence from the model.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> model = pm.gsynth_train()
    >>> pm.gsynth_score(model, "seq_logp", intervals=pm.gintervals("1", 0, 10000),
    ...                 resolution=1000)
    >>> v = pm.gextract("seq_logp", pm.gintervals("1", 0, 3000), iterator=1000)
    >>> v["seq_logp"].round(1).tolist()      # the first bin holds the first k bases, without context
    [nan, -1375.2, -1347.2]
    >>> pm.gtrack_rm("seq_logp", force=True)
    """
    from .sequence import gseq_extract
    from .tracks import _stage_tracks, _write_dense_direct, gtrack_create_dense_direct

    if not isinstance(model, GsynthModel):
        raise TypeError("model must be a GsynthModel")
    if sparse_policy not in ("NA", "uniform"):
        raise ValueError(
            f"sparse_policy must be 'NA' or 'uniform', got {sparse_policy!r}"
        )
    if n_policy not in ("NA", "uniform"):
        raise ValueError(
            f"n_policy must be 'NA' or 'uniform', got {n_policy!r}"
        )
    if resolution is not None and int(resolution) <= 0:
        raise ValueError(f"resolution must be positive, got {resolution}")
    k = int(model.k)
    if resolution is None:
        # an unstratified model needs no iterator otherwise
        resolution = _model_iterator(model, hint=", or pass resolution" if model.n_dims == 0 else "")
    resolution = int(resolution)
    sparse_uniform = sparse_policy == "uniform"
    n_uniform = n_policy == "uniform"
    # R misha sums each position's log P as a float, in double (log P of the model, and log(1/4))
    UNIFORM_LOGP = float(_numpy.float32(_math.log(0.25)))

    _checkroot()
    chrom_sizes = gintervals_all()
    chrom_size_map = dict(zip(
        chrom_sizes["chrom"].astype(str),
        chrom_sizes["end"].astype(int),
        strict=False,
    ))

    if intervals is None:
        intervals = chrom_sizes.copy()
    intervals_loaded = _maybe_load_intervals_set(intervals)
    if not isinstance(intervals_loaded, _pd.DataFrame):
        raise TypeError(
            "intervals must resolve to a DataFrame (got "
            f"{type(intervals_loaded).__name__})"
        )
    # A position covered by several intervals is scored once
    intervals = _canonic_keep_touching(intervals_loaded.reset_index(drop=True))

    # Build log-probability arrays from the model CDFs.
    log_p_list, bin_is_sparse = _build_log_p_from_cdf(model.model_data["cdf"])
    # Stack the per-bin tables (each (4^k, 4)) into one (num_bins, 4^k, 4) array
    # so the hot per-bp lookup below is a single vectorized gather rather than a
    # Python loop over every scored base pair.
    log_p_arr = (
        _numpy.stack(log_p_list) if log_p_list else _numpy.empty((0, 0, 0), dtype=_numpy.float64)
    )

    # ----- Extract per-iter-window bin index for every input position ----
    if model.n_dims == 0:
        # Every position is in the single stratum, whatever the iterator: each
        # interval, from k bp upstream (bin lookup is at pos - k), is one bin
        iter_starts = (intervals["start"].to_numpy(dtype=_numpy.int64) - k).clip(min=0)
        iter_ends = intervals["end"].to_numpy(dtype=_numpy.int64)
        iter_ivids = _numpy.arange(len(intervals), dtype=_numpy.int64)
        bin_indices = _numpy.zeros(iter_starts.size, dtype=_numpy.int32)
    else:
        iter_size = _model_iterator(model)
        # Bin lookup queries pos - k (the leftmost base of the (k+1)-mer
        # context) to match training. Extend each interval upstream by one
        # iter_size (at least k) so the first k bp of every interval get bin
        # info from the prior iter window, matching what training saw on the
        # same genome. Clamped at 0.
        strata_intervals = intervals.copy()
        strata_intervals["start"] = (
            strata_intervals["start"].astype(_numpy.int64) - max(iter_size, k)
        ).clip(lower=0)
        exprs = [d["expr"] for d in model.dim_specs]
        track_data = gextract(exprs, intervals=strata_intervals,
                              iterator=iter_size)
        if track_data is None or len(track_data) == 0:
            raise ValueError("No track data extracted; check intervals.")
        # each strata interval is the interval of the same row, extended upstream
        iter_starts = track_data["start"].to_numpy(dtype=_numpy.int64)
        iter_ends = track_data["end"].to_numpy(dtype=_numpy.int64)
        iter_ivids = track_data["intervalID"].to_numpy(dtype=_numpy.int64) - 1

        # Compute per-dimension bin indices and combine to a flat index, the first dimension
        # varying fastest, as in training.
        bin_indices = _numpy.zeros(len(track_data), dtype=_numpy.int64)
        valid = _numpy.ones(len(track_data), dtype=bool)
        stride = 1
        for d_idx in range(len(model.dim_specs)):
            spec = model.dim_specs[d_idx]
            breaks = _numpy.asarray(spec["breaks"], dtype=float)
            n_bins = spec["num_bins"]
            val_col = [c for c in track_data.columns
                       if c not in {"chrom", "start", "end", "intervalID"}][d_idx]
            values = track_data[val_col].to_numpy(dtype=float)
            bidx = _find_bins(values, breaks)
            bin_map = spec.get("bin_map")
            if bin_map is not None:
                bm = _numpy.asarray(bin_map, dtype=_numpy.int64)
                ok = (bidx >= 0) & (bidx < len(bm))
                bidx = _numpy.where(ok, bm[bidx], -1)
            valid &= bidx >= 0
            bin_indices += _numpy.where(bidx >= 0, bidx, 0) * stride
            stride *= n_bins
        bin_indices = cast(
            _numpy.ndarray,
            _numpy.where(valid, bin_indices, -1).astype(_numpy.int32),
        )

    # The (start, end, bin_idx) of the iterator windows of each interval, by row, sorted by
    # start: a position takes its stratum from its own interval's windows only, so that the
    # result for an interval does not depend on the other intervals scored with it.
    bins_per_interval: dict[int, _numpy.ndarray] = {}
    order_idx = _numpy.lexsort((iter_starts, iter_ivids))
    ivids_sorted = iter_ivids[order_idx]
    unique_ivids, edges_arr = _numpy.unique(ivids_sorted, return_index=True)
    edge_list: list[int] = [int(x) for x in edges_arr] + [len(ivids_sorted)]
    for i, ivid in enumerate(unique_ivids):
        sel = order_idx[edge_list[i]:edge_list[i + 1]]
        bins_per_interval[int(ivid)] = _numpy.column_stack([
            iter_starts[sel], iter_ends[sel], bin_indices[sel].astype(_numpy.int64),
        ])

    # Mask intervals per chrom (sorted).
    mask_per_chrom: dict[str, _numpy.ndarray] = {}
    if mask is not None and len(mask) > 0:
        from .intervals import _normalize_chroms

        mask = mask.assign(chrom=_normalize_chroms(mask["chrom"].tolist()))
        for c in mask["chrom"].unique():
            mask_per_chrom[c] = _interval_lookup_arr(mask, c)

    # ----- Score per chromosome ----------------------------------------
    out_intervals_chunks: list[_pd.DataFrame] = []
    out_values_chunks: list[_numpy.ndarray] = []

    chroms_to_process = list(chrom_size_map.keys())
    nan_f = float("nan")

    for chrom in chroms_to_process:
        chrom_size = int(chrom_size_map[chrom])
        if chrom_size <= 0:
            continue
        num_out_bins = (chrom_size + resolution - 1) // resolution
        sums = _numpy.zeros(num_out_bins, dtype=_numpy.float64)
        any_na = _numpy.zeros(num_out_bins, dtype=bool)
        covered = _numpy.zeros(num_out_bins, dtype=_numpy.int64)

        chrom_intervals = intervals[intervals["chrom"].astype(str) == chrom]
        if not chrom_intervals.empty:
            mask_arr = mask_per_chrom.get(chrom)

            for iv_row, iv in chrom_intervals.iterrows():
                bins = bins_per_interval.get(int(iv_row))
                start = max(0, int(iv["start"]))
                end = min(chrom_size, int(iv["end"]))
                if end <= start:
                    continue

                read_start = max(0, start - k)
                seq_iv = _pd.DataFrame({
                    "chrom": [chrom],
                    "start": [read_start],
                    "end": [end],
                })
                seq = gseq_extract(seq_iv)[0]
                seq_bytes = _numpy.frombuffer(seq.encode("latin-1"),
                                              dtype=_numpy.uint8)
                codes = _DNA_BASE_CODE[seq_bytes]

                positions = _numpy.arange(start, end, dtype=_numpy.int64)
                rel = positions - read_start
                out_bin = positions // resolution

                # Cover everything inside the input interval (R semantics).
                _numpy.add.at(covered, out_bin, 1)

                # Mask poisons unconditionally.
                if mask_arr is not None and len(mask_arr):
                    masked = _numpy.zeros(positions.shape[0], dtype=bool)
                    for ms, me in mask_arr:
                        if me <= start:
                            continue
                        if ms >= end:
                            break
                        lo = max(ms, start) - start
                        hi = min(me, end) - start
                        masked[lo:hi] = True
                    if masked.any():
                        _numpy.logical_or.at(any_na, out_bin[masked], True)

                # k-bp upstream available?
                no_ctx = rel < k
                if no_ctx.any():
                    _numpy.logical_or.at(any_na, out_bin[no_ctx], True)

                # Predicted-base codes (-1 = N -> unconditional NA).
                base_idx = codes[rel]
                base_n = base_idx < 0
                if base_n.any():
                    _numpy.logical_or.at(any_na, out_bin[base_n], True)

                # Compute k-mer context indices via sliding window.
                if k > 0 and len(codes) >= k:
                    win = _numpy.lib.stride_tricks.sliding_window_view(
                        codes, k
                    )
                else:
                    win = _numpy.empty((0, 0), dtype=codes.dtype)

                # ctx_idx[i] for position i corresponds to seq[rel[i]-k:rel[i]]
                ctx_idx = _numpy.full(positions.shape[0], -1, dtype=_numpy.int64)
                ctx_n = _numpy.zeros(positions.shape[0], dtype=bool)
                if win.size:
                    valid_ctx = (~no_ctx)
                    if valid_ctx.any():
                        ctx_offsets = rel[valid_ctx] - k
                        ctx_rows = win[ctx_offsets]
                        # Encode as base-4 integer; -1 anywhere -> N context.
                        weights = (1 << (2 * _numpy.arange(k - 1, -1, -1)))
                        has_n = (ctx_rows < 0).any(axis=1)
                        encoded = (ctx_rows * weights).sum(axis=1)
                        encoded = _numpy.where(has_n, -1, encoded)
                        ctx_idx[valid_ctx] = encoded
                        ctx_tmp = _numpy.zeros(
                            positions.shape[0], dtype=bool
                        )
                        ctx_tmp[valid_ctx] = has_n
                        ctx_n = ctx_tmp

                # Stratum bin lookup at pos - k.
                bin_query = positions - k
                stratum_bin = _numpy.full(positions.shape[0], -1,
                                          dtype=_numpy.int64)
                if bins is not None and len(bins):
                    starts_col = bins[:, 0]
                    ends_col = bins[:, 1]
                    bin_col = bins[:, 2]
                    insert = _numpy.searchsorted(starts_col, bin_query,
                                                 side="right") - 1
                    valid_q = insert >= 0
                    if valid_q.any():
                        bin_end = ends_col[insert[valid_q]]
                        candidate_bin = bin_col[insert[valid_q]]
                        within = bin_query[valid_q] < bin_end
                        stratum_bin[valid_q] = _numpy.where(
                            within, candidate_bin, -1
                        )
                stratum_invalid = (stratum_bin < 0)
                # Context-N: use n_policy (uniform vs NA).
                # Predicted-base-N: already poisoned above.
                # Sparse bin: use sparse_policy.
                # Strict valid: not no_ctx, not base_n, not ctx_n,
                #               not stratum_invalid, not sparse.
                sparse_arr = _numpy.zeros(positions.shape[0], dtype=bool)
                if any(bin_is_sparse):
                    sb = _numpy.asarray(bin_is_sparse)
                    valid_b = ~stratum_invalid
                    if valid_b.any():
                        sparse_arr[valid_b] = sb[stratum_bin[valid_b]]

                # Default: NA for invalid stratum, ctx-N if !n_uniform,
                # sparse if !sparse_uniform.
                contrib = _numpy.zeros(positions.shape[0], dtype=_numpy.float64)
                # Position contributes only if not NA-poisoned and
                # has a valid base.
                base_ok = ~base_n
                ctx_ok = ~no_ctx
                # Ctx-N path
                if n_uniform:
                    ctx_n_contrib = ctx_n & base_ok & ctx_ok
                else:
                    bad = ctx_n & base_ok & ctx_ok
                    if bad.any():
                        _numpy.logical_or.at(any_na, out_bin[bad], True)
                    ctx_n_contrib = _numpy.zeros_like(ctx_n)
                # Stratum invalid: unconditional NA (no policy).
                bad_stratum = (
                    stratum_invalid & ~ctx_n & base_ok & ctx_ok
                )
                if bad_stratum.any():
                    _numpy.logical_or.at(any_na, out_bin[bad_stratum], True)
                # Sparse path
                non_invalid = ~stratum_invalid & ~ctx_n & base_ok & ctx_ok
                if sparse_uniform:
                    sparse_contrib = sparse_arr & non_invalid
                else:
                    bad = sparse_arr & non_invalid
                    if bad.any():
                        _numpy.logical_or.at(any_na, out_bin[bad], True)
                    sparse_contrib = _numpy.zeros_like(sparse_arr)
                # Normal contribution
                normal = non_invalid & ~sparse_arr
                if normal.any():
                    valid_idx = _numpy.where(normal)[0]
                    bin_arr = stratum_bin[valid_idx].astype(int)
                    cidx = ctx_idx[valid_idx].astype(int)
                    bidx = base_idx[valid_idx].astype(int)
                    # Vectorized gather of log P(base | context, bin) for every
                    # scored bp at once (was a per-bp Python loop). Indices are
                    # all in-bounds here: `normal` already excludes invalid
                    # stratum / N-context / N-base / no-context positions.
                    raw = log_p_arr[bin_arr, cidx, bidx]
                    nan_pos = _numpy.isnan(raw)
                    if nan_pos.any():
                        bad_pos = valid_idx[nan_pos]
                        _numpy.logical_or.at(any_na, out_bin[bad_pos], True)
                    raw = cast(_numpy.ndarray, _numpy.where(nan_pos, 0.0, raw))
                    contrib[valid_idx] = raw
                if ctx_n_contrib.any():
                    contrib[ctx_n_contrib] = UNIFORM_LOGP
                if sparse_contrib.any():
                    contrib[sparse_contrib] = UNIFORM_LOGP

                _numpy.add.at(sums, out_bin, contrib)

        # Build output bin intervals + values for this chrom.
        bin_starts = _numpy.arange(num_out_bins, dtype=_numpy.int64) * resolution
        bin_ends = _numpy.minimum(bin_starts + resolution, chrom_size)
        values = _numpy.where(
            (covered == 0) | any_na,
            nan_f,
            sums,
        )
        # Drop entirely-uncovered bins from the output to keep file sizes
        # reasonable; misha fills uncovered positions with defval anyway.
        nonempty = covered > 0
        if not nonempty.any():
            continue
        idxs = _numpy.where(nonempty)[0]
        out_intervals_chunks.append(_pd.DataFrame({
            "chrom": [chrom] * idxs.size,
            "start": bin_starts[idxs],
            "end": bin_ends[idxs],
        }))
        out_values_chunks.append(values[idxs])

    if not out_intervals_chunks:
        raise ValueError("No bins were covered; check intervals.")

    out_intervals = _pd.concat(out_intervals_chunks, ignore_index=True)
    out_values = _numpy.concatenate(out_values_chunks)

    if description is None:
        description = f"gsynth_score({track})"
    if overwrite:
        # the track there is replaced once the new one is complete
        with _stage_tracks([track], overwrite=True) as (stage_dir,):
            _write_dense_direct(stage_dir, track, description, out_intervals, out_values, resolution, float("nan"))
        return
    gtrack_create_dense_direct(track, description, out_intervals, out_values, binsize=resolution)


# ---------------------------------------------------------------------------
# gsynth_random
# ---------------------------------------------------------------------------

def gsynth_random(
    *,
    intervals: _pd.DataFrame | None = None,
    nuc_probs: dict[str, float] | None = None,
    output: str | None = None,
    output_format: str = "misha",
    mask_copy: _pd.DataFrame | None = None,
    preserve_n: bool = True,
    n_samples: int = 1,
    seed: int | None = None,
    iterator: int = 1,
) -> list[str] | None:
    """Generate random genome sequences without a trained model.

    Produces random DNA sequences where each nucleotide is sampled
    independently according to the specified probabilities.  Unlike
    :func:`gsynth_sample`, no Markov context is used -- consecutive bases
    are statistically independent.  This is useful for generating baseline
    random sequences or sequences with a specific GC content.

    Parameters
    ----------
    intervals : DataFrame, optional
        Genomic intervals to generate.  If ``None``, uses all chromosomes.
    nuc_probs : dict, optional
        Nucleotide probabilities keyed by ``'A'``, ``'C'``, ``'G'``,
        ``'T'`` (case-insensitive). All four keys must be present exactly
        once; a dict with missing, extra, or duplicated keys raises
        ``ValueError``. Values are automatically normalised to sum to 1.
        Default is uniform (0.25 each).
    output : str, optional
        Output file path.  If ``None``, sequences are returned in memory.
        A path where the output, or with ``output_format="fasta"`` its
        ``.fai``, would overwrite a file of the working database (its
        ``chrom_sizes.txt`` or a sequence file, through a link too)
        raises ``ValueError`` before anything is done.
    output_format : {"misha", "fasta", "vector"}, default "misha"
        Output format:

        - ``"misha"`` -- misha binary ``.seq`` format. ``"seq"`` is
          accepted as a legacy alias.
        - ``"fasta"`` -- FASTA text format.
        - ``"vector"`` -- return sequences as a Python list of strings, in the
          order of the rows of *intervals*; the files are in genome order.
    mask_copy : DataFrame, optional
        Intervals where the original reference sequence is preserved
        instead of being randomly generated.
    preserve_n : bool, default True
        When ``True`` (default), positions whose original reference is
        ``N`` (or lowercase ``n``) are written to the output verbatim
        rather than filled with a random ACGT base. ``mask_copy``
        intervals take precedence. Set to ``False`` to recover the
        pre-0.1.34 behaviour.
    n_samples : int, default 1
        Number of independent samples to generate per interval.
    seed : int, optional
        Random seed for reproducibility.  If ``None``, the draws follow
        numpy's global generator, so ``numpy.random.seed`` reproduces them.
    iterator : int, default 1
        Not used: every base is drawn independently of its position, from
        *nuc_probs*, the first bases of each interval and those after an N
        included. Kept for R-misha API parity.

    Returns
    -------
    list of str or None
        List of nucleotide strings when *output* is ``None`` or
        *output_format* is ``"vector"``.  ``None`` otherwise (output is
        written to file).

    See Also
    --------
    gsynth_sample : Sample from a trained Markov model.
    gsynth_train : Train a Markov model for context-dependent sampling.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()

    Uniform random sequence:

    >>> seqs = pm.gsynth_random(
    ...     intervals=pm.gintervals(["1"], [0], [1000]),
    ...     seed=60427,
    ... )
    >>> len(seqs[0])
    1000
    """
    _checkroot()

    output_format = _normalize_output_format(output_format)
    if output is not None and output_format != "vector":
        _check_not_db_file(str(output), output_format)
    seed = _int_seed(seed)
    del iterator  # accepted for R parity; sampling is per-position regardless

    if intervals is None:
        intervals = gintervals_all()

    intervals = _maybe_load_intervals_set(intervals)

    # gsynth_random always uses k=5 (context doesn't matter since all
    # contexts share the same distribution, but the CDF matrix size and
    # the C++ context window must agree).
    random_k = 5
    num_kmers = 4 ** random_k  # 1024

    # Build uniform/custom CDF for a single bin
    if nuc_probs is None:
        probs = _numpy.array([0.25, 0.25, 0.25, 0.25])
    else:
        # Require exactly one each of A, C, G, T (case-insensitive, any
        # order). Previously missing keys silently defaulted to 0.25,
        # producing a wrong distribution. Matches R misha gsynth.random.
        upper_keys = [str(k).upper() for k in nuc_probs]
        if sorted(upper_keys) != ["A", "C", "G", "T"]:
            raise ValueError(
                "nuc_probs must be a dict with exactly one each of "
                "'A', 'C', 'G', 'T'"
            )
        by_base = {str(k).upper(): v for k, v in nuc_probs.items()}
        probs = _numpy.array(
            [by_base["A"], by_base["C"], by_base["G"], by_base["T"]],
            dtype=float,
        )
        if not _numpy.isfinite(probs).all():
            raise ValueError("nuc_probs values must be finite")
        if (probs < 0).any():
            raise ValueError("nuc_probs values must be non-negative")
        if probs.sum() == 0:
            raise ValueError("nuc_probs must have at least one positive value")
        probs = probs / probs.sum()

    cdf = _numpy.cumsum(probs)
    cdf[-1] = 1.0  # Ensure exact 1.0

    # Create CDF matrix for all contexts (same CDF for all)
    cdf_mat = _numpy.tile(cdf, (num_kmers, 1))  # num_kmers x 4
    cdf_list = [cdf_mat]  # Single bin

    assert isinstance(intervals, _pd.DataFrame)
    # Every position is in the single bin: each interval is one bin (0-based)
    n_positions = len(intervals)
    bin_indices = _numpy.zeros(n_positions, dtype=_numpy.int32)
    iter_starts = intervals["start"].to_numpy(dtype=_numpy.int64)
    iter_ends = intervals["end"].to_numpy(dtype=_numpy.int64)
    iter_ivids = _numpy.arange(n_positions, dtype=_numpy.int32)

    flat_breaks = [0.0, 1.0]  # Single bin

    py_mask_copy = _df2pymisha(mask_copy) if mask_copy is not None else None

    # The bases the Markov sampler fills without a context (the first k of an interval,
    # those after an N) are drawn from nuc_probs too
    with _output_files(output, output_format) as (fmt_code, output_path, fai_path):
        _raw2 = _pymisha.pm_gsynth_sample(
            cdf_list,
            flat_breaks,
            bin_indices,
            iter_starts,
            iter_ends,
            iter_ivids,
            _df2pymisha(intervals),
            py_mask_copy,
            output_path,
            fai_path,
            fmt_code,
            int(n_samples),
            seed,
            int(random_k),
            bool(preserve_n),
            cdf,
        )
    return _in_row_order(_raw2, intervals) if _raw2 is not None else None



# ---------------------------------------------------------------------------
# gsynth_replace_kmer
# ---------------------------------------------------------------------------

def gsynth_replace_kmer(
    target: str,
    replacement: str,
    *,
    intervals: _pd.DataFrame | None = None,
    output: str | None = None,
    output_format: str = "misha",
    check_composition: bool = True,
) -> list[str] | None:
    """Iteratively replace a k-mer in genome sequences.

    Scans each sequence and replaces every occurrence of *target* with
    *replacement*.  If a replacement creates a new instance of *target*
    (e.g., replacing ``"CG"`` with ``"GC"`` in the sequence ``"CCG"``
    produces ``"CGC"``), the new instance is also replaced.  The scan
    repeats until the sequence is completely free of *target*.

    When *target* and *replacement* are permutations of each other (e.g.,
    ``"CG"`` and ``"GC"``), the operation acts as a local "bubble sort" of
    nucleotides, preserving the total base counts and GC content of the
    genome.

    Parameters
    ----------
    target : str
        K-mer to remove.  Case-insensitive (converted to uppercase
        internally).
    replacement : str
        Replacement sequence.  Must be the same length as *target* and
        different from it (ignoring case).  It is written in upper case;
        the bases that are not replaced keep the case of the genome.
    intervals : DataFrame, optional
        Genomic intervals to process.  If ``None``, uses all chromosomes.
    output : str, optional
        Output file path.  If ``None``, sequences are returned in memory.
        A path where the output, or with ``output_format="fasta"`` its
        ``.fai``, would overwrite a file of the working database (its
        ``chrom_sizes.txt`` or a sequence file, through a link too)
        raises ``ValueError`` before anything is done.
    output_format : {"misha", "fasta", "vector"}, default "misha"
        Output format:

        - ``"misha"`` -- misha binary ``.seq`` format. ``"seq"`` is
          accepted as a legacy alias.
        - ``"fasta"`` -- FASTA text format.
        - ``"vector"`` -- return sequences as a Python list of strings, in the
          order of the rows of *intervals*; the files are in genome order.
    check_composition : bool, default True
        If ``True``, verify that *target* and *replacement* contain the
        same nucleotides (i.e., are anagrams).  Set to ``False`` to allow
        replacements that change base composition.

    Returns
    -------
    list of str or None
        List of modified nucleotide strings when *output* is ``None`` or
        *output_format* is ``"vector"``.  ``None`` otherwise (output is
        written to file).

    Raises
    ------
    ValueError
        If *target* or *replacement* is empty, if they differ in length,
        if they are identical (ignoring case), if
        ``check_composition=True`` and their nucleotide compositions differ,
        or if *output* is a file of the working database.

    See Also
    --------
    gsynth_sample : Markov-model-based genome synthesis.
    gsynth_random : Independent random nucleotide generation.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()

    Remove all CpG dinucleotides while preserving GC content:

    >>> seqs = pm.gsynth_replace_kmer(
    ...     "CG", "GC",
    ...     intervals=pm.gintervals(["1"], [0], [1000]),
    ... )
    >>> "CG" not in seqs[0]
    True
    """
    _checkroot()

    output_format = _normalize_output_format(output_format)

    if not target or not replacement:
        raise ValueError("target and replacement cannot be empty")
    if len(target) != len(replacement):
        raise ValueError("target and replacement must have the same length")

    # The sequence is matched and rewritten in upper case
    target = target.upper()
    replacement = replacement.upper()
    if target == replacement:
        raise ValueError("target and replacement cannot be identical (the comparison ignores case)")

    if check_composition and sorted(target) != sorted(replacement):
        raise ValueError(
            "target and replacement must have the same nucleotide composition "
            "when check_composition=True"
        )
    if output is not None and output_format != "vector":
        _check_not_db_file(str(output), output_format)

    if intervals is None:
        intervals = gintervals_all()

    intervals = _maybe_load_intervals_set(intervals)

    with _output_files(output, output_format, index=False) as (fmt_code, output_path, _):
        _raw3 = _pymisha.pm_gsynth_replace_kmer(
            target,
            replacement,
            _df2pymisha(intervals),
            output_path,
            fmt_code,
        )
    return _in_row_order(_raw3, intervals) if _raw3 is not None else None


# ---------------------------------------------------------------------------
# gsynth_forbid_kmer — analytical pattern forbid via transition zeroing
# ---------------------------------------------------------------------------

def gsynth_forbid_kmer(
    model: GsynthModel,
    pattern: str,
    check: bool = True,
) -> GsynthModel:
    """Return a new model whose samples avoid ``pattern`` as a substring.

    Analytically equivalent to rejection sampling on the output. Implemented
    by zeroing every transition whose ``(k+1)``-mer ``state||next`` contains
    ``pattern`` and renormalising per state-row. Pattern length is capped at
    ``model.k + 1`` (longer patterns span multiple transitions and cannot be
    forbidden locally).

    Useful for CpG-null, motif-null, or repeat-class-null synthetic
    backgrounds from a standard :func:`gsynth_train` model without
    retraining.

    Parameters
    ----------
    model : GsynthModel
        Trained model.
    pattern : str
        DNA over ``ACGT`` (either case; it is uppercased). Length
        ``<= model.k + 1``.
    check : bool, default True
        If True, prints a summary to stderr: the number of transitions
        zeroed, of bins they were in, and of state rows left without any
        count.

    Returns
    -------
    GsynthModel
        A new model. The input is not mutated.

    Raises
    ------
    TypeError
        If ``model`` is not a :class:`GsynthModel`.
    ValueError
        If ``pattern`` is empty, contains non-ACGT, or is longer than
        ``model.k + 1``.

    Notes
    -----
    A state row whose counts are all zeroed draws uniformly from the bases
    still allowed after it. States whose k-mer already contains ``pattern``
    (reachable only via the first k bases that :func:`gsynth_sample` draws
    without a context) have no allowed base and fall back to uniform
    sampling over all four, so the chain can slide the pattern out of the
    state window. The forbid guarantee resumes once the window no longer
    contains the pattern.

    See Also
    --------
    gsynth_sample, gsynth_train

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> model = pm.gsynth_forbid_kmer(pm.gsynth_train(), "CG", check=False)
    >>> seqs = pm.gsynth_sample(model, intervals=pm.gintervals("1", 0, 5000),
    ...                         output_format="vector", seed=60427)
    >>> "CG" in seqs[0]
    False
    """
    if not isinstance(model, GsynthModel):
        raise TypeError("model must be a GsynthModel")
    if not isinstance(pattern, str) or not pattern:
        raise ValueError(f"pattern must be non-empty DNA over ACGT (got: {pattern!r})")
    pattern = pattern.upper()
    if not all(c in "ACGT" for c in pattern):
        raise ValueError(f"pattern must be non-empty DNA over ACGT (got: '{pattern}')")
    L = len(pattern)
    k = int(model.k) if model.k is not None else 5
    if k + 1 < L:
        raise ValueError(
            f"pattern length {L} exceeds model.k + 1 = {k + 1}; cannot forbid "
            f"a pattern longer than a single transition"
        )

    base_map = {"A": 0, "C": 1, "G": 2, "T": 3}
    pat_vec = _numpy.array([base_map[c] for c in pattern], dtype=_numpy.int8)
    n_states = 4 ** k

    # flag_mat[state, next] = True iff the (k+1)-mer state||next contains
    # `pattern` as any L-length substring. (k+2-L) sliding windows.
    flag_mat = _numpy.zeros((n_states, 4), dtype=bool)
    n_windows = k + 2 - L
    for state in range(n_states):
        state_bases = _numpy.empty(k, dtype=_numpy.int8)
        tmp = state
        for i in range(k - 1, -1, -1):
            state_bases[i] = tmp % 4
            tmp //= 4
        for next_base in range(4):
            full = _numpy.concatenate([state_bases, [next_base]])
            hit = False
            for start in range(n_windows):
                if _numpy.array_equal(full[start:start + L], pat_vec):
                    hit = True
                    break
            flag_mat[state, next_base] = hit

    legal_next = ~flag_mat
    trapped_state = legal_next.sum(axis=1) == 0  # row has no legal next base

    # Build new counts/cdf lists without mutating the input model.
    out_counts: list[_numpy.ndarray | None] = []
    out_cdf:    list[_numpy.ndarray | None] = []

    n_zeroed_cells = 0
    n_affected_bins = 0
    n_empty_rows = 0

    for co_in in model.model_data["counts"]:
        if co_in is None:
            out_counts.append(None)
            out_cdf.append(None)
            continue
        co = _numpy.asarray(co_in, dtype=float).copy()
        z_here = int(((co != 0) & flag_mat).sum())
        if z_here > 0:
            n_affected_bins += 1
            n_zeroed_cells += z_here
        co[flag_mat] = 0.0

        rs = co.sum(axis=1)
        probs = _numpy.zeros_like(co)
        nz = rs > 0
        probs[nz] = co[nz] / rs[nz][:, None]
        empty_rows = _numpy.where(~nz)[0]
        if empty_rows.size > 0:
            n_empty_rows += int(empty_rows.size)
            for r in empty_rows:
                if trapped_state[r]:
                    probs[r] = 0.25
                else:
                    legal = legal_next[r]
                    n_legal = int(legal.sum())
                    probs[r, legal] = 1.0 / n_legal
                    probs[r, ~legal] = 0.0

        new_cdf = _numpy.cumsum(probs, axis=1)
        new_cdf[:, -1] = 1.0

        out_counts.append(co)
        out_cdf.append(new_cdf)

    if check:
        print(
            f"gsynth_forbid_kmer('{pattern}'): zeroed {n_zeroed_cells:,} "
            f"transitions across {n_affected_bins} bins; "
            f"{n_empty_rows} empty rows used uniform fallback.",
            file=_sys.stderr,
        )

    # Clone the model with new counts/cdf. dataclasses.replace preserves every
    # other field (total_kmers, total_n, prior_*, etc.) without manual listing.
    new_data = dict(model.model_data)
    new_data["counts"] = out_counts
    new_data["cdf"] = out_cdf
    return _dc_replace(model, model_data=new_data)


# ---------------------------------------------------------------------------
# gsynth_save / gsynth_load
# ---------------------------------------------------------------------------

def gsynth_save(model: GsynthModel, path: str, *, compress: bool = False) -> None:
    """Save a trained model to disk in .gsm format.

    Serialises a :class:`GsynthModel` to a cross-platform ``.gsm`` directory
    (or ZIP archive when *compress=True*) containing YAML metadata and raw
    binary arrays.  The file can later be restored with :func:`gsynth_load`.

    The ``.gsm`` format stores counts and CDFs as raw float64 arrays in
    row-major (C) order, making them readable from both Python and R without
    any language-specific serialisation quirks.

    Parameters
    ----------
    model : GsynthModel
        Trained model to save.
    path : str
        Destination path.  When *compress* is ``False`` (default), a directory
        is created at this path.  When ``True``, a ZIP archive is written.
        Parent directories are **not** created automatically.
    compress : bool, default False
        If ``True``, write a ZIP archive instead of a directory.

    Returns
    -------
    None

    Raises
    ------
    TypeError
        If *model* is not a :class:`GsynthModel`.

    See Also
    --------
    gsynth_load : Restore a model saved by this function.
    gsynth_train : Create a model.
    gsynth_convert : Convert legacy pickle models to ``.gsm`` format.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> model = pm.gsynth_train()
    >>> import tempfile, os
    >>> path = os.path.join(tempfile.mkdtemp(), "model.gsm")
    >>> pm.gsynth_save(model, path)
    """
    if not isinstance(model, GsynthModel):
        raise TypeError("model must be a GsynthModel")

    model_k = model.k
    num_kmers = 4 ** model_k

    # Build metadata dict
    total_bins = model.total_bins
    per_bin_kmers = model.per_bin_kmers
    per_bin_kmers_list = [int(x) for x in per_bin_kmers] if per_bin_kmers is not None else []

    dim_specs_out = []
    for spec in model.dim_specs:
        # bin_map is 1-based in the file, as R writes it, and null when it merges nothing
        bm = spec.get("bin_map")
        if bm is not None and list(bm) == list(range(len(bm))):
            bm = None
        ds = {
            "expr": str(spec.get("expr", "")),
            "breaks": [float(b) for b in spec.get("breaks", [])],
            "num_bins": int(spec.get("num_bins", 0)),
            "bin_map": [int(x) + 1 for x in bm] if bm is not None else None,
        }
        dim_specs_out.append(ds)

    # Use version 2 when k != 5 (non-default); version 1 for backward compat
    file_version = 2 if model_k != 5 else 1

    metadata = {
        "format": "gsynth_model",
        "version": file_version,
        "markov_order": int(model_k),
        "n_dims": int(model.n_dims),
        "dim_sizes": [int(x) for x in model.dim_sizes],
        "total_bins": int(total_bins),
        "pseudocount": float(model.pseudocount),
        "min_obs": int(model.min_obs),
        "iterator": (int(model.iterator) if model.iterator is not None else None),
        "total_kmers": int(model.total_kmers),
        "total_masked": int(model.total_masked),
        "total_n": int(model.total_n),
        "per_bin_kmers": per_bin_kmers_list,
        "dim_specs": dim_specs_out,
        # older pymisha wrote bin_map 0-based; this key marks the files that hold it 1-based
        "bin_map_base": 1,
        "prior_mode": str(getattr(model, "prior_mode", "uniform")),
        "marginal_fallbacks": int(getattr(model, "marginal_fallbacks", 0)),
        "data": {
            "counts": {
                "dtype": "float64",
                "shape": [int(total_bins), int(num_kmers), 4],
                "order": "C",
                "file": "counts.bin",
            },
            "cdf": {
                "dtype": "float64",
                "shape": [int(total_bins), int(num_kmers), 4],
                "order": "C",
                "file": "cdf.bin",
            },
        },
    }

    prior_matrix = getattr(model, "prior_matrix", None)
    prior_bytes: bytes | None = None
    if prior_matrix is not None:
        prior_arr = _numpy.ascontiguousarray(
            _numpy.asarray(prior_matrix, dtype=_numpy.float64)
        )
        if prior_arr.shape != (total_bins, 4):
            raise ValueError(
                f"prior_matrix must have shape ({total_bins}, 4), got "
                f"{prior_arr.shape}"
            )
        data_section = cast("dict[str, _Any]", metadata["data"])
        data_section["prior"] = {
            "dtype": "float64",
            "shape": [int(total_bins), 4],
            "order": "C",
            "file": "prior.bin",
        }
        prior_bytes = prior_arr.tobytes()
        # R misha reads the prior from here, one list of 4 per bin
        metadata["prior"] = prior_arr.tolist()

    # Stack arrays into contiguous float64
    counts_arr = _numpy.stack(model.model_data["counts"]).astype(_numpy.float64)
    cdf_arr = _numpy.stack(model.model_data["cdf"]).astype(_numpy.float64)

    metadata_bytes = _yaml.dump(metadata, default_flow_style=False, sort_keys=False).encode("utf-8")
    counts_bytes = counts_arr.tobytes()  # C order by default
    cdf_bytes = cdf_arr.tobytes()

    files = {"metadata.yaml": metadata_bytes, "counts.bin": counts_bytes, "cdf.bin": cdf_bytes}
    if prior_bytes is not None:
        files["prior.bin"] = prior_bytes

    # The files are renamed into place once all are written: a failed save leaves a model
    # already at path as it was
    if compress:
        with (_replaced_output(path) as tmp,
              _zipfile.ZipFile(tmp, "w", compression=_zipfile.ZIP_DEFLATED) as zf):
            for name, data in files.items():
                zf.writestr(name, data)
    else:
        _os.makedirs(path, exist_ok=True)
        with _contextlib.ExitStack() as stack:
            for name, data in files.items():
                with open(stack.enter_context(_replaced_output(_os.path.join(path, name))), "wb") as f:
                    f.write(data)


def _load_legacy_pickle(path: str) -> GsynthModel:
    """Load a legacy pickle-format GsynthModel.

    Parameters
    ----------
    path : str
        Path to the pickle file.

    Returns
    -------
    GsynthModel
        The deserialised model.

    Raises
    ------
    TypeError
        If the deserialised object is not a :class:`GsynthModel`.
    """
    with open(path, "rb") as f:
        model = restricted_load(
            f, extra_allowed_globals={("pymisha.gsynth", "GsynthModel")}
        )
    if not isinstance(model, GsynthModel):
        raise TypeError("Loaded object is not a GsynthModel")
    # Backfill min_obs for models created before it was added
    if not hasattr(model, "min_obs"):
        model.min_obs = 0
    # Backfill k for models created before variable k was added
    if not hasattr(model, "k"):
        model.k = 5
    # Backfill iterator for models saved before it was tracked.
    if not hasattr(model, "iterator"):
        model.iterator = None
    # Backfill prior fields for models saved before Dirichlet prior support:
    # a uniform prior, as R misha's gsynth.load backfills an old model
    if not hasattr(model, "prior_mode"):
        model.prior_mode = "uniform"
    if getattr(model, "prior_matrix", None) is None:
        model.prior_matrix = _numpy.full((int(model.total_bins), 4), 0.25)
    if not hasattr(model, "marginal_fallbacks"):
        model.marginal_fallbacks = 0
    return model


def _load_gsm_from_meta_and_files(metadata: dict[str, _Any], read_file: _Any) -> GsynthModel:
    """Build a GsynthModel from parsed metadata and a file-reader callable.

    Parameters
    ----------
    metadata : dict
        Parsed metadata.yaml content.
    read_file : callable
        ``read_file(name)`` returns bytes for the named file
        (``"counts.bin"`` or ``"cdf.bin"``).

    Returns
    -------
    GsynthModel
    """
    fmt = metadata.get("format")
    version = metadata.get("version")
    if fmt != "gsynth_model":
        raise ValueError(f"Unknown format: {fmt!r}")
    if version not in (1, 2):
        raise ValueError(f"Unsupported version: {version}")

    # Read k from metadata (default 5 for version 1 / legacy)
    model_k = int(metadata.get("markov_order", 5))
    if model_k < 1 or model_k > 10:
        raise ValueError(f"Invalid markov_order: {model_k}")
    num_kmers = 4 ** model_k

    total_bins = int(metadata["total_bins"])
    shape = (total_bins, num_kmers, 4)

    counts_raw = _numpy.frombuffer(read_file("counts.bin"), dtype=_numpy.float64).reshape(shape)
    cdf_raw = _numpy.frombuffer(read_file("cdf.bin"), dtype=_numpy.float64).reshape(shape)

    # Split into per-bin arrays; counts back to uint64
    counts_list = [counts_raw[i].astype(_numpy.uint64) for i in range(total_bins)]
    cdf_list = [cdf_raw[i].copy() for i in range(total_bins)]

    # Reconstruct dim_specs. bin_map is 1-based in the file (R, and pymisha with bin_map_base: 1)
    # except in older pymisha files: those written since marginal_fallbacks was added, and
    # earlier ones whose map has a 0. In memory it is 0-based.
    dim_specs = []
    for ds in metadata.get("dim_specs", []):
        num_bins = int(ds["num_bins"])
        bm = ds.get("bin_map")
        if bm is not None:
            bm = [int(x) for x in (bm if isinstance(bm, list) else [bm])]
            if "bin_map_base" in metadata:
                base = int(metadata["bin_map_base"])
            elif "marginal_fallbacks" in metadata:
                base = 0
            else:
                base = 0 if 0 in bm else 1
            bm = [x - base for x in bm]
            if len(bm) != num_bins or not all(0 <= x < num_bins for x in bm):
                raise ValueError(f"Invalid bin_map for dimension '{ds['expr']}': {ds['bin_map']}")
        spec = {
            "expr": ds["expr"],
            "breaks": ds["breaks"],
            "num_bins": ds["num_bins"],
            "bin_map": bm,
        }
        dim_specs.append(spec)

    per_bin_kmers_raw = metadata.get("per_bin_kmers", [])
    if per_bin_kmers_raw is not None and not isinstance(per_bin_kmers_raw, list):
        per_bin_kmers_raw = [per_bin_kmers_raw]  # YAML scalar -> list
    per_bin_kmers = (
        _numpy.atleast_1d(_numpy.array(per_bin_kmers_raw, dtype=_numpy.int64))
        if per_bin_kmers_raw
        else None
    )

    # Optional prior matrix (introduced in v0.1.34). R misha writes it into
    # metadata.yaml itself, one list of 4 per bin.
    prior_matrix = None
    data_section = metadata.get("data", {})
    if isinstance(data_section, dict) and "prior" in data_section:
        prior_meta = data_section["prior"]
        prior_shape = tuple(prior_meta["shape"])
        prior_matrix = _numpy.frombuffer(
            read_file(prior_meta["file"]), dtype=_numpy.float64
        ).reshape(prior_shape).copy()
    elif isinstance(metadata.get("prior"), list):
        rows = [_numpy.atleast_1d(_numpy.asarray(r, dtype=_numpy.float64)).ravel() for r in metadata["prior"]]
        ncol = len(rows[0]) if rows and all(len(r) == len(rows[0]) for r in rows) else 0
        if len(rows) != total_bins or ncol != 4:
            raise ValueError(f"Invalid prior in .gsm: got {len(rows)} x {ncol}, expected {total_bins} x 4")
        prior_matrix = _numpy.vstack(rows)
    else:
        # a model saved without a prior has a uniform one, as R misha loads it
        prior_matrix = _numpy.full((total_bins, 4), 0.25)
    prior_mode = str(metadata.get("prior_mode", "uniform"))

    # R misha writes a vector of length 1 as a YAML scalar
    dim_sizes_raw = metadata.get("dim_sizes", [])
    if dim_sizes_raw is not None and not isinstance(dim_sizes_raw, list):
        dim_sizes_raw = [dim_sizes_raw]

    return GsynthModel(
        k=model_k,
        n_dims=int(metadata.get("n_dims", 0)),
        dim_sizes=[int(x) for x in dim_sizes_raw or []],
        dim_specs=dim_specs,
        total_bins=total_bins,
        model_data={"counts": counts_list, "cdf": cdf_list},
        total_kmers=int(metadata.get("total_kmers", 0)),
        per_bin_kmers=per_bin_kmers,
        total_masked=int(metadata.get("total_masked", 0)),
        total_n=int(metadata.get("total_n", 0)),
        pseudocount=float(metadata.get("pseudocount", 1.0)),
        min_obs=int(metadata.get("min_obs", 0)),
        iterator=(
            int(metadata["iterator"])
            if metadata.get("iterator") is not None
            else None
        ),
        prior_mode=prior_mode,
        prior_matrix=prior_matrix,
        marginal_fallbacks=int(metadata.get("marginal_fallbacks", 0)),
    )


def _r_scalar(model: dict[str, _Any], name: str, default: _Any = None) -> _Any:
    """The value of a field of length 1 of an R object read by _r_serialize, *default* for NULL."""
    v = model.get(name)
    if v is None:
        return default
    items = list(v.flat) if isinstance(v, _numpy.ndarray) else v if isinstance(v, list) else [v]
    if len(items) != 1:
        raise ValueError(f"the field {name} of the model has {len(items)} values, not 1")
    x = items[0]
    return x.item() if isinstance(x, _numpy.generic) else x


def _load_r_model(path: str) -> GsynthModel:
    """A gsynth.model of R misha saved with saveRDS, loaded as gsynth_load loads the .gsm that R's
    gsynth.save writes from it, from the values R holds (the .gsm keeps 15 digits of the breaks,
    the pseudocount and the prior)."""
    from ._log import user_stacklevel
    from ._r_serialize import read as _r_read

    try:
        model = _r_read(path)
    except Exception as e:
        raise ValueError(f"Cannot read {path} as an R object saved with saveRDS: {e}") from e
    data = model.get("model_data") if isinstance(model, dict) else None
    if not isinstance(data, dict) or not isinstance(data.get("counts"), list) or not isinstance(data.get("cdf"), list):
        raise ValueError(f"{path} is an R object saved with saveRDS but not a gsynth.model")
    try:
        # as R's gsynth.save reads the model (and gsynth.load an old one, which has num_bins only)
        total_bins = int(_r_scalar(model, "total_bins", _r_scalar(model, "num_bins")))
        n_dims = int(_r_scalar(model, "n_dims", 0))
        k = int(_r_scalar(model, "k", 5))
        num_kmers = int(_r_scalar(model, "num_kmers", 4 ** k))
        dim_specs = []
        for spec in (model.get("dim_specs") or [])[:n_dims]:
            num_bins = int(_r_scalar(spec, "num_bins"))
            bin_map = spec.get("bin_map")
            if bin_map is not None:
                bin_map = [int(x) for x in _numpy.asarray(bin_map).ravel()]
                if bin_map == list(range(1, num_bins + 1)):
                    bin_map = None
            dim_specs.append({"expr": str(_r_scalar(spec, "expr")),
                              "breaks": [float(b) for b in _numpy.asarray(spec["breaks"]).ravel()],
                              "num_bins": num_bins, "bin_map": bin_map})
        metadata: dict[str, _Any] = {
            "format": "gsynth_model",
            "version": 1 if k == 5 else 2,
            "markov_order": k,
            "n_dims": n_dims,
            "dim_sizes": [int(x) for x in _numpy.asarray(model["dim_sizes"]).ravel()] if n_dims > 0 else [],
            "total_bins": total_bins,
            "pseudocount": float(_r_scalar(model, "pseudocount", 1.0)),
            "prior_mode": str(_r_scalar(model, "prior_mode", "uniform")),
            "min_obs": int(_r_scalar(model, "min_obs", 0)),
            "total_kmers": float(_r_scalar(model, "total_kmers", 0)),
            "total_masked": float(_r_scalar(model, "total_masked", 0)),
            "total_n": float(_r_scalar(model, "total_n", 0)),
            "per_bin_kmers": [float(x) for x in _numpy.asarray(model.get("per_bin_kmers", [])).ravel()],
            "dim_specs": dim_specs,
            "bin_map_base": 1,
            "marginal_fallbacks": int(_r_scalar(model, "marginal_fallbacks", 0)),
        }
        if model.get("prior") is not None:   # a matrix of total_bins rows, column-major
            prior = _numpy.asarray(model["prior"], dtype=_numpy.float64).ravel(order="F")
            if prior.size != 4 * total_bins:
                raise ValueError(f"the prior has {prior.size} values, not {4 * total_bins}")
            metadata["prior"] = prior.reshape(4, total_bins).T.tolist()
        it = model.get("iterator")
        if isinstance(it, _numpy.ndarray) and it.size == 1 and it.dtype.kind in "fiu" and \
                _math.isfinite(it.item()) and it.item() > 0:
            metadata["iterator"] = it.item()
        elif it is not None:
            _warnings.warn("The model's iterator is not a bin size and is not loaded; set model.iterator "
                           "after gsynth_load", stacklevel=user_stacklevel())

        def stack(mats: list[_Any], what: str) -> bytes:
            # each bin's num_kmers x 4 matrix, column-major in R, row-major (C order) in the .gsm
            if len(mats) != total_bins:
                raise ValueError(f"the model has {len(mats)} {what} matrices, not {total_bins}")
            out = _numpy.empty((total_bins, num_kmers, 4), dtype=_numpy.float64)
            for i, m in enumerate(mats):
                m = _numpy.asarray(m, dtype=_numpy.float64).ravel(order="F")
                if m.size != 4 * num_kmers:
                    raise ValueError(f"the {what} of bin {i + 1} have {m.size} values, not {4 * num_kmers}")
                out[i] = m.reshape(4, num_kmers).T
            return out.tobytes()

        files = {"counts.bin": stack(data["counts"], "counts"), "cdf.bin": stack(data["cdf"], "cdf")}
        return _load_gsm_from_meta_and_files(metadata, files.__getitem__)
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"{path} is not a valid R gsynth.model: {e}") from e


def gsynth_load(path: str) -> GsynthModel:
    """Load a trained model from disk.

    Auto-detects the format: ``.gsm`` directory, ``.gsm`` ZIP archive, a
    ``gsynth.model`` of R misha saved with ``saveRDS``, or legacy pickle.

    An R model loads as the ``.gsm`` that R's ``gsynth.save`` writes from it,
    with its values as R holds them (the ``.gsm`` keeps 15 digits of the
    breaks, the pseudocount and the prior) and its ``marginal_fallbacks``.
    As ``gsynth.save``, it keeps the model's iterator only when that is a
    bin size, and warns otherwise.

    Parameters
    ----------
    path : str
        Path to the saved model.  Can be a ``.gsm`` directory, a ZIP file,
        an ``.rds`` file (``saveRDS`` with any of its compressions), or a
        legacy pickle file.

    Returns
    -------
    GsynthModel
        The deserialised model, ready for use with :func:`gsynth_sample`.

    Raises
    ------
    TypeError
        If the deserialised object is not a :class:`GsynthModel`.
    FileNotFoundError
        If *path* does not exist.
    ValueError
        If the format or version is unrecognised, or the R object is not a
        ``gsynth.model``; the message names the formats read.

    See Also
    --------
    gsynth_save : Save a model to disk.
    gsynth_train : Create a new model from scratch.
    gsynth_sample : Sample sequences from the loaded model.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> model = pm.gsynth_train()
    >>> import tempfile, os
    >>> path = os.path.join(tempfile.mkdtemp(), "model.gsm")
    >>> pm.gsynth_save(model, path)
    >>> restored = pm.gsynth_load(path)
    >>> restored.total_bins == model.total_bins
    True
    """
    # Directory-based .gsm
    if _os.path.isdir(path):
        meta_path = _os.path.join(path, "metadata.yaml")
        if not _os.path.exists(meta_path):
            raise FileNotFoundError(f"metadata.yaml not found in {path}")
        with open(meta_path) as f:
            metadata = _yaml.safe_load(f)

        def read_file(name: str) -> bytes:
            with open(_os.path.join(path, name), "rb") as fh:
                return fh.read()

        return _load_gsm_from_meta_and_files(metadata, read_file)

    # File-based: a ZIP archive, an R model saved with saveRDS, or a legacy pickle
    if _os.path.isfile(path):
        from ._r_serialize import looks_like_rds

        if _zipfile.is_zipfile(path):
            with _zipfile.ZipFile(path, "r") as zf:
                names = zf.namelist()
                if "metadata.yaml" in names:
                    metadata = _yaml.safe_load(zf.read("metadata.yaml"))
                    return _load_gsm_from_meta_and_files(metadata, zf.read)
        with open(path, "rb") as fh:
            head = fh.read(6)
        if looks_like_rds(head):
            return _load_r_model(path)
        if head[:1] == b"\x80":   # a pickle (protocol 2 and later)
            return _load_legacy_pickle(path)
        try:
            return _load_legacy_pickle(path)
        except Exception as e:
            raise ValueError(
                f"Cannot read {path} as a gsynth model: it is not a .gsm (a directory or a ZIP "
                f"archive with metadata.yaml), an R gsynth.model saved with saveRDS, or a pymisha "
                f"pickle ({type(e).__name__}: {e})") from e

    raise FileNotFoundError(f"Path not found: {path}")


def gsynth_convert(input_path: str, output_path: str, *, compress: bool = False) -> None:
    """Convert a legacy pickle model to ``.gsm`` format.

    Reads a model from *input_path* (any format :func:`gsynth_load` reads,
    including legacy pickle and a model R misha saved with ``saveRDS``) and
    writes it to *output_path* in the cross-platform ``.gsm`` format:
    ``gsynth_save(gsynth_load(input_path), output_path)``.

    Parameters
    ----------
    input_path : str
        Path to the source model (pickle, ``.gsm`` directory, ZIP, or
        ``.rds``).
    output_path : str
        Destination path for the ``.gsm`` output.
    compress : bool, default False
        If ``True``, write a ZIP archive instead of a directory.

    Returns
    -------
    None

    See Also
    --------
    gsynth_save : Save a model in ``.gsm`` format.
    gsynth_load : Load a model from any supported format.

    Examples
    --------
    >>> import os, tempfile
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> d = tempfile.mkdtemp()
    >>> pm.gsynth_save(pm.gsynth_train(), os.path.join(d, "model.gsm"))
    >>> pm.gsynth_convert(os.path.join(d, "model.gsm"), os.path.join(d, "model.zip"), compress=True)
    >>> pm.gsynth_load(os.path.join(d, "model.zip")).k
    5
    """
    model = gsynth_load(input_path)
    gsynth_save(model, output_path, compress=compress)
