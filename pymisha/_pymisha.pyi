"""Type stubs for the _pymisha C++ extension module.

This module provides the low-level C++ bindings for PyMisha genomics
operations.  All functions use METH_VARARGS and accept positional
arguments only.

The ``intervals`` parameters typically receive the output of
``_df2pymisha(df)`` -- a list whose first element is a numpy object
array of column names followed by one numpy array per column.

Return types annotated as ``dict[str, numpy.ndarray]`` represent the
internal "PMDataFrame" wire format that is converted to a pandas
DataFrame by ``_pymisha2df()``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

# -- Exception class exported by the module -----------------------------------

class error(Exception): ...

# -- Database Management ------------------------------------------------------

def pm_dbinit(
    groot: str,
    uroot: str = ...,
    config: dict[str, Any] | None = ...,
    /,
) -> str | None:
    """Initialize database connection. Returns the warning gsetroot gives for the
    database's seq/genome.idx (``pm_gdb_check_genome_idx``), None if none.

    C++ signature: ``PyArg_ParseTuple(args, "s|sO", &groot, &uroot, &py_config)``
    """

def pm_gdb_chrom_order(groot: str, /) -> tuple[list[str], list[int], list[str], bool]:
    """The chromosomes of the database at ``groot`` by chrom id, as ``pm_dbinit``
    gives them: canonical names, sizes, the names in chrom_sizes.txt, and whether
    it is a per-chromosome database whose names get the "chr" prefix.

    C++ signature: ``PyArg_ParseTuple(args, "s", &groot)``
    """

def pm_gdb_check_genome_idx(
    groot: str, names: list[str] | None = ..., sizes: list[int] | None = ..., /
) -> str | None:
    """R misha's ``.gdb.check_genome_idx``: raises where gsetroot stops for the
    database's seq/genome.idx (sizes or order other than its chromosomes', a
    chromosome listed twice), and returns gsetroot's warning when only names
    differ, None otherwise. The chromosomes are those ``pm_gdb_chrom_order``
    gives, or ``names`` and ``sizes`` by chrom id.

    C++ signature: ``PyArg_ParseTuple(args, "s|OO", &groot, &names, &sizes)``
    """

def pm_chrom_files(dir: str, is_2d: bool, converting: bool = ..., /) -> dict[str, list[Any]]:
    """The per-chromosome files of a track or intervals set directory, as every
    reader finds them (R's ``gchrom_files``): one entry per file named by a
    chromosome (by a pair if ``is_2d``), by its canonical name or an alias.
    Keys ``chrom`` (or ``chrom1`` and ``chrom2``: canonical names), ``file`` and
    ``used`` (whether it is the file the readers open), and ``unnamed``: the
    other files of the directory, not named by a chromosome (pair), symlinks
    aside. ``converting``: the files next to an intervals set's index count, as
    a conversion packs them.

    C++ signature: ``PyArg_ParseTuple(args, "sp|p", &dir, &is_2d, &converting)``
    """

def pm_dbreload() -> None:
    """Reload database (re-scan tracks on disk)."""

def pm_dbunload() -> None:
    """Unload database and release resources."""

def pm_dbsetdatasets(datasets: list[str], /) -> None:
    """Set loaded dataset roots.

    C++ signature: ``PyArg_ParseTuple(args, "O", &py_datasets)``
    """

def pm_dbgetdatasets() -> list[str]:
    """Get loaded dataset roots."""

def pm_dbsetgwd(gwd: str, /) -> None:
    """Set the working directory (gdir_cd); the track list follows at the next pm_dbreload."""

def pm_gwd_is_subdir() -> bool:
    """Whether the working directory is a subdirectory, where names are relative to it."""

def pm_new_track_path(track: str, /) -> str:
    """The directory a new track of this name is created in."""

# -- Track Data Extraction & Analysis -----------------------------------------

def pm_extract(
    exprs: str | list[str],
    intervals: Any,
    iterator: int | float | None = ...,
    config: dict[str, Any] | None = ...,
    /,
) -> dict[str, np.ndarray] | None:
    """Extract track values over intervals.

    Returns a PMDataFrame dict (chrom, start, end, <expr_cols>, intervalID)
    or None when the iterator produces no intervals.

    C++ signature: ``PyArg_ParseTuple(args, "OO|OO", ...)``
    """

def pm_screen(
    expr: str,
    intervals: Any,
    iterator: int | float | None = ...,
    config: dict[str, Any] | None = ...,
    /,
) -> dict[str, np.ndarray] | None:
    """Screen intervals by logical expression.

    Returns a PMDataFrame dict (chrom, start, end) or None.

    C++ signature: ``PyArg_ParseTuple(args, "OO|OO", ...)``
    """

def pm_summary(
    expr: str,
    intervals: Any,
    iterator: int | float | None = ...,
    config: dict[str, Any] | None = ...,
    vtracks: dict[str, dict[str, Any]] | None = ...,
    /,
) -> dict[str, float]:
    """Summarize expression values over intervals.

    Returns dict with keys: 'Total intervals', 'NaN intervals', 'Min',
    'Max', 'Sum', 'Mean', 'Std dev'.

    C++ signature: ``PyArg_ParseTuple(args, "OO|OOO", ...)``
    """

def pm_quantiles(
    expr: str,
    percentiles: Sequence[float],
    intervals: Any,
    iterator: int | float | None = ...,
    config: dict[str, Any] | None = ...,
    vtracks: dict[str, dict[str, Any]] | None = ...,
    /,
) -> list[float]:
    """Compute expression quantiles.

    Returns a list of quantile values.

    C++ signature: ``PyArg_ParseTuple(args, "OOO|OOO", ...)``
    """

def pm_intervals_summary(
    expr: str,
    intervals: Any,
    iterator: int | float | None = ...,
    config: dict[str, Any] | None = ...,
    /,
) -> dict[str, np.ndarray] | None:
    """Summarize expression values per interval.

    Returns a PMDataFrame dict (chrom, start, end, Total intervals,
    NaN intervals, Min, Max, Sum, Mean, Std dev) or None.

    C++ signature: ``PyArg_ParseTuple(args, "OO|OO", ...)``
    """

def pm_intervals_quantiles(
    expr: str,
    percentiles: Sequence[float],
    intervals: Any,
    iterator: int | float | None = ...,
    config: dict[str, Any] | None = ...,
    /,
) -> dict[str, np.ndarray] | None:
    """Compute expression quantiles per interval.

    Returns a PMDataFrame dict (chrom, start, end, <percentile_cols>)
    or None.

    C++ signature: ``PyArg_ParseTuple(args, "OOO|OO", ...)``
    """

# -- Track Metadata & Management ----------------------------------------------

def pm_track_names() -> list[str]:
    """Get all track names in the database."""

def pm_track_info(track: str, /) -> dict[str, Any]:
    """Get track information (type, dimensions, bin_size, etc.).

    C++ signature: ``PyArg_ParseTuple(args, "s", &track_name)``
    """

def pm_unlisted_hint(names: list[str], /) -> str:
    """The sentence an error about *names* (not tracks of this session) ends with when some of
    them are tracks on disk that the session does not list; ``""`` otherwise.

    C++ signature: ``PyArg_ParseTuple(args, "O", &py_names)``
    """

def pm_track_path(track: str, /) -> str | None:
    """Get track directory path on disk.  Returns None if track does not exist.

    C++ signature: ``PyArg_ParseTuple(args, "s", &track_name)``
    """

def pm_track_dataset(track: str, /) -> str | None:
    """Get dataset root for a track.  Returns None if track does not exist.

    C++ signature: ``PyArg_ParseTuple(args, "O", &py_track)``
    """

def pm_chrom_ids(chroms: Sequence[str], /) -> list[int]:
    """The chrom id of each chromosome name (any of its names), -1 for an unknown name.

    C++ signature: ``PyArg_ParseTuple(args, "O", &py_chroms)``
    """

def pm_normalize_chroms(chroms: Sequence[str | int], unknown_none: bool = False, /) -> list[Any]:
    """Normalize chromosome names to canonical DB names; with ``unknown_none`` an
    unknown name gives None instead of an error.

    C++ signature: ``PyArg_ParseTuple(args, "O|p", &py_chroms, &unknown_none)``
    """

# -- Track Creation & Modification --------------------------------------------

def pm_track_convert_to_indexed(
    track: str, remove_old: bool = ..., /
) -> None:
    """Convert track to indexed format (track.idx + track.dat).

    C++ signature: ``PyArg_ParseTuple(args, "s|p", &track, &remove_old)``
    """

def pm_track_split_indexed_to_per_chrom(
    track_dir: str, chrom_names: Sequence[str], remove_indexed: bool = ..., /
) -> None:
    """Split a 1D indexed track back into per-chromosome files.

    Used by ``gtrack_copy`` for cross-db format conversion.

    C++ signature: ``PyArg_ParseTuple(args, "sO|p", &track_dir, &py_chrom_names, &remove_indexed)``
    """

def pm_track_pack_per_chrom_to_indexed(
    track_dir: str, chrom_names: Sequence[str], track_type: str, /
) -> None:
    """Pack per-chromosome files in a track directory into track.idx + track.dat.

    Takes explicit args so it works without active GROOT context. Per-chrom
    files are preserved alongside the indexed pair (pymisha read-path
    requirement).

    C++ signature: ``PyArg_ParseTuple(args, "sOs", &track_dir, &py_chrom_names, &track_type)``
    """

def pm_track_create_empty_indexed(track: str, /) -> None:
    """Create empty indexed track (empty track.idx + track.dat).

    C++ signature: ``PyArg_ParseTuple(args, "s", &track)``
    """

def pm_track_create_sparse(track: str, data: Any, /) -> None:
    """Create sparse track from intervals+values.

    ``data`` is the PMDataFrame wire format from ``_df2pymisha()``.

    C++ signature: ``PyArg_ParseTuple(args, "sO", &track, &py_data)``
    """

def pm_track_create_dense(track: str, data: Any, binsize: int, defval: float, func: str, /) -> None:
    """Create dense track from intervals+values.

    C++ signature: ``PyArg_ParseTuple(args, "sOIds", &track, &py_data, &binsize, &defval, &func)``
    """

def pm_import_track(
    track: str, format: str, source: Any, name: str, binsize: int, defval: float, func: str, tmpdir: str, /
) -> dict[str, Any] | None:
    """Create a track from the records of a file as they are read (dense, or sparse with ``binsize`` 0).

    ``source`` is a binary file object of WIG / bedGraph text (``format`` "wig"), the path of a bigWig
    ("bigwig") or an iterator of batches of records in any order ("records"). See PMTrackCreate.cpp.

    C++ signature: ``PyArg_ParseTuple(args, "ssOsIdss", ...)``
    """

def pm_track_create_expr(
    track: str,
    expr: str,
    intervals: Any,
    iterator: int | float | None = ...,
    config: dict[str, Any] | None = ...,
    /,
) -> None:
    """Create track from expression in streaming mode.

    C++ signature: ``PyArg_ParseTuple(args, "ssO|OO", ...)``
    """

def pm_set_create_dir_override(path: str, /) -> None:
    """Set thread-local override path for next pm_track_create_*.

    When set to a non-empty path, ``pm_track_create_*`` entries will mkdir
    into that path instead of the directory derived from the track name.
    Used by ``_atomic_track_create`` to write into a sibling tmp dir and
    rename atomically on success.

    C++ signature: ``PyArg_ParseTuple(args, "s", &path)``
    """

def pm_clear_create_dir_override() -> None:
    """Clear thread-local create_dir_override.

    After clearing, ``pm_track_create_*`` reverts to the default behavior of
    computing the track directory from the track name.
    """

def pm_readahead_stats(reset: bool = ..., buffer_bytes: int = ..., /) -> tuple[int, int]:
    """The WILLNEED calls the scans of this process made to read pages ahead, and
    the bytes they asked for (src/ReadAhead.h); ``reset`` sets both to 0 after
    reading them. ``buffer_bytes`` (tests) sets the most a buffer asks for, 0 the
    default of 64 MB."""

def pm_modify(
    track: str,
    expr: str,
    intervals: Any,
    iterator_policy: int,
    /,
) -> None:
    """Modify dense track values in-place.

    C++ signature: ``PyArg_ParseTuple(args, "ssOl", &track, &expr, &py_intervals, &iterator_policy)``
    """

def pm_smooth(
    track: str,
    expr: str,
    intervals: Any,
    iterator_policy: int,
    winsize: float,
    weight_thr: float,
    smooth_nans: int,
    alg: str,
    /,
) -> None:
    """Create smoothed track from expression.

    C++ signature: ``PyArg_ParseTuple(args, "ssOlddis", ...)``
    """

# -- Intervals & Iteration ----------------------------------------------------

def pm_intervals_all() -> dict[str, np.ndarray]:
    """Get all genome intervals (one per chromosome).

    Returns PMDataFrame dict (chrom, start, end).
    """

def pm_implicit_iterator(exprs: list[str], vtracks: dict[str, Any] | None = ..., /) -> int | str | None:
    """The iterator gextract's scan creates with no iterator: a bin size, a Sparse or Array
    track directory, or None for the scope intervals."""

def pm_iterate(
    intervals: Any,
    iterator: int | float | None = ...,
    config: dict[str, Any] | None = ...,
    /,
) -> dict[str, np.ndarray]:
    """Iterate intervals with iterator policy.

    Returns PMDataFrame dict (chrom, start, end, intervalID).

    C++ signature: ``PyArg_ParseTuple(args, "O|OO", ...)``
    """

def pm_seed(seed: int, /) -> None:
    """Set random seed.

    C++ signature: ``PyArg_ParseTuple(args, "l", &seed)``
    """

# -- Virtual Tracks & Neighbors -----------------------------------------------

def pm_vtrack_compute(
    spec: dict[str, Any],
    intervals: Any,
    config: dict[str, Any] | None = ...,
    /,
) -> npt.NDArray[np.float64]:
    """Compute virtual track values.

    Returns a 1-D float64 numpy array with one value per interval.

    C++ signature: ``PyArg_ParseTuple(args, "OO|O", &py_spec, &py_intervals, &py_config)``
    """

def pm_find_neighbors(
    intervals1: Any,
    intervals2: Any,
    maxneighbors: int,
    mindist: float,
    maxdist: float,
    na_if_notfound: int,
    use_intervals1_strand: int = ...,
    /,
) -> Any:
    """Find nearest neighbor intervals.

    C++ signature: ``PyArg_ParseTuple(args, "OOiddi|i", ...)``
    """

# -- Sequence ------------------------------------------------------------------

def pm_seq_extract(
    intervals: Any, config: dict[str, Any] | None = ..., /
) -> list[str]:
    """Extract DNA sequences for intervals.

    Returns a list of sequence strings.

    C++ signature: ``PyArg_ParseTuple(args, "O|O", ...)``
    """

def pm_pwm_score_roi(
    seqs: list[str], log_pssm: Any, avg_log: Any, neutral: bytes, neutral_policy: int, log_quarter: float,
    gaps: bytes | None, scan_fwd: int, scan_rev: int, mode: str, score_thresh: float, starts: Any, ends: Any,
    extend: int, spat_log: Any, spat_bin: int, spat_min: int, spat_max: int, /
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """PSSM scores of strings with a region of interest, extension or gaps, in double.

    C++ signature: ``PyArg_ParseTuple(args, "OOOOidOiisdOOLOLLL", ...)``
    """

def pm_pwm_windows(
    seqs: list[str], idx: Any, log_pssm: Any, avg_log: Any, unknown_log: float | None, bad: bytes | None,
    scan_fwd: int, scan_rev: int, spat_log: Any, spat_bin: int, mode: str, score_thresh: float, out: Any, /
) -> Any:
    """Window scores of a PSSM over strings, in double, reduced by mode.

    ``"lse"`` fills ``out`` with the window scores of the sequences ``idx`` (of one length);
    ``"max"`` and ``"count"`` return a float64 array; ``"pos"`` returns the positions and strands.

    C++ signature: ``PyArg_ParseTuple(args, "OOOOOOiiOisdO", ...)``
    """

def pm_seq_complement(seqs: list[Any], reverse: bool, /) -> list[str] | None:
    """Complements of a list of sequences, reversed with ``reverse``.

    None when an item is not a str of one byte a character.

    C++ signature: ``PyArg_ParseTuple(args, "O!p", ...)``
    """

def pm_seq_kmer_dist(
    intervals: Any, k: int, mask: list[tuple[str, Any, Any]] | None = ..., config: dict[str, Any] | None = ..., /
) -> npt.NDArray[np.int64]:
    """Counts of the k-mers of the sequences of intervals.

    Returns an int64 array of 4**k counts, in the order of the k-mers' base-4 codes.

    C++ signature: ``PyArg_ParseTuple(args, "Oi|OO", ...)``
    """

def pm_seq_onehot(
    chrom_names: list[str], chrom_codes: Any, starts: Any, revcomp: Any, out: Any, pad: bool,
    seq_root: str = ..., /
) -> None:
    """One-hot encode genomic windows into ``out`` (C-contiguous, shape (N, 4, L)).

    ``seq_root``, when it is not empty, is the root of another genome whose ``seq/`` the bases
    are read from, and whose chromosomes ``chrom_names`` are looked up in (the ``seq=``
    argument of ``gseq_onehot``).

    C++ signature: ``PyArg_ParseTuple(args, "OOOOOp|s", ...)``
    """

def pm_seq_codes(
    chrom_names: list[str], chrom_codes: Any, starts: Any, out: Any, seq_root: str = ..., /
) -> None:
    """Base codes of genomic windows into ``out`` (C-contiguous int8, shape (N, L)): A 0, C 1,
    G 2, T 3 in either case, 4 for any other base and outside the chromosome. ``seq_root`` is
    that of ``pm_seq_onehot``.

    C++ signature: ``PyArg_ParseTuple(args, "OOOO|s", ...)``
    """

def pm_seq_edited(
    chrom_names: list[str], chrom_idx: Any, starts: Any, length: int, e_chrom_idx: Any, e_start: Any,
    e_end: Any, e_seq: list[str], e_owner: Any, anchor: int, /
) -> Any:
    """Codes of genomic windows with edits applied, an (n, length) int8 array.

    Window i is ``[starts[i], starts[i] + length)`` of ``chrom_names[chrom_idx[i]]`` with the
    edits whose ``e_owner`` is i: ``e_seq`` replaces ``[e_start, e_end)``. ``anchor`` (0 left,
    1 right, 2 center) is the position that stays in place when the length changes, as in
    ``gseq_extract_edited``. Codes: A 0, C 1, G 2, T 3, other bases and positions outside the
    chromosome 4.

    C++ signature: ``PyArg_ParseTuple(args, "OOOLOOOOOi", ...)``
    """

def pm_seq_onehot_strings(seqs: list[Any], revcomp: bool, out: Any, /) -> None:
    """One-hot encode equal-length strings into ``out`` (C-contiguous, shape (N, 4, L)).

    C++ signature: ``PyArg_ParseTuple(args, "OpO", ...)``
    """

def pm_gseq_shuffle(
    seqs: list[str | None], k: int, n: int, seed: int, /
) -> list[str | None]:
    """Shuffle sequences keeping their k-mer counts (the core gseq.shuffle shares).

    Returns a flat list of len(seqs) * n strings, the n shuffles of the first
    sequence first; None for a None sequence.

    C++ signature: ``PyArg_ParseTuple(args, "OiiL", ...)``
    """

# -- Analysis / Stats ----------------------------------------------------------

def pm_partition(
    expr: str,
    breaks: list[float],
    intervals: Any,
    iterator: int | float | None = ...,
    include_lowest: bool = ...,
    config: dict[str, Any] | None = ...,
    /,
) -> dict[str, np.ndarray] | None:
    """Partition track values into bins.

    Returns dict with 'chrom', 'start', 'end', 'bin' arrays, or None
    if no values fall within bins.

    C++ signature: ``PyArg_ParseTuple(args, "OOO|OpO", ...)``
    """

def pm_dist(
    exprs: list[str],
    breaks_list: list[list[float]],
    intervals: Any,
    iterator: int | float | None = ...,
    include_lowest: bool = ...,
    config: dict[str, Any] | None = ...,
    vtracks: dict[str, dict[str, Any]] | None = ...,
    /,
) -> npt.NDArray[np.float64]:
    """Calculate distribution of track values over bins.

    Returns an N-dimensional numpy array of counts.

    C++ signature: ``PyArg_ParseTuple(args, "OOO|OpOO", ...)``
    """

def pm_lookup(
    exprs: list[str],
    breaks_list: list[list[float]],
    lookup_table: npt.ArrayLike,
    intervals: Any,
    iterator: int | float | None = ...,
    include_lowest: bool = ...,
    force_binning: bool = ...,
    config: dict[str, Any] | None = ...,
    /,
) -> dict[str, np.ndarray] | None:
    """Lookup table transform on binned track values.

    Returns PMDataFrame dict (chrom, start, end, value, intervalID)
    or None.

    C++ signature: ``PyArg_ParseTuple(args, "OOOO|OppO", ...)``
    """

def pm_sample(
    expr: str,
    n: int,
    intervals: Any,
    iterator: int | float | None = ...,
    config: dict[str, Any] | None = ...,
    /,
) -> npt.NDArray[np.float64] | None:
    """Sample values from track expression.

    Returns a 1-D float64 numpy array of sampled values, or None if
    no non-NaN data points exist.

    C++ signature: ``PyArg_ParseTuple(args, "OOO|OO", ...)``
    """

def pm_cor(
    exprs: list[str],
    intervals: Any,
    iterator: int | float | None = ...,
    method: str | None = ...,
    config: dict[str, Any] | None = ...,
    /,
) -> list[dict[str, float]] | None:
    """Compute correlation between expression pairs.

    Returns a list of dicts (one per pair), each containing at least
    'cor', 'n', 'n.na' and optionally 'cov', 'mean1', 'mean2', 'sd1',
    'sd2' for Pearson method. Returns None on error.

    C++ signature: ``PyArg_ParseTuple(args, "OO|OOO", ...)``
    """

def pm_segment(
    expr: str,
    intervals: Any,
    minsegment: float,
    maxpval: float,
    onetailed: int,
    iterator: int | float | None = ...,
    config: dict[str, Any] | None = ...,
    /,
) -> dict[str, np.ndarray] | None:
    """Segment track expression using Wilcoxon test.

    Returns PMDataFrame dict or None.

    C++ signature: ``PyArg_ParseTuple(args, "OOddi|OO", ...)``
    """

def pm_wilcox(
    expr: str,
    intervals: Any,
    winsize1: float,
    winsize2: float,
    maxpval: float,
    onetailed: int,
    what2find: int,
    iterator: int | float | None = ...,
    config: dict[str, Any] | None = ...,
    /,
) -> dict[str, np.ndarray] | None:
    """Sliding-window Wilcoxon test on track expression.

    Returns PMDataFrame dict or None.

    C++ signature: ``PyArg_ParseTuple(args, "OOdddii|OO", ...)``
    """

# -- Interval Set Operations ---------------------------------------------------

def pm_intervals_union(
    intervals1: Any, intervals2: Any, /
) -> dict[str, np.ndarray]:
    """Union of two interval sets.

    Returns dict with 'chrom', 'start', 'end' arrays.

    C++ signature: ``PyArg_ParseTuple(args, "OO", ...)``
    """

def pm_intervals_intersect(
    intervals1: Any, intervals2: Any, /
) -> dict[str, np.ndarray]:
    """Intersection of two interval sets.

    Returns dict with 'chrom', 'start', 'end' arrays.

    C++ signature: ``PyArg_ParseTuple(args, "OO", ...)``
    """

def pm_intervals_diff(
    intervals1: Any, intervals2: Any, /
) -> dict[str, np.ndarray]:
    """Difference of two interval sets (set1 - set2).

    Returns dict with 'chrom', 'start', 'end' arrays.

    C++ signature: ``PyArg_ParseTuple(args, "OO", ...)``
    """

def pm_intervals_canonic(
    intervals: Any, merge_touching: bool = ..., /
) -> tuple[dict[str, np.ndarray], npt.NDArray[np.int64]]:
    """Canonicalize intervals (sort + merge overlapping/touching).

    Returns a tuple of (intervals_dict, mapping_array) where
    mapping_array maps original indices to canonical indices.

    C++ signature: ``PyArg_ParseTuple(args, "O|p", ...)``
    """

def pm_intervals_random(
    size: int,
    n: int,
    dist_from_edge: float,
    chrom_intervals: Any,
    filter_intervals: Any | None,
    seed: int,
    /,
) -> dict[str, np.ndarray]:
    """Generate random non-overlapping genomic intervals (C++ fast path).

    Returns dict with 'chrom' (object array of strings), 'start' (int64
    array), and 'end' (int64 array).

    RNG is ``std::mt19937_64`` seeded with *seed*. Output is NOT
    bit-identical to the pure-Python implementation (which uses
    ``numpy.random``).

    C++ signature: ``PyArg_ParseTuple(args, "LLdOOL", ...)``
    """

def pm_intervals_covered_bp(intervals: Any, /) -> int:
    """Count total covered basepairs.

    C++ signature: ``PyArg_ParseTuple(args, "O", ...)``
    """

# -- Genome Synthesis ----------------------------------------------------------

def pm_gsynth_train(
    intervals: Any,
    bin_indices: Any,
    iter_starts: Any,
    iter_chroms: Any,
    breaks: list[float],
    bin_map: Any,
    mask: Any,
    pseudocount: float,
    k: int,
    iter_size: int,
    prior_mode: str,
    prior_matrix: Any,
    /,
) -> Any:
    """Train stratified Markov model.

    C++ signature: ``PyArg_ParseTuple(args, "OOOOOOOdiLsO", ...)``
    """

def pm_gsynth_sample(
    cdf_list: Any,
    breaks: Any,
    bin_indices: Any,
    iter_starts: Any,
    iter_chroms: Any,
    intervals: Any,
    mask_copy: Any,
    output_path: str,
    output_format: int,
    n_samples: int,
    seed: int | None,
    k: int,
    iter_size: int,
    preserve_n: bool,
    /,
) -> Any:
    """Sample synthetic genome.

    C++ signature: ``PyArg_ParseTuple(args, "OOOOOOOsiiOiLp", ...)``
    """

def pm_gsynth_replace_kmer(
    target: str,
    replacement: str,
    intervals: Any,
    output_path: str,
    output_format: int,
    /,
) -> Any:
    """Replace k-mers iteratively.

    C++ signature: ``PyArg_ParseTuple(args, "ssOsi", ...)``
    """

# -- Private Helpers -----------------------------------------------------------

def __pm_test_df() -> dict[str, np.ndarray]:
    """Test DataFrame conversion (internal)."""

def __read_df(df: Any, name: str = ..., /) -> None:
    """Read DataFrame from internal format (internal).

    C++ signature: ``PyArg_ParseTuple(args, "O|s", &py_df, &df_name)``
    """

def pm_gen_insu_track(
    tracks: list[str], track_dir: str, scale: int, res: int, min_diag_d: int,
    ignore_below: int, k_reg: float, /
) -> None: ...

def pm_pileup(
    tracks: list[list[str]], chroms: np.ndarray, centers: np.ndarray,
    binsize: int, radius: int, upper: bool, pooled: bool, /
) -> np.ndarray: ...

def pm_cgroup_memory_limit(proc_dir: str = ..., sys_root: str = ..., /) -> int:
    """The memory limit in bytes of the cgroup of this process and of its ancestors (v1 or v2), the
    lowest of them; 0 for none. Tests give proc_dir and sys_root as for pm_process_cpu_count."""

def pm_memory_budget() -> int:
    """The bytes a call that starts now may add to what the session holds, under the memory limit of
    the process's cgroup (PyMisha::memory_budget): CONFIG['max_mem_usage'] less the private memory
    of the process; 0 for no check."""

def pm_verify_memory(func: str, num_records: int, record_bytes: int, unit: str, has_chroms: bool, /) -> None:
    """The error of a result of num_records records of record_bytes bytes over pm_memory_budget()."""

def pm_process_cpu_count(proc_dir: str = ..., sys_root: str = ..., /) -> int:
    """The CPUs this process may run on: those of the calling thread's affinity mask (the CPUs
    online where there is no such call), at most the CPU bandwidth limit of its cgroup (v1 or v2)
    rounded up; at least 1. Tests give proc_dir (instead of /proc/self) and sys_root (prepended
    to the mount points) to read the cgroup files of their own.

    C++ signature: ``PyArg_ParseTuple(args, "|ss", &proc_dir, &sys_root)``
    """

def pm_track_2d_cool_open(
    tracks: list[str], chromid1: int, chromids2: list[int], col_offsets: list[int],
    binsize: int, row_offset: int, prefetch: bool, /
) -> tuple[Any, int]: ...

def pm_track_2d_cool_read(
    reader: Any, x0: int, x1: int, op: str, ones: bool, sizes: bool, max_points: int = 0, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, bool, int, int]: ...

def pm_track_2d_cool_coarsen(
    bin1: np.ndarray, bin2: np.ndarray, count: np.ndarray, parent_offsets: np.ndarray,
    child_offsets: np.ndarray, chromid1: int, mult: int, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...

def pm_track_2d_import_cool_pixels(
    track_dir: str, bin_starts: np.ndarray, bin_ends: np.ndarray, symmetric: bool,
    max_data_size: int, max_mem_usage_kb: int, /
) -> int: ...
