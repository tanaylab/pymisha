"""Export misha tracks to bedGraph and BigWig formats."""

from __future__ import annotations

import contextlib
import gzip
import numbers
import os
import shutil
import signal
import threading
import uuid
import warnings
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ._db_trash import _replaced_output
from ._log import get_logger, user_stacklevel
from ._shared import _checkroot, _pymisha
from .extract import gextract
from .intervals import (
    gintervals_all,
    gintervals_canonic,
    gintervals_chrom_sizes,
    gintervals_is_bigset,
    gintervals_load,
)

_logger = get_logger(__name__)


def gtrack_export_bedgraph(
    track: str,
    file: str,
    intervals: pd.DataFrame | str | None = None,
    iterator: int | None = None,
    name: str | None = None,
    header: bool = True,
) -> None:
    """Export a track or track expression to bedGraph format.

    Evaluates a track expression over the specified genomic intervals and
    writes the result in standard bedGraph format (4-column, tab-separated:
    chrom, start, end, value). NaN values are omitted from the output. The
    lines are those R misha writes: values as R's ``as.character()`` writes
    them (15 significant digits), coordinates as integers.

    If the output file path ends in ``.gz``, the output is gzip-compressed.

    Parameters
    ----------
    track : str
        Track name or track expression (e.g. ``"dense_track"`` or
        ``"dense_track * 2"``).
    file : str
        Output file path. If it ends in ``.gz``, output is gzip-compressed.
    intervals : DataFrame, str or None, optional
        Genomic intervals to export, or the name of an interval set. If
        ``None`` (default), the entire genome is used. Overlapping intervals
        are merged first, so each base is written once.
    iterator : int or None, optional
        Iterator bin size. If ``None`` (default), the iterator is
        determined automatically from the track expression.
    name : str or None, optional
        Track name for the bedGraph header line. If ``None`` (default),
        uses the ``track`` parameter value.
    header : bool, default True
        Write the ``track type=bedGraph`` header line. Set to ``False``
        for consumers that reject it (e.g. ``bedGraphToBigWig``).

    Returns
    -------
    None
        Called for its side effect of writing a file.

    Raises
    ------
    ValueError
        If the track does not exist or is a 2D track.
    FileNotFoundError
        If the output directory does not exist.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gtrack_export_bedgraph("dense_track", "/tmp/dense.bedgraph")  # doctest: +SKIP
    """
    _export_bedgraph(track, file, intervals, iterator, name, header)


# Rows formatted in one call to the C++ formatter
_BEDGRAPH_CHUNK_ROWS = 1 << 20


def _export_bedgraph(
    track: str,
    file: str,
    intervals: pd.DataFrame | str | None,
    iterator: int | None,
    name: str | None,
    header: bool,
    chroms: list[str] | None = None,
) -> None:
    """gtrack_export_bedgraph with the chromosomes written in the order of *chroms* (names), genome
    order if None (R misha's .gtrack_export_bedgraph)."""
    _checkroot()

    if not isinstance(track, str):
        raise TypeError("'track' must be a string (track name or expression)")

    if not isinstance(file, str):
        raise TypeError("'file' must be a string (output file path)")

    # Check for 2D tracks
    try:
        from .tracks import _track_core_info

        info = _track_core_info(track, brief=True)
        if info.get("dimensions") == 2:
            raise ValueError("2D tracks are not supported by bedGraph export")
    except _pymisha.error:      # a ValueError too: first
        # gtrack_info may fail for track expressions or virtual tracks
        _logger.debug("no track info for %r; treating it as an expression or virtual track",
                      track, exc_info=True)
    except ValueError as e:
        if "2D tracks are not supported" in str(e):
            raise
        # Track expression or virtual track -- that's fine

    # Check output directory exists
    output_dir = os.path.dirname(file) or "."
    if not os.path.isdir(output_dir):
        raise FileNotFoundError(
            f"Cannot write to '{file}': directory does not exist"
        )

    if name is None:
        name = track

    # Extract the data. Overlapping intervals would extract the same bins twice, and bedGraph does
    # not allow overlapping records, so they are merged first.
    kwargs: dict = {}
    if iterator is not None:
        kwargs["iterator"] = iterator

    def extract_canonic(intervals):
        canonic = gintervals_canonic(intervals, unify_touching_intervals=False)
        return None if canonic is None else gextract(track, intervals=canonic, **kwargs)

    if intervals is None:
        data = gextract(track, intervals=gintervals_all(), **kwargs)
    elif isinstance(intervals, str) and gintervals_is_bigset(intervals):
        # a big intervals set is read one chromosome at a time
        parts = [extract_canonic(gintervals_load(intervals, chrom=str(chrom)))
                 for chrom in gintervals_chrom_sizes(intervals)["chrom"]]
        parts = [p for p in parts if p is not None and len(p)]
        data = pd.concat(parts, ignore_index=True) if parts else None
    else:
        data = extract_canonic(intervals)

    # gextract returns None when the intervals hold no values (e.g. a sparse track)
    value_col = track
    if data is None or len(data) == 0:
        warnings.warn(
            "The track has no values in the intervals; output file will contain only the header",
            stacklevel=user_stacklevel(),
        )
        data = None
    else:
        # the value column is named after the track expression
        if value_col not in data.columns:
            value_col = next(c for c in data.columns if c not in {"chrom", "start", "end", "intervalID"})
        if data[value_col].isna().all():
            warnings.warn(
                "All values are NaN; output file will contain only the header",
                stacklevel=user_stacklevel(),
            )

    # Write output
    # gzip at level 6, the default of zlib, of the gzip command and of R's gzfile(): on bedGraph
    # text, 3 times the speed of level 9 (Python's default) for a file 2% larger
    use_gz = file.endswith(".gz")
    with (_replaced_output(file, keep_name=True) as tmp,
          gzip.open(tmp, "wb", compresslevel=6) if use_gz else open(tmp, "wb") as f):
        if header:
            f.write(f'track type=bedGraph name="{name}"\n'.encode())
        if data is not None:
            _write_bedgraph_lines(f, data, value_col)


def _write_bedgraph_lines(f: Any, data: pd.DataFrame, value_col: str) -> None:
    """Writes the bedGraph lines of the rows of *data* whose value is not NaN to the binary stream
    *f*, rows in genome order (chromosome as in the genome database), then start. The lines are R
    misha's: paste(chrom, sprintf("%.0f", start), sprintf("%.0f", end), value, sep = "\t")."""
    genome_chroms = [str(c) for c in gintervals_all()["chrom"]]
    rank = {c: i for i, c in enumerate(genome_chroms)}
    chrom = pd.Categorical(data["chrom"].astype(str))
    # a chromosome the order does not name sorts last, as NA in R's order()
    chrom_rank = np.array([rank.get(c, len(rank)) for c in chrom.categories], dtype=np.int64)[chrom.codes]
    start = data["start"].to_numpy(dtype=np.int64)
    ord_ = np.lexsort((start, chrom_rank))
    codes = chrom.codes.astype(np.int32)[ord_]
    names = [str(c) for c in chrom.categories]
    start = start[ord_]
    end = data["end"].to_numpy(dtype=np.int64)[ord_]
    value = data[value_col].to_numpy(dtype=np.float64)[ord_]
    for b in range(0, len(value), _BEDGRAPH_CHUNK_ROWS):
        e = b + _BEDGRAPH_CHUNK_ROWS
        f.write(_pymisha.pm_bedgraph_lines(codes[b:e], names, start[b:e], end[b:e], value[b:e]))


def gtrack_export_bigwig(
    track: str | Sequence[str],
    file: str | Sequence[str],
    intervals: pd.DataFrame | str | None = None,
    iterator: int | None = None,
    *,
    workers: int = 1,
) -> None:
    """Export a track or track expression to BigWig format, or several, one file each.

    The track expression is evaluated over the intervals as by :func:`gextract`, one batch of
    chromosomes at a time, and the values are written to the file as they are extracted, so the
    whole genome's values are never held in memory. Overlapping intervals are merged first, so
    each base is written once. NaN values are not written. Values are stored as 32-bit floats, as
    in every bigWig file.

    The file is written by pymisha itself (the same C++ writer as R misha's); no external tool is
    needed. Runs of bins of equal size (as from a dense track or a numeric iterator) are stored as
    fixedStep sections, other values as bedGraph sections. The file has zoom levels (summaries at
    coarser resolutions), which genome browsers and UCSC's ``bigWigSummary`` use for zoomed-out
    views. Chromosomes are written in the order of their names (as the bigWig format requires),
    and every chromosome of the genome is listed in the file, also those without values.

    The file is written under a temporary name in the same directory and renamed to *file* once
    it is complete, so an export that fails or is interrupted leaves a file already at *file*
    unchanged.

    A list of tracks is exported to one file per track: *file* is then a list of paths, one per
    track, or a directory, in which the file of each track is ``<track>.bw``. Each file is the
    one an export of its track alone writes, byte for byte, whatever *workers* is. With
    *workers* above 1, that many tracks at most are exported at a time, each in a process of its
    own, forked from this one (so the virtual tracks of the session can be exported). Such a
    process does not multitask, compresses on ``CONFIG['max_processes'] // workers`` threads (at
    least one), and reports no progress: the call reports the tracks done instead. A track that
    fails does not stop the others: once they are done, a ``RuntimeError`` names each track that
    failed, with its error. A track that fails leaves no file, and a file already at its path
    stays as it was. The warnings of the exports are given once they are done, in the order of
    the tracks, each preceded by its track. Ctrl-C stops every export, and leaves no file of the
    tracks not finished.

    Parameters
    ----------
    track : str or list of str
        Track name or track expression, or a list of them.
    file : str or list of str
        Output file path (typically ending in ``.bw`` or ``.bigwig``). With a list of tracks, a
        list of paths, one per track, or a directory that exists; a directory takes tracks given
        by name (of a track or a virtual track), not expressions.
    intervals : DataFrame, str or None, optional
        Genomic intervals to export, or the name of an interval set. If ``None`` (default), the
        entire genome is used.
    iterator : int or None, optional
        Iterator bin size. If ``None`` (default), the iterator is
        determined automatically from the track expression.
    workers : int, default 1
        With a list of tracks, how many are exported at a time, each in a forked process; 1
        exports them one after another in this process.

    Returns
    -------
    None
        Called for its side effect of writing a file.

    Raises
    ------
    ValueError
        If the track is a 2D track. With a list of tracks: if it is empty, if two tracks would be
        written to the same file, or if *file* is a directory and a track is not a name.
    FileNotFoundError
        If the output directory does not exist.
    NotADirectoryError
        With a list of tracks, if *file* is a path but not of a directory.
    PermissionError
        If the output directory, or a file already at *file*, is not writable.
    RuntimeError
        With a list of tracks, if any of them failed; the others are written.

    Examples
    --------
    >>> import os, tempfile
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> f = os.path.join(tempfile.mkdtemp(), "dense.bw")
    >>> pm.gtrack_export_bigwig("dense_track", f)
    >>> pm.gintervals_import_bigwig(f, pm.gintervals("1", 0, 100))
      chrom  start  end     value
    0  chr1      0   50  0.177778
    1  chr1     50  100  0.160000

    Several tracks, two at a time, into a directory:

    >>> d = tempfile.mkdtemp()
    >>> pm.gtrack_export_bigwig(["dense_track", "sparse_track"], d, workers=2)
    >>> sorted(os.listdir(d))
    ['dense_track.bw', 'sparse_track.bw']
    """
    _checkroot()

    if isinstance(workers, bool) or not isinstance(workers, numbers.Integral) or workers < 1:
        raise ValueError("workers must be a positive integer")

    if isinstance(track, (list, tuple)):
        _export_bigwig_many(list(track), file, intervals, iterator, int(workers))
        return

    if not isinstance(track, str):
        raise TypeError("'track' must be a string (track name or expression) or a list of them")

    _export_bigwig(track, file, intervals, iterator)


def _export_bigwig(
    track: str,
    file: str,
    intervals: pd.DataFrame | str | None,
    iterator: int | None,
    tmp: str | None = None,
) -> None:
    """gtrack_export_bigwig of one track (R misha's gtrack.export_bigwig), written under the
    temporary name *tmp* (one of _bigwig_tmp if None)."""
    if not isinstance(file, str):
        raise TypeError("'file' must be a string (output file path)")

    # Check output directory exists
    _check_output_dir(file)

    # Check for 2D tracks
    try:
        from .tracks import _track_core_info

        info = _track_core_info(track, brief=True)
        if info.get("dimensions") == 2:
            raise ValueError("2D tracks are not supported by BigWig export")
    except _pymisha.error:      # a ValueError too: first
        _logger.debug("no track info for %r; treating it as an expression or virtual track",
                      track, exc_info=True)
    except ValueError as e:
        if "2D tracks are not supported" in str(e):
            raise

    # The chromosomes in the order of the file: by name, byte by byte, as the bigWig format's
    # chromosome tree is keyed ("1", "10", "2"), which is not the genome order of a database whose
    # chromosomes are 1, 2, ..., 10. Chromosome id i of the file is file_chroms[i].
    genome = gintervals_all()
    genome_chroms = [str(c) for c in genome["chrom"]]
    order = sorted(range(len(genome_chroms)), key=lambda i: genome_chroms[i].encode())
    file_chroms = [genome_chroms[i] for i in order]
    file_sizes = genome["end"].to_numpy(dtype=np.int64)[order]
    genome = pd.DataFrame({"chrom": file_chroms, "start": 0, "end": file_sizes})

    groups = _bigwig_batches(intervals, iterator, genome, file_chroms)

    kwargs: dict = {}
    if iterator is not None:
        kwargs["iterator"] = iterator
    rank = {c: i for i, c in enumerate(file_chroms)}

    # The file is written under a temporary name in the same directory and renamed over *file*
    # only once it is complete, so an export that fails (or is interrupted) at any point leaves a
    # file already at the path as it was, and no partial file behind. A symbolic link is written
    # through, to the file it points to, as when the file was written in place.
    dest = _bigwig_dest(file)
    if tmp is None:
        tmp = _bigwig_tmp(dest)
    success = False
    try:
        state = _pymisha.pm_bigwig_create(tmp, file_chroms, file_sizes)
        for group in groups:
            for intervs in group():
                data = gextract(track, intervals=intervs, colnames="value", **kwargs)
                if data is None or not len(data):
                    continue
                chrom = pd.Categorical(data["chrom"].astype(str))
                cat_ids = np.array([rank.get(c, -1) for c in chrom.categories], dtype=np.int64)
                ids = cat_ids[chrom.codes]
                start = data["start"].to_numpy(dtype=np.int64)
                rows = np.lexsort((start, ids))
                state = _pymisha.pm_bigwig_append(
                    tmp, state, ids[rows], start[rows], data["end"].to_numpy(dtype=np.int64)[rows],
                    data["value"].to_numpy(dtype=np.float64)[rows],
                )
        num_records = _pymisha.pm_bigwig_finish(tmp, state)
        if os.path.exists(dest):
            shutil.copymode(dest, tmp)
        os.replace(tmp, dest)
        success = True
    finally:
        if not success and os.path.lexists(tmp):
            os.unlink(tmp)

    if num_records == 0:
        warnings.warn(
            "The track has no values in the intervals; the bigWig file holds no data",
            stacklevel=user_stacklevel(),
        )


def _check_output_dir(file: str) -> None:
    """Raises FileNotFoundError if the directory of *file* does not exist."""
    output_dir = os.path.dirname(file) or "."
    if not os.path.isdir(output_dir):
        raise FileNotFoundError(
            f"Cannot write to '{file}': directory does not exist"
        )


def _bigwig_dest(file: str) -> str:
    """The file a bigWig export to *file* writes: the file a symbolic link points to, else
    *file*. Raises if it is a directory or is not writable."""
    dest = os.path.realpath(file) if os.path.islink(file) else file
    if os.path.isdir(dest):
        raise IsADirectoryError(f"Cannot write to '{file}': it is a directory")
    dest_dir = os.path.dirname(dest)
    if not os.access(dest_dir or ".", os.W_OK) or (os.path.exists(dest) and not os.access(dest, os.W_OK)):
        raise PermissionError(f"Cannot write to '{file}': permission denied")
    return dest


def _bigwig_tmp(dest: str) -> str:
    """A temporary name for the bigWig file *dest* while it is written, in its directory."""
    dest_dir, dest_name = os.path.split(dest)
    return os.path.join(dest_dir, f".{dest_name}.{uuid.uuid4().hex[:12]}.tmp")


def _export_bigwig_one(track: str, file: str, intervals: Any, iterator: Any,
                       tmp: str) -> tuple[list[tuple[str, type[Warning]]], Exception | None]:
    """A track of _export_bigwig_many: the warnings of its export and the exception it raised
    (None if it did not)."""
    error = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            _export_bigwig(track, file, intervals, iterator, tmp=tmp)
        except Exception as exc:
            _logger.debug("bigWig export of %r failed", track, exc_info=True)
            error = exc
    return [(str(w.message), w.category) for w in caught], error


def _export_bigwig_worker(job: tuple[Any, ...]) -> tuple[list[tuple[str, type[Warning]]], Exception | None]:
    """A process of _export_bigwig_many: _export_bigwig_one on *threads* threads, without
    progress reports."""
    track, file, tmp, intervals, iterator, threads = job
    from . import _shared

    _shared.CONFIG["max_processes"] = threads
    _shared.CONFIG["progress"] = False
    return _export_bigwig_one(track, file, intervals, iterator, tmp)


@contextlib.contextmanager
def _ctrl_c_noted() -> Iterator[list[bool]]:
    """Yields a list that holds True once a Ctrl-C in the block raised: a call to C++ that Ctrl-C
    stops raises pymisha.error ("Command interrupted!"), not KeyboardInterrupt. Only in the main
    thread, where Python runs its signal handlers, and when the handler of SIGINT is Python's."""
    seen: list[bool] = []
    prev = signal.getsignal(signal.SIGINT)
    if threading.current_thread() is not threading.main_thread() or not callable(prev):
        yield seen
        return

    def handler(signum: int, frame: Any) -> None:
        try:
            prev(signum, frame)
        except BaseException:
            seen.append(True)
            raise

    signal.signal(signal.SIGINT, handler)
    try:
        yield seen
    finally:
        signal.signal(signal.SIGINT, prev)


def _export_bigwig_many(
    tracks: list[Any],
    file: Any,
    intervals: pd.DataFrame | str | None,
    iterator: int | None,
    workers: int,
) -> None:
    """gtrack_export_bigwig of a list of tracks (see there)."""
    from . import _shared
    from .expr import _IDENTIFIER_RE
    from .extract import _effective_max_procs

    if not all(isinstance(t, str) for t in tracks):
        raise TypeError("'track' must be a list of strings (track names or expressions)")
    if not tracks:
        raise ValueError("'track' is an empty list: no track to export")

    if isinstance(file, str):
        if not os.path.isdir(file):
            if os.path.exists(file):
                raise NotADirectoryError(f"Cannot write to '{file}': with a list of tracks, 'file' is a directory "
                                         "or a list of paths")
            raise FileNotFoundError(f"Cannot write to '{file}': directory does not exist")
        for t in tracks:
            if not _IDENTIFIER_RE.fullmatch(t):
                raise ValueError(f"'{t}' is not a track name, so it has no file in the directory '{file}': "
                                 "give a list of paths, one per track")
        files = [os.path.join(file, f"{t}.bw") for t in tracks]
    elif isinstance(file, (list, tuple)):
        files = list(file)
        if not all(isinstance(f, str) for f in files):
            raise TypeError("'file' must be a list of strings (output file paths)")
        if len(files) != len(tracks):
            raise ValueError(f"'file' holds {len(files)} paths for {len(tracks)} tracks")
    else:
        raise TypeError("With a list of tracks, 'file' must be a directory or a list of paths")

    # Checked before any track is exported, so that a mistake in the paths does not show only
    # once the others are done
    tmps = []
    written: dict[str, int] = {}
    for i, f in enumerate(files):
        _check_output_dir(f)
        dest = _bigwig_dest(f)
        key = os.path.realpath(dest)
        if key in written:
            j = written[key]
            raise ValueError(f"Tracks '{tracks[j]}' and '{tracks[i]}' would both be written to '{f}'")
        written[key] = i
        tmps.append(_bigwig_tmp(dest))

    failed: dict[int, BaseException] = {}
    caught: dict[int, list[tuple[str, type[Warning]]]] = {}

    def done(i: int, ok: bool | None, res: Any) -> None:
        if ok:
            caught[i], error = res
            if error is not None:
                failed[i] = error
        elif ok is None:
            failed[i] = RuntimeError(_shared._dead_worker_message([res]))
        else:
            failed[i] = res

    n_procs = min(workers, len(tracks))
    try:
        if n_procs == 1:
            with _ctrl_c_noted() as ctrl_c:
                for i, (t, f) in enumerate(zip(tracks, files, strict=True)):
                    done(i, True, _export_bigwig_one(t, f, intervals, iterator, tmps[i]))
                    if ctrl_c:
                        raise KeyboardInterrupt
        else:
            threads = max(1, _effective_max_procs(_shared.CONFIG) // n_procs)
            jobs = [(t, f, tmp, intervals, iterator, threads) for t, f, tmp in zip(tracks, files, tmps, strict=True)]
            with _shared._progress_context(None, total=len(jobs), desc="gtrack_export_bigwig") as cb:
                ended = 0

                def done_reported(i: int, ok: bool | None, res: Any) -> None:
                    nonlocal ended
                    done(i, ok, res)
                    ended += 1
                    if cb:
                        cb(ended, len(jobs), 100 * ended // len(jobs))

                _shared._each_forked(_export_bigwig_worker, jobs, n_procs, done_reported)
    finally:
        # the file of a process that was killed, or stopped by Ctrl-C
        for tmp in tmps:
            if os.path.lexists(tmp):
                os.unlink(tmp)

    for i in sorted(caught):
        for message, category in caught[i]:
            warnings.warn(f"'{tracks[i]}': {message}", category, stacklevel=user_stacklevel())

    if failed:
        lines = "\n".join(f"  '{tracks[i]}' ({files[i]}): {str(failed[i]) or type(failed[i]).__name__}"
                          for i in sorted(failed))
        raise RuntimeError(f"The bigWig export of {len(failed)} of {len(tracks)} tracks failed; "
                           f"the others were written:\n{lines}") from failed[min(failed)]


def _bigwig_batches(
    intervals: pd.DataFrame | str | None,
    iterator: Any,
    genome: pd.DataFrame,
    file_chroms: list[str],
) -> list[Callable[[], list[pd.DataFrame]]]:
    """The scope of a bigWig export, in the order of the file (by the rank of the chromosome in
    *file_chroms*, then start), as a list of functions that each return a list of batches of
    intervals: one function for an intervals set read one chromosome at a time, one in all
    otherwise. Overlapping intervals are merged. A batch holds whole chromosomes of about 1e8
    bases in all (an interval is not cut); with a numeric iterator, about 2^22 bins, the intervals
    being cut at multiples of 2^22 bins (bins do not cross them, so the values are those of the
    whole interval). R misha's .gbigwig_batches."""
    batch_bases = int(1e8)
    cut = (isinstance(iterator, (int, float, np.integer, np.floating)) and not isinstance(iterator, bool)
           and np.isfinite(iterator) and iterator >= 1 and iterator == int(iterator))
    if cut:
        batch_bases = int(iterator) * (1 << 22)
    rank = {c: i for i, c in enumerate(file_chroms)}

    def split_batches(intervs: pd.DataFrame | None) -> list[pd.DataFrame]:
        if intervs is None or not len(intervs):
            return []
        chrom = intervs["chrom"].astype(str).to_numpy()
        start = intervs["start"].to_numpy(dtype=np.int64)
        end = intervs["end"].to_numpy(dtype=np.int64)
        ids = np.array([rank.get(c, len(rank)) for c in chrom], dtype=np.int64)
        o = np.lexsort((start, ids))
        chrom, start, end = chrom[o], start[o], end[o]
        if cut:
            first = start // batch_bases
            n = (end - 1) // batch_bases - first + 1
            if (n > 1).any():
                idx = np.repeat(np.arange(len(start)), n)
                k = np.arange(len(idx)) - np.repeat(np.cumsum(n) - n, n)
                piece = first[idx] + k
                chrom = chrom[idx]
                start = np.maximum(start[idx], piece * batch_bases)
                end = np.minimum(end[idx], (piece + 1) * batch_bases)
        widths = end - start
        batch = (np.cumsum(widths) - widths) // batch_bases
        bounds = np.flatnonzero(np.diff(batch)) + 1
        parts = zip(np.split(chrom, bounds), np.split(start, bounds), np.split(end, bounds), strict=True)
        return [pd.DataFrame({"chrom": c, "start": s, "end": e}) for c, s, e in parts]

    if intervals is None:
        return [lambda: split_batches(genome)]

    if isinstance(intervals, str) and gintervals_is_bigset(intervals):
        # a big intervals set is read one chromosome at a time
        chroms = [str(c) for c in gintervals_chrom_sizes(intervals)["chrom"]]
        chroms.sort(key=lambda c: rank.get(c, len(rank)))

        def chrom_batches(chrom: str) -> Callable[[], list[pd.DataFrame]]:
            return lambda: split_batches(gintervals_canonic(gintervals_load(intervals, chrom=chrom),
                                                            unify_touching_intervals=False))

        return [chrom_batches(chrom) for chrom in chroms]

    canonic = gintervals_canonic(intervals, unify_touching_intervals=False)
    return [lambda: split_batches(canonic)]
