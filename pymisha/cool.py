"""Export of 2D points tracks (contacts) to cooler files (``.cool``, ``.mcool``), the format of the
cooler package (https://github.com/open2c/cooler), and import of cooler files to 2D rectangles tracks.
The files are written and read with h5py, an optional dependency: ``pip install "pymisha[cool]"``."""

from __future__ import annotations

import contextlib
import json
import numbers
import os
import shutil
import tempfile
import uuid
import warnings
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import numpy as np

from ._log import user_stacklevel
from ._shared import _checkroot, _pymisha, _with_umask
from .intervals import gintervals_2d, gintervals_all

_COOL_HINT = 'Cooler files need the h5py package: pip install "pymisha[cool]" (or pip install h5py)'

# A strip of rows read at a time holds about this many points (each takes some 80 bytes while it is
# summed into pixels)
_STRIP_POINTS = 1 << 20
# Threads reading a chromosome's pair files ahead (gtrack_prefetch): on an NFS server, 8 read about
# twice as fast as one stream, and faster than 32
_PREFETCH_THREADS = 8
# Counts copied from the temporary file into the count column at a time
_COPY_CHUNK = 1 << 22

# func= of gtrack_2d_export_cool: how the values of a pixel are combined, whether every point (NaN ones
# included) has the value 1, and whether the combined value is divided by the number of points
_FUNCS = {
    "weighted.sum": ("sum", False, False),
    "area": ("sum", True, False),
    "size": ("sum", True, False),
    "exists": ("max", True, False),
    "avg": ("sum", False, True),
    "min": ("min", False, False),
    "max": ("max", False, False),
}

# Pixels read from a cooler file at a time by the import (some 100 bytes each while they are split by
# chromosome pair)
_READ_PIXELS = 1 << 22
# The weights that divide the counts rather than multiply them, by name, as the cooler package takes them;
# hictk states it in the divisive_weights attribute of the column
_DIVISIVE_WEIGHTS = ("KR", "VC", "VC_SQRT")
# PixelRecord of PMTrack2DImport.cpp
_PIXEL_RECORD = np.dtype([("bin1", np.uint32), ("bin2", np.uint32), ("val", np.float32)])
# How many names the refusal of a file with unknown chromosomes lists
_MAX_LISTED_CHROMS = 50

# The constants of the cooler format, as the cooler package writes them (cooler/create/_constants.py)
_MAGIC = "HDF5::Cooler"
_MAGIC_MCOOL = "HDF5::MCOOL"
_FORMAT_VERSION = 3
_FORMAT_VERSION_MCOOL = 2
_FORMAT_URL = "https://github.com/open2c/cooler"
# Storage options of every dataset, cooler's defaults
_H5OPTS = {"compression": "gzip", "compression_opts": 6, "shuffle": True}
_INT32 = np.iinfo(np.int32)


def _h5py() -> Any:
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(_COOL_HINT) from exc
    return h5py


def _track_names(tracks: str | Sequence[str]) -> list[str]:
    from .tracks import _track_core_info, _track_exists

    if isinstance(tracks, str):
        tracks = [tracks]
    if (not isinstance(tracks, Sequence) or not tracks
            or any(not isinstance(t, str) or not t for t in tracks)):
        raise ValueError("tracks must be a track name or a nonempty sequence of track names")
    for track in tracks:
        if not _track_exists(track):
            raise ValueError(f"Track {track} does not exist")
        info = _track_core_info(track)
        if int(info.get("dimensions") or 1) != 2 or info.get("type") != "points":
            raise ValueError(f"gtrack_2d_export_cool exports 2D points tracks (contacts); {track} is a "
                             f"{info.get('type')} track")
    return list(tracks)


def _binsizes(binsize: Any, mcool: bool) -> list[int]:
    values = [binsize] if isinstance(binsize, (numbers.Integral, str)) else binsize
    try:
        values = list(values)
    except TypeError:
        values = [binsize]
    if not values or any(isinstance(v, bool) or not isinstance(v, numbers.Integral) or v < 1 for v in values):
        raise ValueError("binsize must be a positive integer or a nonempty list of them")
    sizes = sorted({int(v) for v in values})
    if len(sizes) > 1 and not mcool:
        raise ValueError("Several bin sizes are written to a multi-resolution file, whose name ends with .mcool")
    if any(s % sizes[0] for s in sizes):
        raise ValueError(f"Every bin size must be a multiple of the smallest, {sizes[0]}")
    return sizes


def _check_func(func: Any) -> str:
    """*func* in lower case, as gvtrack_create takes it."""
    name = func.lower() if isinstance(func, str) else func
    if not isinstance(name, str) or name not in _FUNCS:
        raise ValueError(f"func must be one of {', '.join(_FUNCS)}, got {func!r}")
    return name


def _track_pairs(track: str, chrom_ids: dict[str, int]) -> set[tuple[int, int]]:
    """The chromosome pairs (by chrom id) of a 2D track that have a file or an index entry."""
    track_dir = _pymisha.pm_track_path(track)
    if os.path.exists(os.path.join(track_dir, "track.idx")):
        return {(int(p["chrom1_id"]), int(p["chrom2_id"]))
                for p in _pymisha.pm_track2d_index_info(track_dir)["pairs"] if int(p["length"]) > 0}
    files = _pymisha.pm_chrom_files(track_dir, True)
    return {(chrom_ids[c1], chrom_ids[c2])
            for c1, c2, used in zip(files["chrom1"], files["chrom2"], files["used"], strict=True)
            if used and c1 in chrom_ids and c2 in chrom_ids}


class _Level:
    """One resolution of the file: its bins, its pixel table being written, and the pixels of the
    finer resolution it is made from (its parent) whose row of this resolution is not complete yet.

    Pixels are (bin1, bin2, values), or for a mean (bin1, bin2, sums, numbers of points): the columns
    after the bins are combined by *op* into the pixels of a coarser resolution."""

    def __init__(self, binsize: int, lengths: np.ndarray, parent: _Level | None, op: str) -> None:
        self.op = op
        self.binsize = binsize
        self.parent = parent
        self.mult = binsize // parent.binsize if parent is not None else 1
        self.children: list[_Level] = []
        nbins = -(-lengths // binsize)
        self.offsets = np.concatenate([[0], np.cumsum(nbins)]).astype(np.int64)
        self.nbins = int(self.offsets[-1])
        self.row_counts = np.zeros(self.nbins, dtype=np.int64)
        self.nnz = 0
        self.min = np.inf
        self.max = -np.inf
        self.pending: tuple[np.ndarray, ...] | None = None
        self.group: Any = None
        self.counts: Any = None     # the temporary file of the counts, as float64

    def write(self, table: tuple[np.ndarray, ...]) -> None:
        bin1, bin2, count, *sizes = table
        n = len(bin1)
        if not n:
            return
        if sizes:
            count = count / sizes[0]
        pixels = self.group["pixels"]
        for name, values in (("bin1_id", bin1), ("bin2_id", bin2)):
            dset = pixels[name]
            if dset.shape[0] < self.nnz + n:
                dset.resize((self.nnz + n,))
            dset[self.nnz:self.nnz + n] = values
        self.counts.write(np.ascontiguousarray(count, dtype=np.float64))   # (tofile loses the errors of its last flush)
        self.nnz += n
        runs = np.flatnonzero(np.diff(bin1)) + 1
        first = np.concatenate([[0], runs])
        self.row_counts[bin1[first]] += np.diff(np.concatenate([first, [n]]))
        self.min = min(self.min, float(count.min()))
        self.max = max(self.max, float(count.max()))

    def emit(self, chrom: int, table: tuple[np.ndarray, ...], done: int, final: bool) -> None:
        """Writes the pixels of rows of *chrom*, and passes them on to the coarser resolutions.
        *done* rows of the chromosome are complete; *final*: all of them."""
        self.write(table)
        for child in self.children:
            child.take(chrom, table, done, final)

    def take(self, chrom: int, table: tuple[np.ndarray, ...], done: int, final: bool) -> None:
        """Pixels of the parent resolution, *done* of whose rows of *chrom* are complete: the rows of
        this resolution they complete are combined and emitted, the others wait for the next pixels."""
        parent = self.parent
        assert parent is not None
        if self.pending is not None:
            table = tuple(np.concatenate([p, x]) for p, x in zip(self.pending, table, strict=True))
        mine_done = done // self.mult
        n = len(table[0])
        cut = n if final else int(np.searchsorted(table[0], parent.offsets[chrom] + mine_done * self.mult))
        # copies, so that the arrays they are cut from are freed
        self.pending = tuple(x[cut:].copy() for x in table) if cut < n else None
        bin1, bin2, *columns = (x[:cut] for x in table)
        coarse = [_pymisha.pm_track_2d_cool_coarsen(bin1, bin2, x, parent.offsets, self.offsets, chrom, self.mult,
                                                    self.op) for x in columns]
        self.emit(chrom, (*coarse[0], *(c[2] for c in coarse[1:])), mine_done, final)


def _write_tables(h5py: Any, group: Any, level: _Level, names: list[str], lengths: np.ndarray) -> None:
    """The chroms and bins tables of a resolution, and its pixel columns, empty, as cooler creates
    them."""
    nchroms = len(names)
    chroms = group.create_group("chroms")
    name_values = np.array(names, dtype="S")
    chroms.create_dataset("name", shape=(nchroms,), dtype=name_values.dtype, data=name_values, **_H5OPTS)
    length_dtype = np.int64 if lengths.max() > _INT32.max else np.int32
    chroms.create_dataset("length", shape=(nchroms,), dtype=length_dtype, data=lengths, **_H5OPTS)

    nbins = np.diff(level.offsets)
    chrom_ids = np.repeat(np.arange(nchroms, dtype=np.int32), nbins)
    starts = np.arange(level.nbins, dtype=np.int64) - np.repeat(level.offsets[:-1], nbins)
    starts *= level.binsize
    ends = np.minimum(starts + level.binsize, np.repeat(lengths, nbins))
    bins = group.create_group("bins")
    try:
        enum = h5py.enum_dtype(dict(zip(names, range(nchroms), strict=True)), basetype=np.int32)
        bins.create_dataset("chrom", shape=(level.nbins,), dtype=enum, data=chrom_ids, **_H5OPTS)
    except ValueError:
        # too many chromosomes for the enum's header: their ids, named by the chroms table
        if "chrom" in bins:
            del bins["chrom"]
        dset = bins.create_dataset("chrom", shape=(level.nbins,), dtype=np.int32, data=chrom_ids, **_H5OPTS)
        dset.attrs["enum_path"] = "/chroms/name"
    coord_dtype = np.int64 if lengths.max() > _INT32.max else np.int32
    bins.create_dataset("start", shape=(level.nbins,), dtype=coord_dtype, data=starts, **_H5OPTS)
    bins.create_dataset("end", shape=(level.nbins,), dtype=coord_dtype, data=ends, **_H5OPTS)

    pixels = group.create_group("pixels")
    max_size = level.nbins * (level.nbins + 1) // 2
    init_size = min(5 * level.nbins, max_size)
    for col in ("bin1_id", "bin2_id"):
        pixels.create_dataset(col, shape=(init_size,), maxshape=(max_size,), dtype=np.int64, **_H5OPTS)


def _finish_level(group: Any, level: _Level, count_dtype: Any, info: dict[str, Any]) -> None:
    """The count column (from the temporary file), the indexes and the attributes of a resolution."""
    nnz = level.nnz
    pixels = group["pixels"]
    for col in ("bin1_id", "bin2_id"):
        pixels[col].resize((nnz,))
    max_size = max(level.nbins * (level.nbins + 1) // 2, 1)
    dset = pixels.create_dataset("count", shape=(nnz,), maxshape=(max_size,), dtype=count_dtype, **_H5OPTS)
    integral = np.dtype(count_dtype).kind == "i"
    total: int | float = 0
    level.counts.seek(0)
    for start in range(0, nnz, _COPY_CHUNK):
        values = np.fromfile(level.counts, dtype=np.float64, count=min(_COPY_CHUNK, nnz - start))
        values = values.astype(count_dtype)
        dset[start:start + len(values)] = values
        total += int(values.sum(dtype=np.int64)) if integral else float(values.sum())

    indexes = group.create_group("indexes")
    indexes.create_dataset("chrom_offset", shape=(len(level.offsets),), dtype=np.int64, data=level.offsets,
                           **_H5OPTS)
    bin1_offset = np.concatenate([[0], np.cumsum(level.row_counts)]).astype(np.int64)
    indexes.create_dataset("bin1_offset", shape=(len(bin1_offset),), dtype=np.int64, data=bin1_offset, **_H5OPTS)

    group.attrs.update({
        **info,
        "bin-type": "fixed",
        "bin-size": level.binsize,
        "storage-mode": "symmetric-upper",
        "nchroms": len(level.offsets) - 1,
        "nbins": level.nbins,
        "sum": total,
        "nnz": nnz,
    })


def gtrack_2d_export_cool(tracks: str | Sequence[str], file: str, binsize: int | Sequence[int],
                          func: str = "weighted.sum") -> None:
    """
    Export 2D points tracks (contacts) to a cooler file, or to a multi-resolution cooler file.

    The points are binned at *binsize* into a contact matrix of the whole genome, of every
    chromosome with itself and with every other, and written as a cooler file (format version 3,
    as the cooler package writes it), which cooler, cooltools, HiGlass and other tools read. A file
    whose name ends with ``.mcool`` holds one such matrix for each bin size in *binsize*, under
    ``resolutions/<binsize>``, the layout HiGlass reads; a file of any other name holds one bin size.

    The count of a pixel is the sum of the values of the points in it, as a ``weighted.sum``
    virtual track gives over the pixel's rectangle; points whose value is NaN are skipped. *func*
    gives the pixels what a virtual track of another function gives. The points of several tracks
    go into the same pixels, as if they were one track's. A pixel is written when at least one point
    lies in it (one that is not NaN, unless *func* counts them). The counts are stored as 32-bit
    integers when every value combined is a whole number (as 64-bit integers if a count does not fit
    in 32 bits), and as 64-bit floats otherwise and for ``func="avg"``.

    Only the upper triangle of the matrix is stored, as cooler stores a symmetric matrix
    (``storage-mode`` "symmetric-upper"), and only the points of the upper triangle are read: a
    point (x, y) of a chromosome with itself when x <= y, and the points of two chromosomes from
    their pair in the database's order (chr1 with chr2, not chr2 with chr1). A track of
    :func:`gtrack_2d_import_contacts` holds each contact twice, at (x, y) and at (y, x), so each
    contact is counted once, as cooler counts a read pair.

    The chromosomes are those of the database, in its order and with its names (as
    :func:`gintervals_all` gives them). Each chromosome is cut into bins of *binsize* from its start,
    the last one shorter.

    Balancing weights (the ``weight`` column of the bins, used by ``cooler balance`` and HiGlass) are
    not computed. Run ``cooler balance`` on the file, or on each ``resolutions/<binsize>`` of an
    ``.mcool`` file.

    The tracks are read one strip of rows of a chromosome at a time, of about a million points, so
    the memory used does not grow with the number of contacts. The files of each chromosome are
    first read into the page cache, as :func:`gtrack_prefetch` reads them. The coarser bin sizes of
    an ``.mcool`` file are made from the finest. The file is written under a temporary name in the
    same directory and renamed to *file* once it is complete, so an export that fails or is
    interrupted leaves a file already at *file* unchanged. Until then the counts are kept in a
    temporary file of 8 bytes per pixel in that directory.

    Writing the file needs the h5py package (``pip install "pymisha[cool]"``).

    Parameters
    ----------
    tracks : str or sequence of str
        Names of 2D points tracks, such as those of :func:`gtrack_2d_import_contacts`.
    file : str
        Output file path: ``*.mcool`` for a multi-resolution file, typically ``*.cool`` otherwise.
    binsize : int or sequence of int
        Bin size in bp; for an ``.mcool`` file, one or several, each a multiple of the smallest
        (as ``cooler zoomify`` and HiGlass require).
    func : str, default "weighted.sum"
        How the points of a pixel are combined, one of the functions of a 2D virtual track
        (:func:`gvtrack_create`), with the values it gives over the pixel's rectangle:

        - ``"weighted.sum"``: the sum of their values.
        - ``"area"``, ``"size"``: the number of points, NaN ones included, whatever their values
          (a point has an area of 1).
        - ``"exists"``: 1 in every pixel that holds a point, a NaN one included.
        - ``"avg"``, ``"min"``, ``"max"``: the mean, smallest and largest of their values.

        Every bin size of an ``.mcool`` file has the values of its own pixels: with ``"avg"`` the
        mean of the points, not of the finer pixels. ``cooler zoomify`` and ``cooler coarsen`` sum
        the counts, so make coarser matrices of the other functions here. The file's ``metadata``
        attribute holds a *func* that is not the default.

    Returns
    -------
    None
        Called for its side effect of writing a file.

    Raises
    ------
    ValueError
        If a track does not exist or is not a 2D points track, *func* is not one of the
        functions above, a bin size is not a positive
        integer, several bin sizes are given for a file whose name does not end with ``.mcool``,
        or a bin size is not a multiple of the smallest.
    FileNotFoundError
        If the output directory does not exist.
    PermissionError
        If the output directory, or a file already at *file*, is not writable.
    ImportError
        If h5py is not installed.

    See Also
    --------
    gtrack_2d_import_contacts : Create a 2D points track from contacts.
    gpileup : Sum contacts on a grid around anchors.

    Examples
    --------
    >>> import os, tempfile
    >>> import h5py
    >>> import pandas as pd
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> d = tempfile.mkdtemp()
    >>> contacts = pd.DataFrame({"chrom1": "1", "start1": [100, 2500, 2600], "end1": [101, 2501, 2601],
    ...                          "chrom2": "1", "start2": [5000, 400, 2700], "end2": [5001, 401, 2701],
    ...                          "value": 1})
    >>> contacts.to_csv(os.path.join(d, "contacts.tsv"), sep="\\t", index=False)
    >>> pm.gtrack_2d_import_contacts("contacts", "Three contacts", os.path.join(d, "contacts.tsv"))
    >>> pm.gtrack_2d_export_cool("contacts", os.path.join(d, "contacts.cool"), 1000)
    >>> with h5py.File(os.path.join(d, "contacts.cool")) as f:
    ...     print(f["pixels/bin1_id"][:], f["pixels/bin2_id"][:], f["pixels/count"][:])
    [0 0 2] [2 5 2] [1 1 1]
    >>> pm.gtrack_2d_export_cool("contacts", os.path.join(d, "contacts.mcool"), [1000, 5000])
    >>> with h5py.File(os.path.join(d, "contacts.mcool")) as f:
    ...     print(sorted(f["resolutions"]), f["resolutions/5000/pixels/count"][:])
    ['1000', '5000'] [2 1]
    """
    _checkroot()
    names = _track_names(tracks)
    if not isinstance(file, (str, os.PathLike)):
        raise TypeError("'file' must be a string (output file path)")
    file = os.fspath(file)
    mcool = file.lower().endswith(".mcool")
    sizes = _binsizes(binsize, mcool)
    func = _check_func(func)
    h5py = _h5py()

    output_dir = os.path.dirname(file) or "."
    if not os.path.isdir(output_dir):
        raise FileNotFoundError(f"Cannot write to '{file}': directory does not exist")
    dest = os.path.realpath(file) if os.path.islink(file) else file
    if os.path.isdir(dest):
        raise IsADirectoryError(f"Cannot write to '{file}': it is a directory")
    dest_dir, dest_name = os.path.split(dest)
    dest_dir = dest_dir or "."
    if not os.access(dest_dir, os.W_OK) or (os.path.exists(dest) and not os.access(dest, os.W_OK)):
        raise PermissionError(f"Cannot write to '{file}': permission denied")

    genome = gintervals_all()
    chroms = [str(c) for c in genome["chrom"]]
    lengths = genome["end"].to_numpy(dtype=np.int64)

    levels: list[_Level] = []
    for size in sizes:
        # made from the coarsest finer resolution it is a multiple of, as cooler zoomify makes it
        parent = next((lv for lv in reversed(levels) if size % lv.binsize == 0), None)
        level = _Level(size, lengths, parent, _FUNCS[func][0])
        if parent is not None:
            parent.children.append(level)
        levels.append(level)

    tmp = os.path.join(dest_dir, f".{dest_name}.{uuid.uuid4().hex[:12]}.tmp")
    success = False
    try:
        with h5py.File(tmp, "w") as f, contextlib.ExitStack() as stack:
            for level in levels:
                level.group = f.require_group(f"resolutions/{level.binsize}") if mcool else f
                _write_tables(h5py, level.group, level, chroms, lengths)
                level.counts = stack.enter_context(tempfile.TemporaryFile(dir=dest_dir))
            integral = _read_pixels(levels[0], names, chroms, lengths, func)
            fits32 = all(level.nnz == 0 or (_INT32.min <= level.min and level.max <= _INT32.max)
                         for level in levels)
            count_dtype = (np.int32 if fits32 else np.int64) if integral else np.float64
            info = {
                "format": _MAGIC,
                "format-version": _FORMAT_VERSION,
                "format-url": _FORMAT_URL,
                "generated-by": f"pymisha-{_version()}",
                "creation-date": datetime.now().isoformat(),
                "genome-assembly": "unknown",
                "metadata": json.dumps({"tracks": names, **({"func": func} if func != "weighted.sum" else {})}),
            }
            for level in levels:
                _finish_level(level.group, level, count_dtype, info)
            if mcool:
                f.attrs.update({"format": _MAGIC_MCOOL, "format-version": _FORMAT_VERSION_MCOOL,
                                "bin-type": "fixed"})
        if os.path.exists(dest):
            shutil.copymode(dest, tmp)
        os.replace(tmp, dest)
        success = True
    finally:
        if not success and os.path.lexists(tmp):
            os.unlink(tmp)

    if levels[0].nnz == 0:
        warnings.warn("The tracks have no points; the cooler file holds no pixels", stacklevel=user_stacklevel())


def _read_pixels(base: _Level, names: list[str], chroms: list[str], lengths: np.ndarray,
                 func: str) -> bool:
    """Reads the points of the tracks into the pixels of the finest resolution *base*, which passes
    them on to the coarser ones: chromosome by chromosome, a strip of rows at a time. True if every
    count is a whole number: the values combined are, and *func* is not the mean."""
    from .tracks import gtrack_prefetch

    chrom_ids = {c: i for i, c in enumerate(chroms)}
    pairs = {track: _track_pairs(track, chrom_ids) for track in names}
    op, ones, mean = _FUNCS[func]
    integral = not mean
    for c1, length1 in enumerate(lengths):
        entries = [(track, c2) for c2 in range(c1, len(chroms)) for track in names if (c1, c2) in pairs[track]]
        if not entries:
            continue
        # the strips read every pair of the chromosome whole: its files are read ahead at once, by
        # several threads, rather than a page at a time as the strips reach them
        c2s = sorted({c2 for _, c2 in entries})
        gtrack_prefetch(sorted({t for t, _ in entries}),
                        gintervals_2d([chroms[c1]] * len(c2s), 0, [int(lengths[c1])] * len(c2s),
                                      [chroms[c2] for c2 in c2s], 0, [int(lengths[c2]) for c2 in c2s]),
                        threads=_PREFETCH_THREADS, progress=False)
        reader, num_objs = _pymisha.pm_track_2d_cool_open(
            [t for t, _ in entries], c1, [c2 for _, c2 in entries], [int(base.offsets[c2]) for _, c2 in entries],
            base.binsize, int(base.offsets[c1]), False)
        if not num_objs:
            continue
        length1 = int(length1)
        width = base.binsize * max(1, _STRIP_POINTS * length1 // num_objs // base.binsize)
        x0 = 0
        while x0 < length1:
            # at most twice the points aimed at: the strip is narrowed where it holds more
            bin1, bin2, count, points, whole, num_points, x1 = _pymisha.pm_track_2d_cool_read(
                reader, x0, min(length1, x0 + width), op, ones, mean, 2 * _STRIP_POINTS)
            integral = integral and whole
            table = (bin1, bin2, count, points) if mean else (bin1, bin2, count)
            base.emit(c1, table, -(-x1 // base.binsize), x1 == length1)
            # the next strip, from the points of this one, growing at most 4 times
            fit = _STRIP_POINTS * (x1 - x0) // max(num_points, 1)
            width = base.binsize * max(1, min(4 * width, fit) // base.binsize)
            x0 = x1
    return integral


def _version() -> str:
    from . import __version__

    return str(__version__)


def _cool_group(f: Any, file: str, binsize: int | None) -> tuple[Any, int | None]:
    """The matrix of a cooler file to import, one of the resolutions of a multi-resolution file, and its
    bin size, None if its bins are not of one size."""
    if "pixels" in f:
        group = f
    elif "resolutions" in f:
        sizes = sorted(int(name) for name in f["resolutions"] if name.isdigit())
        listed = ", ".join(map(str, sizes))
        if binsize is None:
            if len(sizes) != 1:
                raise ValueError(f"{file} holds several resolutions: choose one of them with binsize ({listed})")
            binsize = sizes[0]
        elif binsize not in sizes:
            raise ValueError(f"{file} has no resolution of {binsize} bp; its resolutions are {listed}")
        group = f[f"resolutions/{binsize}"]
    else:
        raise ValueError(f"{file} is not a cooler file (.cool, or .mcool with its matrices under resolutions/)")
    for name in ("chroms/name", "chroms/length", "bins/chrom", "bins/start", "bins/end", "pixels/bin1_id",
                 "pixels/bin2_id", "pixels/count"):
        if name not in group:
            raise ValueError(f"{file} is not a valid cooler file: it has no {name}")
    size = group.attrs.get("bin-size")
    size = int(size) if isinstance(size, numbers.Integral) and int(size) > 0 else None
    if binsize is not None and size != binsize:
        raise ValueError(f"The bins of {file} are {f'of {size} bp' if size else 'not of one size'}, "
                         f"not of {binsize} bp")
    return group, size


def _cool_weights(group: Any, file: str, balance: bool | str) -> np.ndarray | None:
    """The factor of each bin by which its counts are multiplied; None for the counts as they are."""
    if balance is False:
        return None
    name = "weight" if balance is True else balance
    if name in ("chrom", "start", "end") or name not in group["bins"]:
        has = [c for c in group["bins"] if c not in ("chrom", "start", "end")]
        raise ValueError(f"The bins of {file} have no {name} column of balancing weights"
                         + (f"; their other columns are {', '.join(has)}" if has else
                            ": run cooler balance on the file, or import the counts (balance=False)"))
    weights: np.ndarray = group["bins"][name][:].astype(np.float64)
    if group["bins"][name].attrs.get("divisive_weights", name in _DIVISIVE_WEIGHTS):
        with np.errstate(divide="ignore"):
            weights = 1 / weights
    return weights


def _cool_chroms(group: Any, file: str, skip_unknown_chroms: bool) -> tuple[np.ndarray, dict[str, Any], int]:
    """The database's chromosome id of each chromosome of a cooler file, -1 where the database does not
    have it; the _unknown_chroms of the latter, and the number of the others."""
    from .tracks import (
        _alias_hint,
        _format_chrom_names,
        _resolve_import_chroms,
        _verify_chroms_matched,
    )

    names = [n.decode() if isinstance(n, bytes) else str(n) for n in group["chroms/name"][:]]
    canon, unknown, n_matched = _resolve_import_chroms(names)
    _verify_chroms_matched(unknown, n_matched, file)
    missing = [n for n, c in zip(names, canon, strict=True) if c is None]
    if missing and not skip_unknown_chroms:
        raise ValueError(
            f"{len(missing)} chromosome(s) of {file} do not exist in the genome database: "
            f"{_format_chrom_names(missing[:_MAX_LISTED_CHROMS], len(missing), False)}. To import the others, "
            f"pass skip_unknown_chroms=True. {_alias_hint()}")

    genome = gintervals_all()
    ids = {str(c): i for i, c in enumerate(genome["chrom"])}
    seen: dict[str, str] = {}
    sizes = genome["end"].to_numpy(dtype=np.int64)
    mismatches = []
    for name, c, length in zip(names, canon, group["chroms/length"][:], strict=True):
        if c is None:
            continue
        if c in seen:
            raise ValueError(f"Chromosomes {seen[c]} and {name} of {file} are both chromosome {c} of the database")
        seen[c] = name
        if int(length) != sizes[ids[c]]:
            mismatches.append(f"{name} ({int(length)} bp in the file, {sizes[ids[c]]} in the database)")
    if mismatches:
        warnings.warn(
            f"{file} gives other chromosome sizes than the genome database for "
            f"{_format_chrom_names(mismatches[:5], len(mismatches), False)}: it may have been made from another "
            "assembly", stacklevel=user_stacklevel())
    return np.array([-1 if c is None else ids[c] for c in canon], dtype=np.int64), unknown, n_matched


def _split_pixels(group: Any, track_dir: str, bin_chroms: np.ndarray, weights: np.ndarray | None,
                  symmetric: bool) -> None:
    """Writes the non-zero pixels of a cooler file into a file per chromosome pair for
    pm_track_2d_import_cool_pixels. bin_chroms: the database's chromosome id of each bin, or -1. Of a
    symmetric matrix, the smaller id is that of the first bin."""
    pixels = group["pixels"]
    nnz, nbins = pixels["bin1_id"].shape[0], len(bin_chroms)
    if pixels["bin2_id"].shape[0] != nnz or pixels["count"].shape[0] != nnz:
        raise ValueError("The columns of the pixel table differ in length")
    for start in range(0, nnz, _READ_PIXELS):
        part = slice(start, min(start + _READ_PIXELS, nnz))
        bin1, bin2 = pixels["bin1_id"][part], pixels["bin2_id"][part]
        if min(bin1.min(), bin2.min()) < 0 or max(bin1.max(), bin2.max()) >= nbins:
            raise ValueError("The pixel table names bins that the bin table does not have")
        val = pixels["count"][part].astype(np.float64)
        if weights is not None:
            val *= weights[bin1]
            val *= weights[bin2]
        chrom1, chrom2 = bin_chroms[bin1], bin_chroms[bin2]
        keep = np.isfinite(val) & (val != 0) & (chrom1 >= 0) & (chrom2 >= 0)
        if not keep.all():
            bin1, bin2, val, chrom1, chrom2 = (a[keep] for a in (bin1, bin2, val, chrom1, chrom2))
        if not len(val):
            continue
        if symmetric:
            flip = chrom1 > chrom2
            if flip.any():
                bin1, bin2 = np.where(flip, bin2, bin1), np.where(flip, bin1, bin2)
                chrom1, chrom2 = np.where(flip, chrom2, chrom1), np.where(flip, chrom1, chrom2)
        records: np.ndarray = np.empty(len(val), dtype=_PIXEL_RECORD)
        records["bin1"], records["bin2"], records["val"] = bin1, bin2, val
        # the pixels of each pair, in their order in the file
        pair = chrom1 * (bin_chroms.max() + 1) + chrom2
        if pair.min() != pair.max():
            order = np.argsort(pair, kind="stable")
            records, chrom1, chrom2, pair = records[order], chrom1[order], chrom2[order], pair[order]
        first = np.concatenate([[0], np.flatnonzero(np.diff(pair)) + 1, [len(pair)]])
        for i, j in zip(first[:-1], first[1:], strict=True):
            with open(os.path.join(track_dir, f".{chrom1[i]}-{chrom2[i]}.0"), "ab") as out:
                out.write(records[i:j])


@_with_umask()   # database writes carry misha's permissions
def gtrack_2d_import_cool(
    track: str,
    description: str,
    file: str,
    binsize: int | None = None,
    balance: bool | str = False,
    skip_unknown_chroms: bool = False,
) -> None:
    """
    Create a 2D rectangles track from a contact matrix in a cooler file (``.cool`` or ``.mcool``).

    Each non-zero pixel of the matrix (a pair of bins) becomes one rectangle, the first bin by the
    second, whose value is the pixel's count, or its balanced value with *balance*. Pixels of one
    chromosome (cis) and of two chromosomes (trans) are both imported.

    A cooler file stores one triangle of a symmetric matrix (``storage-mode`` "symmetric-upper").
    The track holds the whole matrix, as a track of :func:`gtrack_2d_import_contacts` does: a pixel
    off the diagonal is stored at (bin1, bin2) and at (bin2, bin1), and a pixel of two chromosomes in
    both orders of the pair. The pixels of a matrix that is not symmetric (``storage-mode`` "square")
    are stored where they are.

    The value of the track at any point of a pixel is the count of the pixel. An ``avg`` virtual
    track, and the track's name in an expression, therefore give the count over the area of one pixel,
    and the mean count of the non-zero pixels over a larger area. ``weighted.sum`` gives the sum of
    value x area, so the sum of the counts in an area of whole bins is ``weighted.sum`` divided by
    *binsize* squared. This holds except where the last bin of a chromosome, which is shorter, is in
    the area. :func:`gextract` of the track with no iterator returns the pixels themselves. Functions
    that sum contacts as points (:func:`gpileup`, :func:`gtrack_2d_export_cool`) read points tracks
    only.

    Balanced values are those of the cooler package: the count multiplied by the weights of its two
    bins, or divided by them where the weights are named ``KR``, ``VC`` or ``VC_SQRT`` (weights that
    hic2cool copies from a ``.hic`` file). A ``divisive_weights`` attribute of the column, which hictk
    writes, decides instead of the name. The pixels of a bin without a weight (one that ``cooler
    balance`` filtered out) have no balanced value and are not stored, as zero pixels are not.
    Values are stored as 32-bit floats, as in every track: a count above 16,777,216 is rounded.

    The pixel table is read some four million pixels at a time and split into a temporary file per
    chromosome pair in the new track's directory, 12 bytes per pixel (and 36 bytes per rectangle for a
    pair of more than 4 x ``CONFIG['max_data_size']`` rectangles). The pairs are then written as
    :func:`gtrack_2d_import` writes them: in parallel if ``CONFIG['multitasking']`` is on, one pair per
    process at a time, a pair starting only when its estimated memory fits in
    ``CONFIG['max_mem_usage']`` with those being written. A pair takes some 200 bytes of memory per
    pixel (4 GB for 20 million), or per pixel of its largest part if it is written in parts: a smaller
    ``CONFIG['max_data_size']`` makes smaller parts.

    Reading the file needs the h5py package (``pip install "pymisha[cool]"``).

    Parameters
    ----------
    track : str
        Track name (dot-separated namespace).
    description : str
        Track description.
    file : str
        Path of a ``.cool`` or ``.mcool`` file.
    binsize : int, optional
        The resolution of an ``.mcool`` file to import, in bp. Needed if the file holds several. For
        a file of one matrix it is checked against the matrix's bin size.
    balance : bool or str, default False
        False imports the counts. True imports the balanced values by the ``weight`` column of the
        bins, which ``cooler balance`` writes; a string names another column of weights.
    skip_unknown_chroms : bool, default False
        What to do with a file that has chromosomes the database does not have: by default they are
        listed in an error; if True, their pixels are skipped, and their names reported as
        :func:`gtrack_import` reports them. Names are resolved through the database's aliases (chr1
        and 1, and ``chrom_aliases.tsv``).

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the track already exists, the file does not exist or is not a cooler file, it holds several
        resolutions and *binsize* is not one of them, it has no such weights, it has chromosomes that
        the database does not have (see *skip_unknown_chroms*), a bin with a contact lies beyond the end
        of the chromosome in the database, or no pixel is left to import.
    ImportError
        If h5py is not installed.

    Warns
    -----
    UserWarning
        If a chromosome's size in the file differs from the database's.

    See Also
    --------
    gtrack_2d_export_cool : Export a 2D points track to a cooler file.
    gtrack_2d_import_contacts : Create a 2D points track from contacts, such as a ``.pairs`` file.
    gtrack_2d_import : Create a 2D track from a tab-delimited file.

    Examples
    --------
    >>> import os, tempfile
    >>> import pandas as pd
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> d = tempfile.mkdtemp()
    >>> contacts = pd.DataFrame({"chrom1": "1", "start1": [100, 2500, 2600], "end1": [101, 2501, 2601],
    ...                          "chrom2": "1", "start2": [5000, 5400, 2700], "end2": [5001, 5401, 2701],
    ...                          "value": [1, 2, 3]})
    >>> contacts.to_csv(os.path.join(d, "contacts.tsv"), sep="\\t", index=False)
    >>> pm.gtrack_2d_import_contacts("contacts", "Contacts", os.path.join(d, "contacts.tsv"))
    >>> pm.gtrack_2d_export_cool("contacts", os.path.join(d, "contacts.mcool"), [1000, 5000])
    >>> pm.gtrack_2d_import_cool("matrix", "Contacts at 1 kb", os.path.join(d, "contacts.mcool"), binsize=1000)
    >>> r = pm.gextract("matrix", intervals=pm.gintervals_2d_all(), progress=False)
    >>> r = r.sort_values(["start1", "start2"], ignore_index=True)
    >>> r[["chrom1", "start1", "end1", "start2", "end2", "matrix"]]
      chrom1  start1  end1  start2  end2  matrix
    0   chr1       0  1000    5000  6000     1.0
    1   chr1    2000  3000    2000  3000     3.0
    2   chr1    2000  3000    5000  6000     2.0
    3   chr1    5000  6000       0  1000     1.0
    4   chr1    5000  6000    2000  3000     2.0
    """
    from .tracks import (
        _atomic_track_create,
        _check_flag,
        _ensure_track_absent,
        _gtrack_create_finish,
        _import_2d_limits,
        _report_unknown_chroms,
        _validate_track_name,
    )

    _checkroot()
    _validate_track_name(track)
    _ensure_track_absent(track)
    if not isinstance(file, (str, os.PathLike)):
        raise TypeError("'file' must be a string (path of a cooler file)")
    file = os.fspath(file)
    if binsize is not None:
        binsize, = _binsizes([binsize], False)
    if not isinstance(balance, str):
        _check_flag(balance, "balance", "balance argument is not a boolean or the name of a column of weights")
        balance = bool(balance)
    _check_flag(skip_unknown_chroms, "skip_unknown_chroms", "skip_unknown_chroms argument is not a boolean")
    h5py = _h5py()
    if not os.path.isfile(file):
        raise ValueError(f"File not found: {file}")
    if not h5py.is_hdf5(file):
        raise ValueError(f"{file} is not a cooler file: it is not an HDF5 file")

    max_data_size, max_mem_usage = _import_2d_limits()
    with h5py.File(file, "r") as f:
        group, size = _cool_group(f, file, binsize)
        weights = _cool_weights(group, file, balance)
        chrom_ids, unknown, n_matched = _cool_chroms(group, file, bool(skip_unknown_chroms))
        mode = group.attrs.get("storage-mode", "symmetric-upper")
        symmetric = (mode.decode() if isinstance(mode, bytes) else mode) != "square"
        bin_ids = group["bins/chrom"][:]
        starts, ends = (group[f"bins/{c}"][:].astype(np.int64) for c in ("start", "end"))
        if (not (len(bin_ids) == len(starts) == len(ends)) or (weights is not None and len(weights) != len(bin_ids))
                or (bin_ids < 0).any() or (bin_ids >= len(chrom_ids)).any()
                or (starts < 0).any() or (starts >= ends).any()):
            raise ValueError(f"The bin table of {file} is not valid")
        bin_chroms = chrom_ids[bin_ids]
        with _atomic_track_create(track) as track_dir:
            track_dir.mkdir(parents=True, exist_ok=True)
            _split_pixels(group, str(track_dir), bin_chroms, weights, symmetric)
            try:
                num_pairs = _pymisha.pm_track_2d_import_cool_pixels(str(track_dir), starts, ends, symmetric,
                                                                    max_data_size, max_mem_usage)
            except _pymisha.error as exc:
                raise ValueError(f"{file}: {exc}") from exc
            if not num_pairs:
                raise ValueError(f"No non-zero pixel of {file} is left to import: a 2D track needs at least one")
    _report_unknown_chroms(unknown, n_matched, file)

    args = f', binsize={size}' if size else ""
    if balance:
        args += f", balance={balance!r}"
    _gtrack_create_finish(track, description, f'gtrack.2d.import_cool("{track}", description, "{file}"{args})')
