"""Training data for sequence models: chromosome splits, window samplers and a batch-level dataset.

Use as ``from pymisha import ml``. Nothing here needs torch or jax; :func:`torch_loader` imports
torch when it is called.
"""

from __future__ import annotations

import dataclasses
import json
import os
import warnings
from typing import Any

import numpy as _numpy
import pandas as _pandas

from . import _shared
from ._shared import CONFIG, _checkroot, gwith_config
from .windows import (
    _chrom_codes,
    _chrom_sizes,
    _load_1d,
    _minus_strand,
    _whole,
    _whole_coords,
    _windows_overlap,
    gextract_windows,
    gseq_onehot,
)

__all__ = [
    "ChromSplit",
    "WindowDataset",
    "gsample_matched",
    "gsample_random",
    "gsample_tiles",
    "gsplit_chroms",
    "torch_loader",
]


# --------------------------------------------------------------------------- chromosomes


def _is_main_chrom(name: str) -> bool:
    """False for the chromosomes left out by default: a name with an underscore (``chr1_KI270706v1_random``,
    ``chrUn_GL000195v1``, ``chr6_GL000250v2_alt``, ``chr1_KN196472v1_fix``), a name that starts with
    ``Un`` after an optional ``chr``, and the mitochondrion (``chrM``, ``M``, ``chrMT``, ``MT``)."""
    bare = name[3:] if name.lower().startswith("chr") else name
    return "_" not in name and not bare.lower().startswith("un") and bare.upper() not in ("M", "MT")


def _chroms_and_sizes(chroms: Any) -> tuple[list[str], _numpy.ndarray]:
    """The chosen chromosomes (None: the main ones) in genome order, and their sizes."""
    from .intervals import _normalize_chroms, gintervals_all

    allg = gintervals_all()
    names = [str(c) for c in allg["chrom"]]
    sizes = dict(zip(names, allg["end"].to_numpy(dtype=_numpy.int64), strict=True))
    if chroms is None:
        chosen = [c for c in names if _is_main_chrom(c)]
    else:
        wanted = {str(c) for c in _normalize_chroms([chroms] if isinstance(chroms, str) else list(chroms))}
        chosen = [c for c in names if c in wanted]
    if not chosen:
        raise ValueError("No chromosomes to use")
    return chosen, _numpy.array([sizes[c] for c in chosen], dtype=_numpy.int64)


@dataclasses.dataclass(frozen=True)
class ChromSplit:
    """A split of chromosomes into train, validation and test, as :func:`gsplit_chroms` returns it."""

    train: tuple[str, ...]
    val: tuple[str, ...] = ()
    test: tuple[str, ...] = ()
    folds: tuple[tuple[str, ...], ...] | None = None
    """The folds the split was made from, when it was made with ``folds=``."""

    @property
    def all(self) -> tuple[str, ...]:
        """Every chromosome of the split."""
        return self.train + self.val + self.test

    def to_dict(self) -> dict[str, Any]:
        """The split as plain lists, for JSON."""
        d: dict[str, Any] = {"train": list(self.train), "val": list(self.val), "test": list(self.test)}
        if self.folds is not None:
            d["folds"] = [list(f) for f in self.folds]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ChromSplit:
        """The split :meth:`to_dict` wrote."""
        folds = d.get("folds")
        return cls(
            tuple(d["train"]), tuple(d.get("val", ())), tuple(d.get("test", ())),
            None if folds is None else tuple(tuple(f) for f in folds),
        )


def _balanced_folds(names: list[str], sizes: Any, k: int, seed: int) -> list[list[str]]:
    """k groups of chromosomes with total sizes as equal as the greedy rule gets them: the
    chromosomes go, largest first, each to the group that is smallest so far. Chromosomes of equal
    size are taken in an order drawn from seed, and so is the numbering of the groups."""
    rng = _numpy.random.default_rng(seed)
    order = rng.permutation(len(names))
    order = order[_numpy.argsort(-_numpy.asarray(sizes, dtype=_numpy.int64)[order], kind="stable")]
    groups: list[list[str]] = [[] for _ in range(k)]
    totals = _numpy.zeros(k, dtype=_numpy.int64)
    for i in order:
        g = int(_numpy.argmin(totals))
        groups[g].append(names[i])
        totals[g] += sizes[i]
    return [groups[g] for g in rng.permutation(k)]


def gsplit_chroms(
    val: list[str] | str | int | None = None,
    test: list[str] | str | int | None = None,
    folds: int | None = None,
    seed: int = 60427,
    chroms: list[str] | None = None,
) -> ChromSplit:
    """Split the chromosomes into train, validation and test.

    Whole chromosomes are held out, so that no validation or test window
    shares sequence with a training window. Either name the held-out
    chromosomes, or ask for *folds* groups of chromosomes of about equal
    total length and hold two of them out.

    By default only the main chromosomes are split. Left out are the
    chromosomes whose name contains an underscore (``chr1_KI270706v1_random``,
    ``chrUn_GL000195v1``, ``chr6_GL000250v2_alt``, ``chr1_KN196472v1_fix``),
    starts with ``Un`` after an optional ``chr``, or is the mitochondrion
    (``chrM``, ``M``, ``chrMT``, ``MT``). The samplers of this module use
    the same rule when they are not given chromosomes. Pass *chroms* to
    choose the chromosomes yourself.

    Parameters
    ----------
    val, test : list of str, str or int, optional
        Without *folds*: the validation and test chromosomes (default: none).
        With *folds*: the 0-based number of the validation and of the test
        fold (default: test is fold 0, validation is fold 1).
    folds : int, optional
        Number of folds, at least 2. The chromosomes are assigned largest
        first, each to the fold with the smallest total length so far.
        *seed* orders chromosomes of equal length and numbers the folds, so
        another seed holds out other chromosomes.
    seed : int, default 60427
        Used with *folds* only.
    chroms : list of str, optional
        The chromosomes to split, instead of the main ones.

    Returns
    -------
    ChromSplit
        A frozen dataclass with the tuples ``train``, ``val`` and ``test``
        (in genome order), ``folds`` (with *folds*; otherwise None), ``all``,
        and ``to_dict()`` / ``ChromSplit.from_dict()`` to save it with a model.

    Raises
    ------
    ValueError
        If a held-out chromosome is not among the chromosomes that are split,
        is in both validation and test, or nothing is left to train on.

    See Also
    --------
    gsample_tiles, gsample_random, WindowDataset

    Examples
    --------
    >>> import pymisha as pm
    >>> from pymisha import ml
    >>> _ = pm.gdb_init_examples()
    >>> split = pm.gsplit_chroms(val=["chr2"])
    >>> split.train, split.val, split.test
    (('chr1', 'chrX'), ('chr2',), ())
    >>> pm.ChromSplit.from_dict(split.to_dict()) == split
    True
    >>> len(pm.gsplit_chroms(folds=3).folds)
    3
    """
    _checkroot()
    from .intervals import _normalize_chroms

    names, sizes = _chroms_and_sizes(chroms)
    rank = {c: i for i, c in enumerate(names)}

    def ordered(group: Any) -> tuple[str, ...]:
        return tuple(sorted(group, key=rank.__getitem__))

    if folds is not None:
        k = _whole(folds, "folds", 2)
        if k > len(names):
            raise ValueError(f"folds ({k}) is more than the number of chromosomes ({len(names)})")
        test_i = _whole(0 if test is None else test, "test (a fold number)", 0)
        val_i = _whole(1 if val is None else val, "val (a fold number)", 0)
        if max(test_i, val_i) >= k or test_i == val_i:
            raise ValueError("val and test must be two different fold numbers below folds")
        groups = [ordered(g) for g in _balanced_folds(names, sizes, k, seed)]
        train = [c for i, g in enumerate(groups) if i not in (val_i, test_i) for c in g]
        if not train:
            raise ValueError("No chromosomes are left to train on")
        return ChromSplit(ordered(train), groups[val_i], groups[test_i], tuple(groups))

    held = []
    for what, group in (("val", val), ("test", test)):
        if isinstance(group, (int, _numpy.integer)):
            raise ValueError(f"{what} is a fold number only with folds=")
        group = [] if group is None else [group] if isinstance(group, str) else list(group)
        group = [str(c) for c in _normalize_chroms(group)] if group else []
        unknown = [c for c in group if c not in rank]
        if unknown:
            raise ValueError(f"{what} chromosomes are not among the chromosomes that are split: {', '.join(unknown)}")
        held.append(set(group))
    if held[0] & held[1]:
        raise ValueError(f"Chromosomes in both val and test: {', '.join(sorted(held[0] & held[1]))}")
    train = [c for c in names if c not in held[0] and c not in held[1]]
    if not train:
        raise ValueError("No chromosomes are left to train on")
    return ChromSplit(tuple(train), ordered(held[0]), ordered(held[1]))


# --------------------------------------------------------------------------- samplers


def _base_fractions(iv: _pandas.DataFrame) -> tuple[_numpy.ndarray, _numpy.ndarray]:
    """For windows of equal width: the fraction of positions that are not A, C, G or T, and the
    G+C fraction of those that are (NaN when there are none)."""
    width = int(iv["end"].iloc[0] - iv["start"].iloc[0])
    acgt = _numpy.empty(len(iv), dtype=_numpy.int64)
    gc = _numpy.empty(len(iv), dtype=_numpy.int64)
    chunk = max(1, 2**26 // (4 * width))  # one-hot arrays of at most 64 MB
    for first in range(0, len(iv), chunk):
        x = gseq_onehot(iv.iloc[first:first + chunk])
        acgt[first:first + chunk] = x.sum(axis=(1, 2), dtype=_numpy.int64)
        gc[first:first + chunk] = x[:, 1:3].sum(axis=(1, 2), dtype=_numpy.int64)
    with _numpy.errstate(invalid="ignore", divide="ignore"):
        return 1 - acgt / width, gc / acgt


def _drop_excluded(iv: _pandas.DataFrame, exclude: Any) -> _pandas.DataFrame:
    if exclude is None or not len(iv):
        return iv
    starts, ends = _whole_coords(iv)
    names, codes = _chrom_codes(iv["chrom"])
    hit = _windows_overlap(names, codes, starts, ends, _load_1d(exclude, "exclude"))
    return iv[~hit].reset_index(drop=True)


def gsample_tiles(
    width: int,
    stride: int | None = None,
    chroms: list[str] | None = None,
    exclude: _pandas.DataFrame | str | None = None,
    max_n_frac: float | None = None,
) -> _pandas.DataFrame:
    """Tile chromosomes with windows of a fixed width.

    The windows of each chromosome start at 0, *stride* apart, and only
    whole windows are returned (the tail of a chromosome shorter than
    *width* is left out). With ``stride < width`` the windows overlap.

    Parameters
    ----------
    width : int
        Width of the windows.
    stride : int, optional
        Distance between the starts of consecutive windows; defaults to
        *width*.
    chroms : list of str, optional
        The chromosomes to tile, e.g. ``split.train``. Default: the main
        chromosomes (see :func:`gsplit_chroms`).
    exclude : DataFrame or str, optional
        Intervals (or the name of an intervals set), e.g. assembly gaps or a
        blacklist: a window that overlaps one of them by at least one base
        is dropped.
    max_n_frac : float, optional
        Drop the windows in which more than this fraction of the bases is
        not A, C, G or T. The sequence of every window is read for it
        (:func:`gseq_onehot`), which takes about a minute for 2 kb tiles of
        a human genome.

    Returns
    -------
    DataFrame
        Intervals ``chrom``, ``start``, ``end`` in genome order.

    See Also
    --------
    gsample_random, gsample_matched, gsplit_chroms, WindowDataset

    Examples
    --------
    >>> import pymisha as pm
    >>> from pymisha import ml
    >>> _ = pm.gdb_init_examples()
    >>> tiles = pm.gsample_tiles(100_000, chroms=["chr1", "chr2"])
    >>> len(tiles)
    8
    >>> len(pm.gsample_tiles(100_000, stride=50_000, chroms=["chr2"]))
    5
    """
    _checkroot()
    width = _whole(width, "width", 1)
    stride = width if stride is None else _whole(stride, "stride", 1)
    if max_n_frac is not None and not 0 <= max_n_frac <= 1:
        raise ValueError("max_n_frac must be between 0 and 1")
    names, sizes = _chroms_and_sizes(chroms)
    starts = [_numpy.arange(0, size - width + 1, stride, dtype=_numpy.int64) for size in sizes]
    start = _numpy.concatenate(starts)
    tiles = _pandas.DataFrame(
        {
            "chrom": _numpy.repeat(_numpy.array(names, dtype=object), [len(s) for s in starts]),
            "start": start,
            "end": start + width,
        }
    )
    tiles = _drop_excluded(tiles, exclude)
    if max_n_frac is not None and len(tiles):
        n_frac, _ = _base_fractions(tiles)
        tiles = tiles[n_frac <= max_n_frac].reset_index(drop=True)
    return tiles


def _random_intervals(width: int, n: int, names: list[str], mask: Any, seed: int) -> _pandas.DataFrame:
    """gintervals_random anywhere on the chromosomes, the same for the same seed on any genome."""
    from .intervals import gintervals_random

    # on a small genome gintervals_random draws from numpy's global generator and ignores seed
    state = _numpy.random.get_state()
    _numpy.random.seed(seed % 2**32)
    try:
        return gintervals_random(width, n, dist_from_edge=0, chromosomes=names, mask=mask, seed=seed)
    finally:
        _numpy.random.set_state(state)


def _mask(exclude: Any, more: _pandas.DataFrame | None = None) -> _pandas.DataFrame | None:
    parts = [] if exclude is None else [_load_1d(exclude, "exclude")[["chrom", "start", "end"]]]
    if more is not None:
        parts.append(more[["chrom", "start", "end"]])
    return _pandas.concat(parts, ignore_index=True) if parts else None


def gsample_random(
    n: int,
    width: int,
    chroms: list[str] | None = None,
    exclude: _pandas.DataFrame | str | None = None,
    seed: int = 60427,
) -> _pandas.DataFrame:
    """Draw windows of a fixed width uniformly at random.

    The windows are drawn with :func:`gintervals_random` over the chosen
    chromosomes, anywhere a whole window fits (up to the chromosome ends),
    with replacement: two windows may overlap. Pass assembly gaps as
    *exclude* to keep the windows off runs of N.

    Parameters
    ----------
    n : int
        Number of windows.
    width : int
        Width of the windows.
    chroms : list of str, optional
        The chromosomes to draw from, e.g. ``split.train``. Default: the
        main chromosomes (see :func:`gsplit_chroms`).
    exclude : DataFrame or str, optional
        Intervals (or the name of an intervals set) that no window overlaps.
    seed : int, default 60427
        The same seed gives the same windows.

    Returns
    -------
    DataFrame
        Intervals ``chrom``, ``start``, ``end``.

    See Also
    --------
    gsample_tiles, gsample_matched, gintervals_random

    Examples
    --------
    >>> import pymisha as pm
    >>> from pymisha import ml
    >>> _ = pm.gdb_init_examples()
    >>> w = pm.gsample_random(100, 2048, chroms=["chr1"])
    >>> len(w), set(w["chrom"]), int((w["end"] - w["start"]).max())
    (100, {'chr1'}, 2048)
    >>> w.equals(pm.gsample_random(100, 2048, chroms=["chr1"]))
    True
    """
    _checkroot()
    n = _whole(n, "n", 1)
    width = _whole(width, "width", 1)
    names, _ = _chroms_and_sizes(chroms)
    return _random_intervals(width, n, names, _mask(exclude), seed).reset_index(drop=True)


def gsample_matched(
    intervals: _pandas.DataFrame | str,
    n_per: int = 1,
    match: str = "gc",
    bins: int = 20,
    chroms: list[str] | None = None,
    exclude: _pandas.DataFrame | str | None = None,
    seed: int = 60427,
) -> _pandas.DataFrame:
    """Draw background windows whose GC content is distributed like that of given windows.

    For negatives matched to a set of peaks: the result has *n_per* windows
    for every window of *intervals*, of the same width, that do not overlap
    *intervals* (or *exclude*), and with the same distribution of G+C
    fraction.

    The G+C fraction (G and C among the A, C, G and T bases of a window) of
    *intervals* is cut into *bins* quantile bins. Candidates are drawn
    uniformly with :func:`gintervals_random`, ten times the number still
    needed at a time (at least 1,000), and each bin takes candidates until it holds *n_per*
    times its number of input windows. So the two distributions agree bin by
    bin, and within a bin the background follows the genome. Candidates
    without any A, C, G or T base, or with a G+C fraction outside the range
    of the input, are never taken, and an input window without any A, C, G
    or T base gets no background window.

    Parameters
    ----------
    intervals : DataFrame or str
        Windows of equal width (or the name of an intervals set).
    n_per : int, default 1
        Background windows per input window.
    match : str, default "gc"
        What to match. Only ``"gc"``.
    bins : int, default 20
        Number of quantile bins (fewer are used when the input has few
        distinct values).
    chroms : list of str, optional
        The chromosomes to draw from. Default: the main chromosomes (see
        :func:`gsplit_chroms`).
    exclude : DataFrame or str, optional
        Intervals (or the name of an intervals set) that no background
        window overlaps, besides *intervals* themselves.
    seed : int, default 60427
        The same seed gives the same windows.

    Returns
    -------
    DataFrame
        Intervals ``chrom``, ``start``, ``end`` and their ``gc`` fraction,
        in random order. If the genome runs out of candidates for some bin
        after 20 rounds, a warning is given and fewer windows are returned.

    See Also
    --------
    gsample_random, gsample_tiles, WindowDataset

    Examples
    --------
    >>> import pymisha as pm
    >>> from pymisha import ml
    >>> _ = pm.gdb_init_examples()
    >>> peaks = pm.gsample_tiles(500, chroms=["chr1"], max_n_frac=0).iloc[::5]
    >>> neg = pm.gsample_matched(peaks, bins=5)
    >>> len(neg) == len(peaks), list(neg.columns)
    (True, ['chrom', 'start', 'end', 'gc'])
    """
    _checkroot()
    if match != "gc":
        raise ValueError('match must be "gc"')
    n_per = _whole(n_per, "n_per", 1)
    bins = _whole(bins, "bins", 1)
    iv = _load_1d(intervals)
    if not len(iv):
        raise ValueError("intervals is empty")
    starts, ends = _whole_coords(iv)
    width = int(ends[0] - starts[0])
    if width <= 0 or ((ends - starts) != width).any():
        raise ValueError("All intervals must have the same positive width")
    names, _ = _chroms_and_sizes(chroms)
    mask = _mask(exclude, iv)

    _, gc = _base_fractions(iv)
    gc = gc[~_numpy.isnan(gc)]
    if not len(gc):
        raise ValueError("intervals have no A, C, G or T bases")
    edges = _numpy.unique(_numpy.quantile(gc, _numpy.linspace(0, 1, bins + 1)))
    if len(edges) == 1:  # one value: a single bin holding it
        edges = _numpy.array([edges[0], edges[0]])
    last = len(edges) - 2

    def bin_of(values: _numpy.ndarray) -> _numpy.ndarray:
        """The bin of each value: [edge, next edge), the last one closed; -1 outside the range."""
        b = _numpy.searchsorted(edges, values, side="right") - 1
        b[values == edges[-1]] = last
        b[(values < edges[0]) | (values > edges[-1]) | _numpy.isnan(values)] = -1
        return b

    need = n_per * _numpy.bincount(bin_of(gc), minlength=last + 1)
    from .intervals import _NoRandomPositionsError

    rng = _numpy.random.default_rng(seed)
    taken: list[_pandas.DataFrame] = []
    for _ in range(20):
        missing = int(need.sum())
        if not missing:
            break
        try:
            cand = _random_intervals(width, max(10 * missing, 1000), names, mask, int(rng.integers(2**31)))
        except _NoRandomPositionsError:
            break
        except (RuntimeError, _shared._pymisha.error) as exc:
            if not str(exc).startswith("No valid genomic positions for intervals of size "):
                raise
            break
        cand = cand.iloc[rng.permutation(len(cand))].reset_index(drop=True)
        _, cand_gc = _base_fractions(cand)
        b = bin_of(cand_gc)
        # the first need[b] candidates of each bin
        order = _numpy.argsort(b, kind="stable")
        sorted_b = b[order]
        rank = _numpy.arange(len(b)) - _numpy.searchsorted(sorted_b, sorted_b, side="left")
        keep = _numpy.sort(order[(sorted_b >= 0) & (rank < need[_numpy.maximum(sorted_b, 0)])])
        need -= _numpy.bincount(b[keep], minlength=last + 1)
        taken.append(cand.iloc[keep].assign(gc=cand_gc[keep]))
    if need.sum():
        warnings.warn(
            f"gsample_matched: {int(need.sum())} of {n_per * len(gc)} background windows could not be found",
            stacklevel=2,
        )
    if not taken:
        return _pandas.DataFrame({"chrom": _pandas.Series(dtype=str), "start": _pandas.Series(dtype="int64"),
                                  "end": _pandas.Series(dtype="int64"), "gc": _pandas.Series(dtype=float)})
    out = _pandas.concat(taken, ignore_index=True)
    return out.iloc[rng.permutation(len(out))].reset_index(drop=True)


# --------------------------------------------------------------------------- dataset


class _Spec(dict):
    """The description of a dataset: a dict that writes itself as JSON."""

    def to_json(self, path: str | None = None) -> str:
        """The spec as JSON text; written to *path* if one is given."""
        text = json.dumps(self, indent=2)
        if path is not None:
            with open(path, "w") as f:
                f.write(text + "\n")
        return text


class WindowDataset:
    """Batches of one-hot sequence and track signals over fixed-width windows.

    One item is one batch: ``ds[i]`` returns ``(x, y, meta)`` with ``x`` the
    one-hot sequences ``(B, 4, width)`` uint8, ``y`` the signals
    ``(B, T, signal_width // binsize)`` float32 (None without *tracks*) and
    ``meta`` a DataFrame with one row per window. By default the arrays match
    :func:`gextract_windows` for the windows in ``meta``, and are
    C-contiguous, so ``torch.from_numpy`` takes them without a copy. The
    dataset is a plain Python object with ``__len__`` and ``__getitem__``:
    iterate over it directly, give it to :func:`torch_loader`, or wrap it for
    another framework.

    Why batches, and what the dataset does for speed. A call of
    :func:`gextract_windows` has a cost that does not depend on the number
    of windows (about 7 ms, plus about 0.3 ms for every track and chromosome
    the call touches), so the dataset extracts *prefetch* batches in one call
    and keeps the others for the next indexes. Within the call the windows
    are sorted by chromosome, and the rows are put back in batch order
    afterwards. The extraction runs with ``CONFIG['multitasking']`` off,
    which is faster for calls of this size and required inside worker
    processes.

    By default windows use the bin grid. A window is centred on its
    interval as in :func:`gextract_windows`
    (``mid = start + (end - start) // 2``); with *tracks*, the centre is
    then moved left by less than *binsize* so that the signal window starts
    at a multiple of *binsize*, and the sequence window moves with it. Bins
    on the grid are read several times faster than bins off it, and they are
    the bins of a track made with the same bin size. An interval that is
    already a window on the grid (as :func:`gsample_tiles` gives with a
    *width* and *stride* that are multiples of *binsize*) is not moved.
    Batch metadata describes the actual reads. The intervals attribute
    holds fixed windows before augmentation or the retained crop regions.

    Windows that run past a chromosome end are left out when the dataset is
    made unless padding is enabled. Omitted rows are listed in ``ds.dropped``.

    The shuffle depends on (seed, epoch). Crops and augmentation depend
    on (seed, epoch, sample index before shuffling). Each worker computes
    the same batch. Call set_epoch before starting workers for each epoch.
    Rows with strand -1 are reverse complemented before any random flip.
    Read batches with the same database and user root used to create the dataset.
    When reading tracks, use the original working directory too.

    Parameters
    ----------
    intervals : DataFrame, str or dict
        The loci, as for :func:`gextract_windows`: 1D intervals, or a dict
        of named intervals, e.g. ``{"peak": peaks, "neg": background}``,
        whose rows are concatenated and labelled by a ``set`` column.
    tracks : str, list of str or dict, optional
        Track expressions for ``y``; a dict maps names to expressions.
        Virtual tracks must exist when a batch is read. None for sequence
        only.
    width : int
        Width of the sequence window.
    binsize : int, default 1
        Bin size of the signals; it must divide *signal_width*.
    signal_width : int, optional
        Width of the signal window; defaults to *width*.
    batch_size : int, default 64
        Windows per batch.
    shuffle : bool, default False
        If True, the windows are shuffled, differently in every epoch (see
        :meth:`set_epoch`).
    seed : int, default 60427
        Seed of the shuffle, crops and augmentation.
    drop_last : bool, default False
        If True, a last batch with fewer than *batch_size* windows is left
        out.
    prefetch : int, optional
        Batches extracted per call. Default: as many as give about 512
        windows and at most 64 MB of one-hot sequence per call, at least 1
        (8 for batches of 64 windows of 2 kb, 1 for batches of 64 windows of
        524 kb).
    split : ChromSplit, optional
        The split the intervals come from, to be recorded in ``spec``. It
        does not filter the intervals.
    samples_per_region : int, optional
        Draw this many crops per region with replacement each epoch. The
        signal must fit inside the region on the bin grid. Without tracks
        the sequence must fit and starts can be at any base. Regions with
        no valid start are dropped. Each repeat visits regions in input
        order before shuffling. ds.intervals stores each retained region
        once and batch metadata gives the actual windows.
    pad : bool, default False
        Keep windows crossing chromosome boundaries. Bases outside the
        chromosome have all channels zero. Signal bins that are partly or
        wholly outside the chromosome are NaN.
    shift_max : int, default 0
        Shift sequence only by a uniform integer from -shift_max through
        shift_max. Clip to keep the displaced target span in its crop
        region and, without padding, the sequence on the chromosome.
        Batch start and end include the shift. Signal coordinates stay fixed.
    reverse_complement : bool, default False
        Independently flip each window with probability one half. Reverse
        and complement sequence and reverse signal bins in each track;
        paired plus and minus tracks are not swapped. When ``width -
        signal_width`` is odd the signal is one base off centre, on the
        other side after a flip. Batch strand gives the resulting
        orientation as 1 or -1.

    Attributes
    ----------
    intervals : DataFrame
        The regions in crop mode. Otherwise one row per fixed window with ``chrom``, ``start``, ``end`` of the
        sequence window, ``strand`` if given, ``signal_start`` and
        ``signal_end`` with tracks, the other columns of the input,
        ``index`` (the 0-based row of the input) and, for a dict, ``set``.
    dropped : DataFrame
        ``index`` and ``reason`` of the rows left out.
    spec : dict
        Tracks, widths, bin size, batch settings, the split and the pymisha
        version, with ``to_json(path=None)``. Save it with the model.

    See Also
    --------
    torch_loader, gextract_windows, gsample_tiles, gsample_matched, gextract_to_npy

    Examples
    --------
    >>> import pymisha as pm
    >>> from pymisha import ml
    >>> _ = pm.gdb_init_examples()
    >>> tiles = pm.gsample_tiles(2000, chroms=["chr1"])
    >>> ds = ml.WindowDataset(tiles, {"dense": "dense_track"}, width=2000, binsize=50, batch_size=32)
    >>> len(ds)
    8
    >>> x, y, meta = ds[0]
    >>> x.shape, y.shape, len(meta)
    ((32, 4, 2000), (32, 1, 40), 32)
    """

    def __init__(
        self,
        intervals: _pandas.DataFrame | str | dict,
        tracks: str | list[str] | dict[str, str] | None = None,
        width: int | None = None,
        binsize: int = 1,
        signal_width: int | None = None,
        batch_size: int = 64,
        shuffle: bool = False,
        seed: int = 60427,
        drop_last: bool = False,
        prefetch: int | None = None,
        split: ChromSplit | None = None,
        *,
        samples_per_region: int | None = None,
        pad: bool = False,
        shift_max: int = 0,
        reverse_complement: bool = False,
    ) -> None:
        if intervals is None or width is None:
            raise ValueError("Usage: WindowDataset(intervals, tracks, width=..., binsize=..., ...)")
        _checkroot()
        self._db = (_shared._GROOT, _shared._UROOT)
        self._gwd = _shared._GWD
        self.width = _whole(width, "width", 1)
        self.binsize = _whole(binsize, "binsize", 1)
        self.batch_size = _whole(batch_size, "batch_size", 1)
        self.shuffle = bool(shuffle)
        self.seed = _whole(seed, "seed", 0)
        self.drop_last = bool(drop_last)
        self.epoch = 0
        for name, value in (("pad", pad), ("reverse_complement", reverse_complement)):
            if not isinstance(value, (bool, _numpy.bool_)):
                raise ValueError(f"{name} must be True or False")
        self.pad = bool(pad)
        self.reverse_complement = bool(reverse_complement)
        self.shift_max = _whole(shift_max, "shift_max", 0)
        self.samples_per_region = None if samples_per_region is None else _whole(
            samples_per_region, "samples_per_region", 1
        )

        if isinstance(tracks, str):
            tracks = [tracks]
        if tracks is not None and not isinstance(tracks, dict):
            tracks = {str(t): str(t) for t in tracks}
        if tracks is not None and not tracks:
            raise ValueError("tracks must hold at least one track expression")
        self.tracks: dict[str, str] | None = None if tracks is None else {str(k): str(v) for k, v in tracks.items()}
        self.signal_width = 0
        if self.tracks is not None:
            self.signal_width = _whole(self.width if signal_width is None else signal_width, "signal_width", 1)
            if self.signal_width % self.binsize:
                raise ValueError(f"binsize ({self.binsize}) does not divide signal_width ({self.signal_width})")

        set_labels = None
        if isinstance(intervals, dict):
            if not intervals:
                raise ValueError("intervals is empty")
            frames = {k: _load_1d(v) for k, v in intervals.items()}
            cols = [c for c in next(iter(frames.values())).columns if all(c in f.columns for f in frames.values())]
            if "strand" not in cols and any("strand" in f.columns for f in frames.values()):
                cols.append("strand")
            set_labels = _numpy.repeat(_numpy.array(list(frames), dtype=object), [len(f) for f in frames.values()])
            iv = _pandas.concat([f.reindex(columns=cols, fill_value=0) for f in frames.values()], ignore_index=True)
        else:
            iv = _load_1d(intervals).reset_index(drop=True)
        if not len(iv):
            raise ValueError("intervals is empty")
        starts, ends = _whole_coords(iv)
        if (ends <= starts).any():
            raise ValueError("Interval start must be lesser than end")
        names, codes = _chrom_codes(iv["chrom"])
        chrom_lens = _chrom_sizes(names)[codes]
        _minus_strand(iv)  # checks the strand column

        self._grid = self.binsize if self.tracks is not None else 1
        if self.samples_per_region is not None:
            # Limit target starts so the surrounding sequence also fits.
            span = self.signal_width or self.width
            flank = self.width // 2 - span // 2
            lo, hi = starts, ends - span
            if not self.pad:
                lo = _numpy.maximum(lo, max(0, flank))
                hi = _numpy.minimum(hi, chrom_lens - max(span, self.width - flank))
            first = -(-lo // self._grid) * self._grid
            count = (hi - first) // self._grid + 1
            keep = _numpy.flatnonzero(count > 0)
            if not len(keep):
                raise ValueError("No region contains a valid crop")
            self._counts = count[keep]
            mids = first + span // 2
            seq_start, seq_end = starts, ends
        else:
            mids = starts + (ends - starts) // 2
            if self.tracks is not None:  # the signal window starts on the bin grid
                mids -= (mids - self.signal_width // 2) % self.binsize
            seq_start = mids - self.width // 2
            sig_start = mids - self.signal_width // 2
            seq_end = seq_start + self.width
            lo, hi = seq_start, seq_end
            if self.tracks is not None:
                lo, hi = _numpy.minimum(lo, sig_start), _numpy.maximum(hi, sig_start + self.signal_width)
            keep = _numpy.arange(len(iv)) if self.pad else _numpy.flatnonzero((lo >= 0) & (hi <= chrom_lens))
            if not len(keep):
                raise ValueError("No window lies within its chromosome")

        table = _pandas.DataFrame(
            {
                "chrom": _numpy.array(names, dtype=object)[codes[keep]],
                "start": seq_start[keep],
                "end": seq_end[keep],
            }
        )
        if "strand" in iv.columns:
            table["strand"] = iv["strand"].to_numpy()[keep]
        if self.tracks is not None and self.samples_per_region is None:
            table["signal_start"] = mids[keep] - self.signal_width // 2
            table["signal_end"] = table["signal_start"] + self.signal_width
        for col in iv.columns:
            if col not in ("chrom", "start", "end", "strand", "index", "set") and col not in table.columns:
                table[col] = iv[col].to_numpy()[keep]
        table["index"] = keep
        if set_labels is not None:
            table["set"] = set_labels[keep]
        self.intervals = table
        off = _numpy.setdiff1d(_numpy.arange(len(iv)), keep)
        reason = "no_crop" if self.samples_per_region is not None else "off_chrom"
        self.dropped = _pandas.DataFrame({"index": off, "reason": _numpy.full(len(off), reason, dtype=object)})
        self._n = len(keep) * (self.samples_per_region or 1)
        self._mids = mids[keep]
        self._codes = codes[keep]
        self._lengths = chrom_lens[keep]

        if prefetch is None:
            prefetch = max(1, min(512 // self.batch_size, 2**26 // (self.batch_size * 4 * self.width)))
        self.prefetch = _whole(prefetch, "prefetch", 1)
        if split is not None and not isinstance(split, ChromSplit):
            raise ValueError("split must be a ChromSplit")
        self.split = split
        self._cache: tuple[tuple[int, int, int, int, int], list] | None = None

    def _check_db(self) -> None:
        if self._db != (_shared._GROOT, _shared._UROOT):
            raise RuntimeError("WindowDataset requires the database and user root it was created with. "
                               "Restore them or create a new WindowDataset.")
        if self.tracks is not None and os.path.realpath(self._gwd or "") != os.path.realpath(_shared._GWD or ""):
            raise RuntimeError("WindowDataset requires the working directory it was created with. "
                               "Restore it or create a new WindowDataset.")

    def __len__(self) -> int:
        n = self._n
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)

    def set_epoch(self, epoch: int) -> None:
        """Choose the epoch for crops, augmentation and shuffling.

        With ``shuffle=True`` every epoch has its own order of the windows,
        a function of ``(seed, epoch)``. Call it before iterating (and before a loader starts its
        workers)."""
        self.epoch = _whole(epoch, "epoch", 0)

    @property
    def spec(self) -> _Spec:
        from . import __version__

        keys = ("samples_per_region", "pad", "shift_max", "reverse_complement")
        options = {key: getattr(self, key) for key in keys if getattr(self, key)}
        return _Spec(
            tracks=self.tracks,
            width=self.width,
            signal_width=self.signal_width if self.tracks is not None else None,
            binsize=self.binsize,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            seed=self.seed,
            drop_last=self.drop_last,
            n_windows=self._n,
            **options,
            split=None if self.split is None else self.split.to_dict(),
            pymisha_version=__version__,
        )

    def _order(self) -> _numpy.ndarray:
        n = self._n
        if not self.shuffle:
            return _numpy.arange(n)
        return _numpy.random.default_rng([self.seed, self.epoch]).permutation(n)

    def _plan(self, indices: _numpy.ndarray) -> tuple[_pandas.DataFrame, _numpy.ndarray, _numpy.ndarray]:
        rows = indices % len(self.intervals) if self.samples_per_region else indices
        meta = self.intervals.iloc[rows].reset_index(drop=True)
        mids = self._mids[rows]
        if self.samples_per_region or self.shift_max or self.reverse_complement:
            shifts = _numpy.zeros(len(rows), dtype=_numpy.int64)
            flips = _numpy.zeros(len(rows), dtype=bool)
            for i, (index, row) in enumerate(zip(indices, rows, strict=True)):
                rng = _numpy.random.default_rng([self.seed, self.epoch, int(index), 1])
                if self.samples_per_region:
                    mids[i] += self._grid * rng.integers(self._counts[row])
                if self.shift_max:
                    shifts[i] = rng.integers(-self.shift_max, self.shift_max + 1)
                if self.reverse_complement:
                    flips[i] = rng.random() > 0.5

            starts = mids - self.width // 2
            if self.shift_max:
                if self.samples_per_region:
                    span = self.signal_width or self.width
                    target = mids - span // 2
                    _numpy.clip(shifts, meta["start"].to_numpy() - target,
                                meta["end"].to_numpy() - target - span, out=shifts)
                if not self.pad:
                    _numpy.clip(shifts, -starts, self._lengths[rows] - starts - self.width, out=shifts)
            meta["start"] = starts + shifts
            meta["end"] = meta["start"] + self.width
            if self.tracks is not None:
                meta["signal_start"] = mids - self.signal_width // 2
                meta["signal_end"] = meta["signal_start"] + self.signal_width
            if self.reverse_complement:
                meta["strand"] = _numpy.where(_minus_strand(meta) ^ flips, -1, 1)
        order = _numpy.lexsort((mids, self._codes[rows]))
        return meta, order, self._lengths[rows[order]]

    def _signals(self, loci: _pandas.DataFrame, lengths: _numpy.ndarray) -> _numpy.ndarray | None:
        """Read equal stretches of complete bins together and preserve their offsets."""
        if self.tracks is None:
            return None
        size = self.binsize
        n = self.signal_width // size
        start = loci["signal_start"].to_numpy() // size
        left = _numpy.maximum(0, -start)
        right = _numpy.minimum(n, lengths // size - start)
        if (left == 0).all() and (right == n).all():
            iv = loci.assign(start=loci["signal_start"], end=loci["signal_end"])
            return gextract_windows(iv, self.tracks, width=self.signal_width, binsize=size,
                                    sequence=False, vars={}).y

        y = _numpy.full((len(loci), len(self.tracks), n), _numpy.nan, dtype=_numpy.float32)
        for lo, hi in _numpy.unique(_numpy.column_stack((left, right)), axis=0):
            if hi <= lo:
                continue
            rows = _numpy.flatnonzero((left == lo) & (right == hi))
            iv = loci.iloc[rows][["chrom"]].copy()
            iv["start"] = (start[rows] + lo) * size
            iv["end"] = (start[rows] + hi) * size
            w = gextract_windows(iv, self.tracks, width=int(hi - lo) * size, binsize=size,
                                 sequence=False, vars={})
            assert w.y is not None
            y[rows, :, lo:hi] = w.y
        minus = _minus_strand(loci)
        y[minus] = y[minus, :, ::-1]
        return y

    def _extract(self, loci: _pandas.DataFrame,
                 lengths: _numpy.ndarray) -> tuple[_numpy.ndarray, _numpy.ndarray | None]:
        with gwith_config(multitasking=False, progress=False):
            if self.pad or self.shift_max:
                return gseq_onehot(loci, pad=self.pad), self._signals(loci, lengths)
            w = gextract_windows(
                loci, self.tracks, width=self.width, binsize=self.binsize,
                signal_width=self.signal_width if self.tracks is not None else None, vars={},
            )
        if len(w.intervals) != len(loci):
            raise RuntimeError("gextract_windows dropped windows of the dataset")
        assert w.x is not None
        return w.x, w.y

    def __getitem__(self, i: int) -> tuple[_numpy.ndarray, _numpy.ndarray | None, _pandas.DataFrame]:
        db_generation = _shared._DB_GEN
        track_generations = (_shared._VTRACK_GEN, _shared._TRACK_GEN) if self.tracks is not None else (0, 0)
        self._check_db()
        n_batches = len(self)
        i = int(i)
        if i < 0:
            i += n_batches
        if not 0 <= i < n_batches:
            raise IndexError("batch index out of range")
        key = (self.epoch, i // self.prefetch, db_generation, *track_generations)
        if self._cache is None or self._cache[0] != key:
            first = key[1] * self.prefetch
            last = min(first + self.prefetch, n_batches)
            b = self.batch_size
            rows = self._order()[first * b:last * b]
            windows, order, lengths = self._plan(rows)
            x, y = self._extract(windows.iloc[order], lengths)
            back = _numpy.empty(len(rows), dtype=_numpy.int64)
            back[order] = _numpy.arange(len(rows))
            self._check_db()
            if db_generation != _shared._DB_GEN:
                raise RuntimeError("The database changed while reading a WindowDataset batch. Retry the read.")
            if self.tracks is not None and track_generations != (_shared._VTRACK_GEN, _shared._TRACK_GEN):
                raise RuntimeError("Tracks changed while reading a WindowDataset batch. Retry the read.")
            batches = []
            for k in range(last - first):
                sel = back[k * b:(k + 1) * b]
                meta = windows.iloc[k * b:(k + 1) * b].reset_index(drop=True)
                batches.append((x[sel], None if y is None else y[sel], meta))
            self._cache = (key, batches)
        # In-place augmentation must not mutate a prefetched batch.
        bx, by, metadata = self._cache[1][i - key[1] * self.prefetch]
        return bx.copy(), None if by is None else by.copy(), metadata.copy()

    def __iter__(self):
        return (self[i] for i in range(len(self)))


# --------------------------------------------------------------------------- torch


def _worker_init(worker_id: int = 0) -> None:
    """Set up a worker process: pymisha's own processes and its progress bar are turned off."""
    CONFIG["multitasking"] = False
    CONFIG["progress"] = False


def _touch_tracks(ds: WindowDataset) -> None:
    """Read one window of every track, so that the database is open and the track directories
    are known before worker processes are forked."""
    ds._check_db()
    if ds.tracks is None:
        return
    loc = _pandas.DataFrame({"chrom": [ds.intervals["chrom"].iloc[0]], "start": ds._mids[:1], "end": ds._mids[:1] + 1})
    with gwith_config(multitasking=False, progress=False):
        for expr in ds.tracks.values():
            gextract_windows(loc, [expr], width=ds.signal_width, binsize=ds.binsize, sequence=False, vars={})


def _worker_order(n_batches: int, prefetch: int, num_workers: int) -> list[int]:
    """The batch indexes in an order that keeps the batches of one prefetch group in one worker.

    A DataLoader deals indexes to its workers in turn. In plain order the *prefetch* batches one
    call extracts would go to *prefetch* different workers, each of which would extract them all.
    Here the groups are dealt num_workers at a time, one batch of each in turn."""
    if num_workers <= 1 or prefetch <= 1:
        return list(range(n_batches))
    order = []
    n_groups = -(-n_batches // prefetch)
    for g0 in range(0, n_groups, num_workers):
        for r in range(prefetch):
            order += [g * prefetch + r for g in range(g0, min(g0 + num_workers, n_groups))]
    return [i for i in order if i < n_batches]


class _BatchOrder:
    """A sampler over the batches of a dataset in the order of _worker_order."""

    def __init__(self, ds: WindowDataset, num_workers: int) -> None:
        self.ds, self.num_workers = ds, num_workers

    def __len__(self) -> int:
        return len(self.ds)

    def __iter__(self):
        return iter(_worker_order(len(self.ds), self.ds.prefetch, self.num_workers))


def torch_loader(ds: WindowDataset, num_workers: int = 0, **kwargs: Any) -> Any:
    """A ``torch.utils.data.DataLoader`` over the batches of a :class:`WindowDataset`.

    The loader is made with ``batch_size=None`` (the dataset already returns
    batches), so one item of the loader is ``(x, y, meta)`` with ``x`` and
    ``y`` as tensors and ``meta`` the DataFrame of the batch. Worker
    processes are forked: they inherit the open database and the virtual
    tracks, and each sets ``CONFIG['multitasking']`` and
    ``CONFIG['progress']`` off. Before the loader is made, one window of
    every track is read in this process, so that the workers start with the
    track directories known to the file system cache.

    The batches are the same for any *num_workers*; their order is not.
    With workers, the loader yields the batches in an order that keeps the
    batches extracted by one call in one worker, e.g. 0, 8, 16, 24, 1, 9, ...
    for 4 workers and ``prefetch=8``; ``meta`` says which windows a batch
    holds. Use ``num_workers=0`` where the plain order matters.

    Call ``ds.set_epoch(e)`` before each pass over the loader. Do not use
    ``persistent_workers=True``: the workers of a pass are forked when the
    pass starts, and persistent ones would keep the epoch they started
    with.

    Parameters
    ----------
    ds : WindowDataset
        The dataset.
    num_workers : int, default 0
        Worker processes; 0 reads in this process.
    **kwargs
        Passed to ``DataLoader`` (e.g. ``pin_memory``, ``prefetch_factor``).
        ``batch_size``, ``sampler`` and ``shuffle`` are not accepted: batch
        and order belong to the dataset.

    Returns
    -------
    torch.utils.data.DataLoader

    Raises
    ------
    ImportError
        If torch is not installed.

    See Also
    --------
    WindowDataset

    Examples
    --------
    >>> import pymisha as pm
    >>> from pymisha import ml
    >>> _ = pm.gdb_init_examples()
    >>> ds = ml.WindowDataset(pm.gsample_tiles(2000, chroms=["chr1"]), "dense_track", width=2000, binsize=50)
    >>> loader = ml.torch_loader(ds, num_workers=2)  # doctest: +SKIP
    >>> for epoch in range(2):  # doctest: +SKIP
    ...     ds.set_epoch(epoch)
    ...     for x, y, meta in loader:
    ...         pass
    """
    from torch.utils.data import DataLoader

    for name in ("batch_size", "sampler", "shuffle", "batch_sampler"):
        if name in kwargs:
            raise ValueError(f"{name} is not accepted: the batches and their order belong to the dataset")
    num_workers = _whole(num_workers, "num_workers", 0)
    _touch_tracks(ds)
    if num_workers:
        kwargs.setdefault("multiprocessing_context", "fork")
        kwargs.setdefault("worker_init_fn", _worker_init)
    return DataLoader(
        ds,  # type: ignore[arg-type]  # any object with __len__ and __getitem__ is a map-style dataset
        batch_size=None, sampler=_BatchOrder(ds, num_workers), num_workers=num_workers, **kwargs,
    )
