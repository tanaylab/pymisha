"""Training data for sequence models: chromosome splits, window samplers and a batch-level dataset.

Use as ``from pymisha import ml``. Nothing here needs torch or jax; :func:`torch_loader` imports
torch when it is called.
"""

from __future__ import annotations

import dataclasses
import json
import math as _math
import os
import warnings
from typing import Any

import numpy as _numpy
import pandas as _pandas

from . import _seq_source, _shared
from ._db_trash import _replaced_output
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
        Number of folds, at least 3: one is held out for validation and one
        for test, so 2 leave nothing to train on. The chromosomes are assigned
        largest first, each to the fold with the smallest total length so far.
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
        k = _whole(folds, "folds", 3)  # test, validation and at least one to train on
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
        return (width - acgt) / width, gc / acgt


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

    return gintervals_random(width, n, dist_from_edge=0, chromosomes=names, mask=mask, seed=seed)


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
    max_n_frac: float | None = 0.1,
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
    times its number of input windows. The draws are with replacement, as in
    :func:`gsample_random`: two background windows may overlap or, rarely, be
    the same window. The two distributions agree bin by
    bin, and within a bin the background follows the genome. Candidates in
    which more than *max_n_frac* of the bases is N are skipped. Candidates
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
    max_n_frac : float or None, default 0.1
        Take no background window in which more than this fraction of the
        bases is not A, C, G or T (as in :func:`gsample_tiles`): its G+C
        fraction would rest on the few bases left. None sets no limit.
        *intervals* themselves are not filtered.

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
    if max_n_frac is not None and not 0 <= max_n_frac <= 1:
        raise ValueError("max_n_frac must be between 0 and 1")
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
        n_frac, cand_gc = _base_fractions(cand)
        b = bin_of(cand_gc)
        if max_n_frac is not None:
            b[n_frac > max_n_frac] = -1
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
            with _replaced_output(path) as tmp, open(tmp, "w") as f:
                f.write(text + "\n")
        return text


_Signals = _numpy.ndarray | dict[int, _numpy.ndarray] | None
"""A batch's signals: one array, or one array per bin size when *binsize* names the tracks."""

_Batch = (tuple[_numpy.ndarray, _Signals, _pandas.DataFrame]
          | tuple[_numpy.ndarray, _Signals, _pandas.DataFrame, _numpy.ndarray])
"""What a dataset reads: sequences, signals, windows and, with *contacts*, contact maps."""


def _select(y: _Signals, rows: _numpy.ndarray) -> _Signals:
    if y is None:
        return None
    return {size: array[rows] for size, array in y.items()} if isinstance(y, dict) else y[rows]


def _copy(y: _Signals) -> _Signals:
    if y is None:
        return None
    return {size: array.copy() for size, array in y.items()} if isinstance(y, dict) else y.copy()


def _track_names(values: Any, tracks: dict[str, str], what: str) -> list[str]:
    """The track names *values* holds, each given as a name or as a 0-based position in *tracks*."""
    names = list(tracks)
    out = []
    for value in values:
        if isinstance(value, str):
            if value not in tracks:
                raise ValueError(f"{what} names a track the dataset does not have: {value}")
            out.append(value)
        else:
            i = _whole(value, f"{what} (a track name or its position)", 0)
            if i >= len(names):
                raise ValueError(f"{what} has position {i}, past the {len(names)} tracks")
            out.append(names[i])
    return out


def _signal_groups(
    tracks: dict[str, str] | None, binsize: int | dict[str, int], shift_tracks: Any, signal_width: int
) -> list[tuple[int, dict[str, str], bool]]:
    """The tracks of one bin size, read in one call: (bin size, {name: expression}, moves with the
    sequence shift), in the order the tracks were given."""
    if tracks is None:
        if isinstance(binsize, dict):
            raise ValueError("binsize names tracks, but the dataset has none")
        if shift_tracks:
            raise ValueError("shift_tracks needs tracks")
        return []
    sizes = binsize if isinstance(binsize, dict) else dict.fromkeys(tracks, binsize)
    unknown = [n for n in sizes if n not in tracks]
    if unknown:
        raise ValueError(f"binsize names tracks the dataset does not have: {', '.join(unknown)}")
    missing = [n for n in tracks if n not in sizes]
    if missing:
        raise ValueError(f"binsize gives no bin size for {', '.join(missing)}")
    follow = set(_track_names(shift_tracks or [], tracks, "shift_tracks"))
    groups: dict[int, tuple[dict[str, str], bool]] = {}
    for name, expr in tracks.items():
        size = sizes[name]
        if signal_width % size:
            raise ValueError(f"binsize ({size}) does not divide signal_width ({signal_width})")
        group, follows = groups.setdefault(size, ({}, name in follow))
        if follows != (name in follow):
            raise ValueError(f"the tracks read at bin size {size} must either all or none be in shift_tracks")
        group[name] = expr
    return [(size, group, follows) for size, (group, follows) in groups.items()]


def _strand_perms(
    tracks: dict[str, str] | None, groups: list[tuple[int, dict[str, str], bool]], strand_pairs: Any
) -> tuple[list[list[str]] | None, dict[int, _numpy.ndarray | None]]:
    """The pairs as names, and the order the tracks of each group take when a window is flipped."""
    if not strand_pairs:
        return None, {size: None for size, _, _ in groups}
    if tracks is None:
        raise ValueError("strand_pairs needs tracks")
    pairs, seen = [], set()
    for pair in strand_pairs:
        two = _track_names(list(pair), tracks, "strand_pairs")
        if len(two) != 2 or two[0] == two[1]:
            raise ValueError("every entry of strand_pairs must be two different tracks")
        for name in two:
            if name in seen:
                raise ValueError(f"{name} is in more than one strand pair")
            seen.add(name)
        pairs.append(two)
    perms = {}
    for size, group, _ in groups:
        at = {name: i for i, name in enumerate(group)}
        perm = _numpy.arange(len(group))
        for a, b in pairs:
            if (a in at) != (b in at):
                raise ValueError(f"the strand pair {a}, {b} must be read at one bin size")
            if a in at:
                perm[at[a]], perm[at[b]] = at[b], at[a]
        perms[size] = None if (perm == _numpy.arange(len(group))).all() else perm
    return pairs, perms


# ----------------------------------------------------------------- targets written by gextract_to_npy


def _targets_metadata(path: str) -> dict[str, Any]:
    """The ``metadata.json`` of a directory :func:`gextract_to_npy` wrote."""
    if path.rstrip("/").endswith(".zarr"):
        raise ValueError("targets reads the .npy directory of gextract_to_npy, not a zarr group")
    manifest = os.path.join(path, "metadata.json")
    try:
        with open(manifest) as f:
            meta = json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"{manifest} is missing: targets takes a directory written by gextract_to_npy"
        ) from None
    if not isinstance(meta, dict) or meta.get("format") != "npy-dir-v1":
        raise ValueError(f"{manifest} does not describe a gextract_to_npy directory "
                         f"(format {meta.get('format') if isinstance(meta, dict) else None!r})")
    if not meta.get("track_names") or not meta.get("bin_size"):
        raise ValueError(f"{manifest} names no tracks or no bin size")
    return meta


def _targets_chroms(path: str, meta: dict[str, Any]) -> dict[str, str]:
    """Every name that stands for a chromosome of the targets -> the name the targets give it.
    A chromosome the database knows is also listed under the database's own name, so targets
    written for ``chr1`` serve a database that calls it ``1``."""
    chroms = [str(c) for c in meta.get("chromosomes") or []]
    if not chroms:
        chroms = sorted(f[:-4] for f in os.listdir(path) if f.endswith(".npy"))
    canonical = _shared._with_canonical_chroms(_pandas.DataFrame({"chrom": chroms}))["chrom"]
    known = {c: c for c in chroms}
    for c, name in zip(chroms, canonical.astype(str), strict=True):
        known.setdefault(name, c)
    return known


def _targets_columns(meta: dict[str, Any], tracks: dict[str, str]) -> _numpy.ndarray:
    """The column of each track in the arrays, by the names ``metadata.json`` gives the columns."""
    names = [str(n) for n in meta["track_names"]]
    column = {n: i for i, n in enumerate(names)}
    missing = [c for c in tracks.values() if c not in column]
    if missing:
        listed = ", ".join(names[:10]) + (", ..." if len(names) > 10 else "")
        raise ValueError(f"The targets have no column(s) {', '.join(missing)}. Their columns are: {listed}")
    return _numpy.array([column[c] for c in tracks.values()], dtype=_numpy.int64)


@dataclasses.dataclass
class _TargetDir:
    """The directory of targets the tracks of one bin size are read from."""

    path: str
    chroms: dict[str, str]          # _targets_chroms
    sizes: dict[str, int]           # the chromosome sizes metadata.json gives, by the targets' names
    columns: _numpy.ndarray         # the column of each track of the bin size (_targets_columns)


# ---------------------------------------------------------- contact maps written by gextract_2d_to_npy


@dataclasses.dataclass
class _ContactDir:
    """The directory of banded contact maps a dataset reads (gextract_2d_to_npy)."""

    path: str
    chroms: dict[str, str]          # _targets_chroms
    sizes: dict[str, int]           # the chromosome sizes metadata.json gives, by the export's names
    bin_size: int
    band: int


def _contacts_dir(path: str) -> _ContactDir:
    """The banded maps of a directory :func:`gextract_2d_to_npy` wrote, from its ``metadata.json``."""
    manifest = os.path.join(path, "metadata.json")
    try:
        with open(manifest) as f:
            meta = json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"{manifest} is missing: contacts takes a directory written by gextract_2d_to_npy"
        ) from None
    if not isinstance(meta, dict) or meta.get("format") != "npy-band-v1":
        raise ValueError(f"{manifest} does not describe a gextract_2d_to_npy directory "
                         f"(format {meta.get('format') if isinstance(meta, dict) else None!r})")
    size, band = meta.get("bin_size"), meta.get("band")
    if not isinstance(size, int) or not isinstance(band, int) or size <= 0 or band <= 0:
        raise ValueError(f"{manifest} gives no positive bin size and band")
    return _ContactDir(path, _targets_chroms(path, meta),
                       {str(c): int(n) for c, n in (meta.get("chrom_sizes") or {}).items()}, size, band)


def _contact_grid(grid: int, size: int, flank: int) -> tuple[int, int]:
    """The step and phase of the windows of a dataset with contacts: the signal window (the
    sequence window without tracks) starts at a position ``phase`` modulo ``step``, which is on
    the bin grid *grid* and *flank* bp after a multiple of the contacts' bin size *size*, where
    the sequence window starts."""
    step = _math.lcm(grid, size)
    for phase in range(0, step, grid):
        if (phase - flank) % size == 0:
            return step, phase
    raise ValueError(f"The sequence window cannot start on the {size} bp bins of the contacts while the signal "
                     f"window starts on the {grid} bp bin grid: width // 2 - signal_width // 2 ({flank}) must be "
                     f"a multiple of {_math.gcd(grid, size)}")


# --------------------------------------------------------------------------- virtual tracks in a spec


def _jsonable(value: Any) -> Any:
    """*value* as JSON data: arrays and DataFrames become lists and columns of lists. Anything
    else that JSON cannot hold (a model, a function) raises TypeError."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, _numpy.generic):
        return value.item()
    if isinstance(value, _numpy.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, _pandas.DataFrame):
        return {str(c): [_jsonable(v) for v in value[c].tolist()] for c in value.columns}
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    raise TypeError(f"{type(value).__name__} cannot be written as JSON")


def _vtrack_spec(name: str) -> dict[str, Any] | None:
    """The definition of a virtual track (:func:`gvtrack_info`) as JSON data, without the fields
    that are derived from it. None for a definition JSON cannot hold, such as a model or a
    function source."""
    from .vtracks import gvtrack_info

    info = gvtrack_info(name)
    for key in ("filter_key", "filter_stats", "kind"):
        info.pop(key, None)
    try:
        # anchor=None (edits that keep the length) is not the default anchor
        return {k: _jsonable(v) for k, v in info.items() if v is not None or k == "anchor"}
    except TypeError:
        return None


# JSON writes a matrix without rows as [], which has no columns: the number of columns of the
# matrices that can be empty, the couplings of a potts model without any
_EMPTY_MATRIX_COLUMNS = {"J": 16, "pairs": 2}


def _create_vtrack(name: str, definition: dict[str, Any] | None) -> None:
    """Create the virtual track a spec records, and check that it has the recorded definition.
    A definition of None means the spec could not hold it, so the virtual track must already
    exist."""
    from .vtracks import (
        gvtrack_array_slice,
        gvtrack_create,
        gvtrack_filter,
        gvtrack_iterator,
        gvtrack_iterator_2d,
        gvtrack_rm,
    )

    if definition is None:
        if name in _shared._VTRACKS:
            return
        raise ValueError(f"The spec records virtual track {name!r} without its definition: its source "
                         "is a model or a function, which a spec cannot hold. Create it before from_spec.")
    rest = dict(definition)
    src = rest.pop("src", None)
    if isinstance(src, dict):
        src = _pandas.DataFrame(src)
    func = rest.pop("func", None)
    params = rest.pop("params", None)
    sshift, eshift = rest.pop("sshift", 0), rest.pop("eshift", 0)
    mask = rest.pop("filter", None)
    dim = rest.pop("dim", None)
    columns = rest.pop("slice", None)
    shifts_2d = {k: rest.pop(k) for k in ("sshift1", "eshift1", "sshift2", "eshift2") if k in rest}
    two_d = rest.pop("itr_type", None) == "2d"
    for key, value in rest.items():
        if isinstance(value, dict):      # a DataFrame: the edits, a pssm with named columns
            rest[key] = _pandas.DataFrame(value)
        elif isinstance(value, list) and value and isinstance(value[0], list):
            rest[key] = _numpy.array(value)   # a matrix: a pssm, the couplings of a potts model
        elif isinstance(value, list) and not value and key in _EMPTY_MATRIX_COLUMNS:
            rest[key] = _numpy.zeros((0, _EMPTY_MATRIX_COLUMNS[key]))
    # gvtrack_create turns the 1-based spat_min and spat_max into the first and last anchor of
    # the motif (vtracks._convert_spat_range); give it the positions it was given
    if rest.get("spat_min") is not None:
        rest["spat_min"] += 1
    if rest.get("spat_max") is not None:
        rest["spat_max"] += len(rest["pssm"])
    # edits of the genome are kept as the bases they write
    edits = rest.get("edits")
    if isinstance(edits, _pandas.DataFrame) and "op" not in edits.columns:
        rest["edits"] = edits.assign(op="seq")
    gvtrack_create(name, src, func, params, sshift, eshift, **rest)
    if dim is not None:
        gvtrack_iterator(name, dim=dim, sshift=sshift, eshift=eshift)
    if two_d:
        gvtrack_iterator_2d(name, **shifts_2d)
    if mask is not None:
        gvtrack_filter(name, _pandas.DataFrame(mask))
    if columns is not None:
        gvtrack_array_slice(name, slice=columns.get("slice"), func=columns.get("func", "avg"),
                            params=columns.get("params"))

    made = _vtrack_spec(name) or {}
    differ = [k for k, v in definition.items()
              if json.dumps(made.get(k), sort_keys=True) != json.dumps(v, sort_keys=True)]
    if differ:
        gvtrack_rm(name)
        raise ValueError(f"Virtual track {name!r} was not created as the spec records it: "
                         f"{', '.join(differ)} differ")


class WindowDataset:
    """Batches of one-hot sequence and track signals over fixed-width windows.

    One item is one batch: ``ds[i]`` returns ``(x, y, meta)`` with ``x`` the
    one-hot sequences ``(B, 4, width)`` uint8, ``y`` the signals
    ``(B, T, signal_width // binsize)`` float32 (None without *tracks*, a
    dict of one such array per bin size when *binsize* names the tracks) and
    ``meta`` a DataFrame with one row per window. With *contacts*, ``ds[i]``
    returns ``(x, y, meta, contacts)``, with the contact maps of the
    windows ``(B, n, n)`` float32. By default the arrays match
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

    Samples can also be read one by one. :meth:`windows` gives the windows
    the dataset reads for given samples of the current epoch, with the shift
    and the flip drawn for each, and :meth:`read` reads any samples, or a
    table of windows another dataset of the same geometry gave, in one call.
    A training loop with its own sampler places the windows itself that way,
    and still reads them as the dataset does.

    By default windows use the bin grid. A window is centred on its
    interval as in :func:`gextract_windows`
    (``mid = start + (end - start) // 2``); with *tracks*, the centre is
    then moved left by less than *binsize* so that the signal window starts
    at a multiple of *binsize* (of the least common multiple of the bin
    sizes, when there are several), and the sequence window moves with it. Bins
    on the grid are read several times faster than bins off it, and they are
    the bins of a track made with the same bin size. An interval that is
    already a window on the grid (as :func:`gsample_tiles` gives with a
    *width* and *stride* that are multiples of *binsize*) is not moved.
    With *contacts*, the sequence window also starts on a bin of the
    contacts (see *contacts*). Batch metadata describes the actual reads. The intervals attribute
    holds fixed windows before augmentation or the retained crop regions.

    Windows that run past a chromosome end are left out when the dataset is
    made unless padding is enabled. Omitted rows are listed in ``ds.dropped``.

    The shuffle depends on (seed, epoch). Crops and augmentation depend
    on (seed, epoch, sample index before shuffling). Each worker computes
    the same batch. Call set_epoch before starting workers for each epoch.
    Rows with strand -1 are reverse complemented before any random flip.
    Read batches with the same database and user root used to create the dataset.
    When reading tracks, use the original working directory too.

    With *world_size* ranks the windows of an epoch are shared out between
    them: every rank draws the same order from (seed, epoch) and reads every
    *world_size*-th window of it, from its own *rank*. The shares are
    disjoint and together they are the whole epoch, so a window is read once
    per epoch over all the ranks. A window keeps the crop, shift and flip it
    would have in a dataset of one rank. The ranks' numbers of batches differ
    by at most one. With ``drop_last=True`` they are equal, as with torch's
    ``DistributedSampler(drop_last=True)``: the last ``n % world_size``
    windows of the epoch's order are left out, every rank reads
    ``n // world_size`` windows, and only whole batches of them.

    Parameters
    ----------
    intervals : DataFrame, str or dict
        The loci, as for :func:`gextract_windows`: 1D intervals, or a dict
        of named intervals, e.g. ``{"peak": peaks, "neg": background}``,
        whose rows are concatenated and labelled by a ``set`` column.
    tracks : str, list of str or dict, optional
        Track expressions for ``y``; a dict maps names to expressions.
        Virtual tracks must exist when a batch is read. With *targets*, the
        names of columns of the arrays instead, and a dict renames them.
        None for sequence only, or, with *targets*, for every column.
    width : int
        Width of the sequence window.
    binsize : int or dict, default 1
        Bin size of the signals; it must divide *signal_width*. A dict maps
        every track name to its own bin size, and ``y`` is then a dict of
        one ``(B, T, signal_width // binsize)`` array per bin size, holding
        the tracks of that bin size in the order of *tracks*. With
        *targets*, every bin size must be that of a directory of the
        targets.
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
        out, and with several ranks also the last ``n % world_size`` windows
        of the epoch's order, so that every rank has the same number of
        batches.
    prefetch : int, optional
        Batches extracted per call. Default: as many as give about 512
        windows and at most 64 MB of one-hot sequence per call, at least 1
        (8 for batches of 64 windows of 2 kb, 1 for batches of 64 windows of
        524 kb).
    split : ChromSplit, optional
        The split the intervals come from, to be recorded in ``spec``. It
        does not filter the intervals.
    targets : str, path or list of them, optional
        A directory of ``.npy`` files :func:`gextract_to_npy` wrote: ``y``
        is taken from its memory-mapped arrays instead of read from the
        tracks, and *tracks* names their columns. The windows, bins,
        padding, crops, shifts, flips and order are those of a dataset that
        reads the tracks, and the values are the ones the files hold. A bin
        the chromosome covers only in part, or past the rows of an array,
        is NaN. *binsize* must be the bin size of the export, and every
        chromosome of the intervals must be in it. The sequence is still
        read from the database. With a *binsize* dict of several bin sizes,
        a list of directories, one per bin size: each track is a column of
        the directory of its bin size, and *tracks* must then be given. The
        tracks of *shift_tracks* are read from targets only at bin size 1,
        since a shifted window is off the bin grid.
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
        Batch start and end include the shift. Signal coordinates stay
        fixed, except for the tracks of *shift_tracks*, whose window moves
        with the sequence and so begins at
        ``start + width // 2 - signal_width // 2``.
    reverse_complement : bool, default False
        Independently flip each window with probability one half. Reverse
        and complement sequence and reverse signal bins in each track, and
        swap the tracks of each pair of *strand_pairs*. When ``width -
        signal_width`` is odd the signal is one base off centre, on the
        other side after a flip. Batch strand gives the resulting
        orientation as 1 or -1. A flipped contact map is reversed along
        both axes.
    strand_pairs : list of pairs, optional
        Tracks (names or their 0-based positions in *tracks*) that hold the
        two strands of one signal, as in :class:`GpuWindows`'s ``batches``. The two
        are swapped wherever a window is flipped: a row of strand -1 and a
        flip drawn by *reverse_complement* (both: no swap). A track is in at
        most one pair, and the two tracks of a pair are read at one bin size.
    shift_tracks : list of str, optional
        Tracks whose signal window moves with the sequence shift (see
        *shift_max*), for labels that follow the bases, such as a track read
        at ``binsize`` 1. The other tracks keep the fixed signal window. The
        tracks read at one bin size must either all or none be named here,
        and a shifted window starts on the bin grid only where the bin size
        is 1 or divides the shift.
    seq : str or path-like, optional
        Read ``x`` from another genome: a FASTA file with its ``.fai`` index,
        as :func:`gsetroot` takes one, or the root of another database (a
        designed genome built on the assembly the database holds, for
        example). The intervals, the windows, the tracks and the targets stay
        those of the open database, and the other genome must give every
        chromosome of the intervals the same name and the same size, else the
        dataset is refused. Crops, shifts and flips are drawn as they would
        be, so two datasets that differ only in *seq* read the same windows
        of two genomes.
    rank : int, default 0
        The rank of this process, from 0 to ``world_size - 1``.
    world_size : int, default 1
        Number of ranks reading the dataset, each its own share of the epoch.
    contacts : str or path, optional
        A directory :func:`gextract_2d_to_npy` wrote: each batch also has
        the contact map of each window's sequence window, ``(B, n, n)``
        float32 with ``n = width // bin_size`` (the export's bin size, which
        must divide *width*), read from the memory-mapped arrays. Entry
        ``[a, b]`` is the cell of bins ``a`` and ``b`` of the window, from
        the export's cell ``(min, max)`` of their bins on the chromosome, so
        the map is symmetric. The windows start on the export's bins: the
        centre of a window is moved left, as for the bin grid of the
        signals, until both the sequence window starts on a bin of the
        contacts and the signal window on the bin grid of the tracks (an
        error when no position does), and crops are drawn at such
        positions. The map follows the sequence through crops, shifts and
        flips: a shift moves it by the shift rounded to whole bins (half a
        bin rounds towards no move), so a shift shorter than half a bin
        leaves it in place, and a flipped window has its map reversed along
        both axes. NaN are the cells the export does not hold (farther from
        the diagonal than its band) and the rows and columns of bins that are
        partly or wholly outside the chromosome. Every chromosome of the
        intervals must be in the export, with this database's size.

    Attributes
    ----------
    intervals : DataFrame
        The regions in crop mode. Otherwise one row per fixed window with ``chrom``, ``start``, ``end`` of the
        sequence window, ``strand`` if given, ``signal_start`` and
        ``signal_end`` with tracks, the other columns of the input,
        ``index`` (the 0-based row of the input) and, for a dict, ``set``.
        The ``signal_start`` and ``signal_end`` columns of the input are
        not kept in either mode.
    dropped : DataFrame
        ``index`` and ``reason`` of the rows left out.
    targets : str, list of str or None
        The absolute path of the directory the signals are read from, or
        the list of them, as *targets* was given; None without targets.
    seq : str or None
        The absolute path of the genome the sequence is read from, as *seq*
        was given; None when it is the open database's.
    n_windows : int
        The number of samples in an epoch, over all the ranks: the sample
        indexes of :meth:`windows` and :meth:`read` run from 0 to
        ``n_windows - 1``.
    contacts : str or None
        The absolute path of the directory the contact maps are read from;
        None without contacts.
    spec : dict
        Tracks, the definition of every virtual track they use, the targets,
        the contacts, widths, bin size, batch settings, the split and the pymisha version,
        with ``to_json(path=None)``. ``n_windows`` counts the whole epoch,
        over all the ranks. Save it with the model and rebuild the dataset
        with :meth:`from_spec`.

    See Also
    --------
    torch_loader, gextract_windows, gsample_tiles, gsample_matched, gextract_to_npy, gextract_2d_to_npy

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
    >>> both = ml.WindowDataset(tiles, {"binned": "dense_track", "per_base": "dense_track"},
    ...                         width=2000, binsize={"binned": 50, "per_base": 1}, batch_size=32)
    >>> {size: signals.shape for size, signals in both[0][1].items()}
    {50: (32, 1, 40), 1: (32, 1, 2000)}

    The same signals read from a genome-wide export instead of the track:

    >>> import os, tempfile
    >>> import numpy as np
    >>> out = pm.gextract_to_npy(["dense_track"], 50, os.path.join(tempfile.mkdtemp(), "arrays"))
    >>> cached = ml.WindowDataset(tiles, {"dense": "dense_track"}, width=2000, binsize=50,
    ...                           batch_size=32, targets=out)
    >>> np.array_equal(cached[0][1], y, equal_nan=True)
    True

    The contact map of each window, from an export of a 2D track in 500 bp cells:

    >>> pm.gvtrack_create("rects_area", "rects_track", func="area")
    >>> cells = pm.gextract_2d_to_npy("rects_area", 500, 8, os.path.join(tempfile.mkdtemp(), "contacts"))
    >>> with_maps = ml.WindowDataset(tiles, {"dense": "dense_track"}, width=2000, binsize=50,
    ...                              batch_size=32, contacts=cells)
    >>> x, y, meta, maps = with_maps[0]
    >>> maps.shape
    (32, 4, 4)
    >>> pm.gvtrack_clear()
    """

    def __init__(
        self,
        intervals: _pandas.DataFrame | str | dict,
        tracks: str | list[str] | dict[str, str] | None = None,
        width: int | None = None,
        binsize: int | dict[str, int] = 1,
        signal_width: int | None = None,
        batch_size: int = 64,
        shuffle: bool = False,
        seed: int = 60427,
        drop_last: bool = False,
        prefetch: int | None = None,
        split: ChromSplit | None = None,
        *,
        targets: str | os.PathLike[str] | list[str | os.PathLike[str]] | None = None,
        samples_per_region: int | None = None,
        pad: bool = False,
        shift_max: int = 0,
        reverse_complement: bool = False,
        strand_pairs: list | None = None,
        shift_tracks: list[str] | None = None,
        seq: str | os.PathLike[str] | None = None,
        rank: int = 0,
        world_size: int = 1,
        contacts: str | os.PathLike[str] | None = None,
    ) -> None:
        if intervals is None or width is None:
            raise ValueError("Usage: WindowDataset(intervals, tracks, width=..., binsize=..., ...)")
        _checkroot()
        self._db = (_shared._GROOT, _shared._UROOT)
        self._gwd = _shared._GWD
        self.width = _whole(width, "width", 1)
        self.binsize: int | dict[str, int] = (
            {str(k): _whole(v, f"binsize[{k!r}]", 1) for k, v in binsize.items()}
            if isinstance(binsize, dict) else _whole(binsize, "binsize", 1)
        )
        self.batch_size = _whole(batch_size, "batch_size", 1)
        self.shuffle = bool(shuffle)
        self.seed = _whole(seed, "seed", 0)
        self.drop_last = bool(drop_last)
        self.world_size = _whole(world_size, "world_size", 1)
        self.rank = _whole(rank, "rank", 0)
        if self.rank >= self.world_size:
            raise ValueError(f"rank ({self.rank}) must be below world_size ({self.world_size})")
        self.epoch = 0
        for name, value in (("pad", pad), ("reverse_complement", reverse_complement)):
            if not isinstance(value, (bool, _numpy.bool_)):
                raise ValueError(f"{name} must be True or False")
        self.pad = bool(pad)
        self.reverse_complement = bool(reverse_complement)
        self.seq = _seq_source.record(seq)
        self.shift_max = _whole(shift_max, "shift_max", 0)
        self.samples_per_region = None if samples_per_region is None else _whole(
            samples_per_region, "samples_per_region", 1
        )

        self.targets: str | list[str] | None = None
        metas: dict[str, dict[str, Any]] = {}       # metadata.json of each directory of the targets
        if targets is not None:
            several = isinstance(targets, (list, tuple))
            given = list(targets) if isinstance(targets, (list, tuple)) else [targets]
            paths = [os.path.abspath(os.fspath(t)) for t in given]
            if not paths:
                raise ValueError("targets is an empty list")
            self.targets = paths if several else paths[0]
            metas = {path: _targets_metadata(path) for path in paths}
            if tracks is None:
                if len(metas) > 1:
                    raise ValueError("With several directories of targets, tracks must name the columns to read")
                tracks = [str(n) for n in metas[paths[0]]["track_names"]]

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
        self._groups = _signal_groups(self.tracks, self.binsize, shift_tracks, self.signal_width)
        self.shift_tracks = [name for _, group, follows in self._groups if follows for name in group] or None
        self.strand_pairs, self._perms = _strand_perms(self.tracks, self._groups, strand_pairs)

        # the directory of the targets that each bin size is read from, and its arrays once mapped
        self._target_dirs: dict[int, _TargetDir] = {}
        self._target_arrays: dict[tuple[int, str], _numpy.ndarray] = {}
        if metas:
            by_size: dict[int, str] = {}
            for path, meta in metas.items():
                size = int(meta["bin_size"])
                if size in by_size:
                    raise ValueError(f"The targets at {by_size[size]} and at {path} both hold bins of {size} bp")
                by_size[size] = path
            for size, group, follows in self._groups:
                if size not in by_size:
                    sizes_held = ", ".join(str(int(m["bin_size"])) for m in metas.values())
                    raise ValueError(f"The targets hold bins of {sizes_held} bp, not binsize ({size})")
                if follows and size > 1 and self.shift_max:
                    raise ValueError(f"The tracks of shift_tracks are read at bin size {size}, but targets hold only "
                                     "the bins of the grid: read them at bin size 1")
                path = by_size.pop(size)
                meta = metas[path]
                self._target_dirs[size] = _TargetDir(
                    path, _targets_chroms(path, meta),
                    {str(c): int(n) for c, n in (meta.get("chrom_sizes") or {}).items()},
                    _targets_columns(meta, group),
                )
            if by_size:
                raise ValueError(f"No track is read at the bin size of the targets at {', '.join(by_size.values())}")

        self.contacts: str | None = None
        self._contact_dir: _ContactDir | None = None
        self._contact_arrays: dict[str, _numpy.ndarray] = {}
        if contacts is not None:
            self.contacts = os.path.abspath(os.fspath(contacts))
            self._contact_dir = _contacts_dir(self.contacts)
            if self.width % self._contact_dir.bin_size:
                raise ValueError(f"The bin size of the contacts ({self._contact_dir.bin_size}) does not divide "
                                 f"width ({self.width})")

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
        sizes = _chrom_sizes(names)
        if self.seq is not None:
            _seq_source.check(_seq_source.source(self.seq), names, sizes)
        chrom_lens = sizes[codes]
        _minus_strand(iv)  # checks the strand column
        for bin_size, target in self._target_dirs.items():
            missing = [c for c in names if c not in target.chroms]
            if missing:
                raise ValueError(f"The targets at {target.path} have no array for "
                                 f"{', '.join(missing)}. Keep the windows of the chromosomes they hold.")
            for name, size in zip(names, sizes, strict=True):
                written = target.sizes.get(target.chroms[name])
                held = None
                if written is not None and written != int(size):
                    held = f"a {written} bp {name}"
                elif self._array(bin_size, name).shape[0] > -(-int(size) // bin_size):
                    held = f"{self._array(bin_size, name).shape[0]} bins of {name}"
                if held is not None:
                    raise ValueError(f"The targets hold {held}, but this database's {name} is {int(size)} bp. "
                                     "They come from another genome.")
        if self._contact_dir is not None:
            cd = self._contact_dir
            missing = [c for c in names if c not in cd.chroms]
            if missing:
                raise ValueError(f"The contacts at {cd.path} have no array for {', '.join(missing)}. "
                                 "Keep the windows of the chromosomes they hold.")
            for name, size in zip(names, sizes, strict=True):
                written = cd.sizes.get(cd.chroms[name])
                rows = self._contact_array(name).shape[0]
                if (written is not None and written != int(size)) or rows != -(-int(size) // cd.bin_size):
                    raise ValueError(f"The contacts hold {rows} bins of {cd.bin_size} bp of {name}, but this "
                                     f"database's {name} is {int(size)} bp. They come from another genome.")

        self._grid = _math.lcm(*[size for size, _, _ in self._groups]) if self._groups else 1
        # the signal windows (the sequence windows without tracks) start at _phase modulo _step:
        # on the bin grid, and with contacts also where the sequence window starts on their bins
        self._step, self._phase = self._grid, 0
        if self._contact_dir is not None:
            span = (self.signal_width or self.width) if self.samples_per_region is not None else self.signal_width
            self._step, self._phase = _contact_grid(self._grid, self._contact_dir.bin_size,
                                                    self.width // 2 - span // 2)
        if self.samples_per_region is not None:
            # Limit target starts so the surrounding sequence also fits.
            span = self.signal_width or self.width
            flank = self.width // 2 - span // 2
            lo, hi = starts, ends - span
            if not self.pad:
                lo = _numpy.maximum(lo, max(0, flank))
                hi = _numpy.minimum(hi, chrom_lens - max(span, self.width - flank))
            first = lo + (self._phase - lo) % self._step
            count = (hi - first) // self._step + 1
            keep = _numpy.flatnonzero(count > 0)
            if not len(keep):
                on_bins = "" if self._contact_dir is None else (
                    f" whose sequence window starts on the {self._contact_dir.bin_size} bp bins of the contacts")
                raise ValueError("No region contains a valid crop" + on_bins)
            self._counts = count[keep]
            mids = first + span // 2
            seq_start, seq_end = starts, ends
        else:
            mids = starts + (ends - starts) // 2
            if self.tracks is not None or self._contact_dir is not None:  # the signal window starts on the grid
                mids -= (mids - self.signal_width // 2 - self._phase) % self._step
            seq_start = mids - self.width // 2
            sig_start = mids - self.signal_width // 2
            seq_end = seq_start + self.width
            lo, hi = seq_start, seq_end
            if self.tracks is not None:
                lo, hi = _numpy.minimum(lo, sig_start), _numpy.maximum(hi, sig_start + self.signal_width)
            keep = _numpy.arange(len(iv)) if self.pad else _numpy.flatnonzero((lo >= 0) & (hi <= chrom_lens))
            if not len(keep):
                moved = "" if self._contact_dir is None else (
                    f" once moved to start on the {self._contact_dir.bin_size} bp bins of the contacts")
                raise ValueError("No window lies within its chromosome" + moved)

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
        # signal_start and signal_end of the input (such as another dataset's intervals) are not
        # carried over: they would describe other windows, in crop mode and without tracks too
        own = ("chrom", "start", "end", "strand", "index", "set", "signal_start", "signal_end")
        for col in iv.columns:
            if col not in own and col not in table.columns:
                table[col] = iv[col].to_numpy()[keep]
        table["index"] = keep
        if set_labels is not None:
            table["set"] = set_labels[keep]
        self.intervals = table
        off = _numpy.setdiff1d(_numpy.arange(len(iv)), keep)
        reason = "no_crop" if self.samples_per_region is not None else "off_chrom"
        self.dropped = _pandas.DataFrame({"index": off, "reason": _numpy.full(len(off), reason, dtype=object)})
        self._n = len(keep) * (self.samples_per_region or 1)
        if self.world_size > self._n:
            raise ValueError(f"world_size ({self.world_size}) is more than the number of windows ({self._n})")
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
        if (self.tracks is not None and self.targets is None
                and os.path.realpath(self._gwd or "") != os.path.realpath(_shared._GWD or "")):
            raise RuntimeError("WindowDataset requires the working directory it was created with. "
                               "Restore it or create a new WindowDataset.")

    def __getstate__(self) -> dict[str, Any]:
        """The arrays of the targets and contacts are left out: each process maps the files itself."""
        return {**self.__dict__, "_target_arrays": {}, "_contact_arrays": {}}

    def _contact_array(self, chrom: str) -> _numpy.ndarray:
        """The memory-mapped banded array of a chromosome in the contacts."""
        arr = self._contact_arrays.get(chrom)
        if arr is None:
            cd = self._contact_dir
            assert cd is not None
            path = os.path.join(cd.path, f"{cd.chroms[chrom]}.npy")
            arr = _numpy.load(path, mmap_mode="r")
            if arr.ndim != 2 or arr.shape[1] != cd.band:
                raise ValueError(f"{path} holds an array of shape {arr.shape}, not one row per bin with the "
                                 f"{cd.band} columns of the band metadata.json gives")
            self._contact_arrays[chrom] = arr
        return arr

    def _array(self, size: int, chrom: str) -> _numpy.ndarray:
        """The memory-mapped array of a chromosome in the targets of bin size *size*."""
        arr = self._target_arrays.get((size, chrom))
        if arr is None:
            target = self._target_dirs[size]
            path = os.path.join(target.path, f"{target.chroms[chrom]}.npy")
            arr = _numpy.load(path, mmap_mode="r")
            if arr.ndim != 2 or arr.shape[1] <= int(target.columns.max()):
                raise ValueError(f"{path} holds an array of shape {arr.shape}, not one row per bin with "
                                 "the columns metadata.json names")
            self._target_arrays[(size, chrom)] = arr
        return arr

    def __len__(self) -> int:
        if self.drop_last:      # every rank reads n // world_size windows (_order)
            return self._n // self.world_size // self.batch_size
        n = self._n // self.world_size + (self.rank < self._n % self.world_size)
        return -(-n // self.batch_size)

    @property
    def n_windows(self) -> int:
        """The number of samples in an epoch, over all the ranks: :meth:`windows` and :meth:`read`
        take the sample indexes 0 to ``n_windows - 1``. The ``n_windows`` of :attr:`spec`."""
        return self._n

    def set_epoch(self, epoch: int) -> None:
        """Choose the epoch for crops, augmentation and shuffling.

        With ``shuffle=True`` every epoch has its own order of the windows,
        a function of ``(seed, epoch)``. Call it before iterating (and before a loader starts its
        workers)."""
        self.epoch = _whole(epoch, "epoch", 0)

    def _vtracks(self) -> dict[str, dict[str, Any] | None]:
        """The definition of every virtual track the track expressions use, in the order they
        were created (:func:`gvtrack_info`); None where a spec cannot hold it."""
        if self.tracks is None or self.targets is not None:
            return {}
        from .expr import _find_vtracks_in_expr

        used = {name for expr in self.tracks.values() for name in _find_vtracks_in_expr(expr)}
        return {name: _vtrack_spec(name) for name in _shared._VTRACKS if name in used}

    @property
    def spec(self) -> _Spec:
        from . import __version__

        keys = ("samples_per_region", "pad", "shift_max", "reverse_complement", "strand_pairs",
                "shift_tracks", "seq")
        options: dict[str, Any] = {key: getattr(self, key) for key in keys if getattr(self, key)}
        if self.world_size > 1:
            options["rank"], options["world_size"] = self.rank, self.world_size
        spec = _Spec(tracks=self.tracks)
        if self.targets is not None:
            spec["targets"] = self.targets
        if self.contacts is not None:
            spec["contacts"] = self.contacts
        vtracks = self._vtracks()
        if vtracks:
            spec["vtracks"] = vtracks
        spec.update(
            width=self.width,
            signal_width=self.signal_width if self.tracks is not None else None,
            binsize=self.binsize,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            seed=self.seed,
            drop_last=self.drop_last,
            n_windows=self.n_windows,
            **options,
            split=None if self.split is None else self.split.to_dict(),
            pymisha_version=__version__,
        )
        return spec

    @classmethod
    def from_spec(cls, spec: dict[str, Any] | str | os.PathLike[str], intervals: Any,
                  **overrides: Any) -> WindowDataset:
        """Rebuild a dataset from a saved :attr:`spec`.

        Takes the spec itself or the path of the JSON file
        ``spec.to_json(path)`` wrote, creates the virtual tracks it records
        (:func:`gvtrack_create`, overwriting a virtual track of the same
        name) and returns the dataset over *intervals*. The spec holds no
        windows, so the intervals are given here; *overrides* replace any
        argument of :class:`WindowDataset`, for example to read the
        validation windows in another batch size. A spec of a dataset that
        reads *targets* (or *contacts*) reads the same directories, and the spec of one of
        several ranks rebuilds that rank's share (pass ``rank=`` for
        another's).

        A virtual track whose definition the spec could not hold (a model
        or a function source) is named with no definition: the one this
        session has created is used. A spec written by pymisha 0.36 or
        earlier records no virtual tracks; create them before calling
        ``from_spec``.

        Parameters
        ----------
        spec : dict or path
            The spec, or the path of the file it was written to.
        intervals : DataFrame, str or dict
            The loci, as for :class:`WindowDataset`.
        **overrides
            Arguments of :class:`WindowDataset` that replace those of the
            spec.

        Returns
        -------
        WindowDataset

        Raises
        ------
        ValueError
            If *spec* is not a spec, if it names a virtual track without
            its definition and no virtual track of that name exists, or if
            a virtual track it records cannot be created with that
            definition in this database.

        Examples
        --------
        >>> import pymisha as pm
        >>> from pymisha import ml
        >>> _ = pm.gdb_init_examples()
        >>> pm.gvtrack_create("atac_sum", "dense_track", func="sum")
        >>> tiles = pm.gsample_tiles(2000, chroms=["chr1"])
        >>> spec = ml.WindowDataset(tiles, {"atac": "atac_sum"}, width=2000, binsize=50).spec
        >>> pm.gvtrack_clear()
        >>> ds = ml.WindowDataset.from_spec(spec, tiles, batch_size=16)
        >>> pm.gvtrack_info("atac_sum")["func"], ds.batch_size
        ('sum', 16)
        >>> pm.gvtrack_clear()
        """
        if isinstance(spec, (str, os.PathLike)):
            with open(os.fspath(spec)) as f:
                spec = json.load(f)
        if not isinstance(spec, dict) or "width" not in spec:
            raise ValueError("spec must be the dict WindowDataset.spec returns, or the path of its JSON file")
        for name, definition in (spec.get("vtracks") or {}).items():
            _create_vtrack(str(name), definition)
        kwargs: dict[str, Any] = {
            key: spec[key] for key in
            ("tracks", "targets", "width", "binsize", "signal_width", "batch_size", "shuffle", "seed",
             "drop_last", "samples_per_region", "pad", "shift_max", "reverse_complement", "strand_pairs",
             "shift_tracks", "seq", "rank", "world_size", "contacts")
            if spec.get(key) is not None
        }
        if spec.get("split") is not None:
            kwargs["split"] = ChromSplit.from_dict(spec["split"])
        kwargs.update(overrides)
        return cls(intervals, **kwargs)

    def _order(self) -> _numpy.ndarray:
        """The windows of the epoch, in the order they are read; with ``world_size`` ranks, every
        ``world_size``-th window of the same order, from this rank's position in it. With
        ``drop_last`` the last ``n % world_size`` windows of the order are left out, so that every
        rank reads the same number of windows."""
        n = self._n
        order = (_numpy.random.default_rng([self.seed, self.epoch]).permutation(n) if self.shuffle
                 else _numpy.arange(n))
        if self.world_size == 1:
            return order
        if self.drop_last:
            order = order[:n - n % self.world_size]
        return order[self.rank::self.world_size]

    def _draw(self, indices: _numpy.ndarray, epoch: int | None = None
              ) -> tuple[_pandas.DataFrame, _numpy.ndarray, _numpy.ndarray, _numpy.ndarray, _numpy.ndarray]:
        """The windows of the samples *indices* in *epoch* (default the current one): the table,
        the row of :attr:`intervals` each sample comes from, the middle of each signal window, and
        the shift and the flip drawn for each (the columns :meth:`windows` adds)."""
        rows = indices % len(self.intervals) if self.samples_per_region else indices
        meta = self.intervals.iloc[rows].reset_index(drop=True)
        mids = self._mids[rows]
        shifts = _numpy.zeros(len(rows), dtype=_numpy.int64)
        flips = _numpy.zeros(len(rows), dtype=bool)
        if self.samples_per_region or self.shift_max or self.reverse_complement:
            for i, (index, row) in enumerate(zip(indices, rows, strict=True)):
                rng = _numpy.random.default_rng([self.seed, self.epoch if epoch is None else epoch,
                                                 int(index), 1])
                if self.samples_per_region:
                    mids[i] += self._step * rng.integers(self._counts[row])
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
        return meta, rows, mids, shifts, flips

    def _plan(self, indices: _numpy.ndarray) -> tuple[_pandas.DataFrame, _numpy.ndarray, _numpy.ndarray,
                                                       _numpy.ndarray]:
        meta, rows, mids, shifts, _ = self._draw(indices)
        order = _numpy.lexsort((mids, self._codes[rows]))
        return meta, order, self._lengths[rows[order]], shifts[order]

    def _signals(self, loci: _pandas.DataFrame, lengths: _numpy.ndarray,
                 shifts: _numpy.ndarray) -> _Signals:
        """One array per bin size, each read at its own signal window."""
        if self.tracks is None:
            return None
        start = loci["signal_start"].to_numpy()
        out = {size: self._group_signals(loci, lengths, start + shifts if follows else start, size, tracks)
               for size, tracks, follows in self._groups}
        return out if isinstance(self.binsize, dict) else out[self._groups[0][0]]

    def _target_signals(self, loci: _pandas.DataFrame, lengths: _numpy.ndarray, start: _numpy.ndarray,
                        size: int) -> _numpy.ndarray:
        """The bins of each signal window, which starts at *start* (on the grid of *size*, or any
        base for a size of 1), taken from the arrays of the targets of bin size *size*. A bin
        outside the chromosome, or past the rows the targets hold, is NaN, as it is when the tracks
        are read."""
        n = self.signal_width // size
        start = start // size
        whole = lengths // size     # the bins the chromosome covers whole, the ones _group_signals reads
        chroms = loci["chrom"].to_numpy()
        cols = self._target_dirs[size].columns
        y = _numpy.full((len(loci), len(cols), n), _numpy.nan, dtype=_numpy.float32)
        for chrom in _pandas.unique(chroms):
            arr = self._array(size, str(chrom))
            # every column of the array, in its own order: read the rows without selecting columns
            all_columns = len(cols) == arr.shape[1] and bool((cols == _numpy.arange(len(cols))).all())
            rows = _numpy.flatnonzero(chroms == chrom)
            last = _numpy.minimum(whole[rows], arr.shape[0])
            for row, bins in zip(rows, last, strict=True):
                first = int(start[row])
                lo, hi = max(0, -first), min(n, int(bins) - first)
                if hi > lo:
                    block = arr[first + lo:first + hi]
                    y[row, :, lo:hi] = (block if all_columns else block[:, cols]).T
        minus = _minus_strand(loci)
        y[minus] = y[minus, :, ::-1]
        return y

    def _group_signals(self, loci: _pandas.DataFrame, lengths: _numpy.ndarray, start: _numpy.ndarray,
                       size: int, tracks: dict[str, str]) -> _numpy.ndarray:
        """Read equal stretches of complete bins together and preserve their offsets."""
        if self._target_dirs:
            return self._target_signals(loci, lengths, start, size)
        n = self.signal_width // size
        left = _numpy.clip(-(start // size), 0, n)      # bins before the chromosome
        right = _numpy.clip((lengths - start) // size, 0, n)
        if (left == 0).all() and (right == n).all():
            iv = loci.assign(start=start, end=start + self.signal_width)
            y = gextract_windows(iv, tracks, width=self.signal_width, binsize=size,
                                 sequence=False, vars={}).y
            assert y is not None
            return y

        y = _numpy.full((len(loci), len(tracks), n), _numpy.nan, dtype=_numpy.float32)
        for lo, hi in _numpy.unique(_numpy.column_stack((left, right)), axis=0):
            if hi <= lo:
                continue
            rows = _numpy.flatnonzero((left == lo) & (right == hi))
            iv = loci.iloc[rows][["chrom"]].copy()
            iv["start"] = start[rows] + lo * size
            iv["end"] = start[rows] + hi * size
            w = gextract_windows(iv, tracks, width=int(hi - lo) * size, binsize=size,
                                 sequence=False, vars={})
            assert w.y is not None
            y[rows, :, lo:hi] = w.y
        minus = _minus_strand(loci)
        y[minus] = y[minus, :, ::-1]
        return y

    def _contact_maps(self, loci: _pandas.DataFrame, lengths: _numpy.ndarray,
                      shifts: _numpy.ndarray) -> _numpy.ndarray:
        """The contact map of each window, ``(len(loci), n, n)``: the n bins of the contacts from
        the start of the window without its shift (on their grid) moved by the shift rounded to
        whole bins, half a bin towards no move. A cell the band does not hold, or of a bin not
        whole in the chromosome, is NaN, and a window of strand -1 has its map reversed."""
        cd = self._contact_dir
        assert cd is not None
        size = cd.bin_size
        n = self.width // size
        w = min(n, cd.band)
        moved = _numpy.abs(shifts) // size + (2 * (_numpy.abs(shifts) % size) > size)
        first = (loci["start"].to_numpy() - shifts) // size + _numpy.sign(shifts) * moved
        whole = lengths // size     # the bins the chromosome covers whole
        chroms = loci["chrom"].to_numpy()
        band = _numpy.full((len(loci), n, w), _numpy.nan, dtype=_numpy.float32)
        valid = _numpy.zeros((len(loci), 2), dtype=_numpy.int64)    # the window's bins in the chromosome
        for chrom in _pandas.unique(chroms):
            arr = self._contact_array(str(chrom))
            for row in _numpy.flatnonzero(chroms == chrom):
                f = int(first[row])
                lo, hi = max(0, -f), min(n, int(min(whole[row], arr.shape[0])) - f)
                if hi > lo:
                    band[row, lo:hi] = arr[f + lo:f + hi, :w]
                    valid[row] = lo, hi
        # cell (a, a + d) of the window is band[a, d], and so is cell (a + d, a); the diagonal d of
        # an n x n map is every (n + 1)-th value of the flat map from d (from d * n below the diagonal)
        maps = _numpy.full((len(loci), n, n), _numpy.nan, dtype=_numpy.float32)
        flat = maps.reshape(len(loci), n * n)
        for d in range(w):
            flat[:, d::n + 1][:, :n - d] = band[:, :n - d, d]
            flat[:, d * n::n + 1][:, :n - d] = band[:, :n - d, d]
        for k, (lo, hi) in enumerate(valid.tolist()):
            maps[k, :lo] = maps[k, hi:] = _numpy.nan
            maps[k, :, :lo] = maps[k, :, hi:] = _numpy.nan
        minus = _minus_strand(loci)
        maps[minus] = maps[minus, ::-1, ::-1]
        return maps

    def _extract(self, loci: _pandas.DataFrame, lengths: _numpy.ndarray,
                 shifts: _numpy.ndarray) -> tuple[_numpy.ndarray, _Signals]:
        y: _Signals
        with gwith_config(multitasking=False, progress=False):
            if self.targets is not None or self.pad or shifts.any() or len(self._groups) > 1:
                x, y = (gseq_onehot(loci, pad=self.pad, seq=self.seq),
                        self._signals(loci, lengths, shifts))
            else:
                w = gextract_windows(
                    loci, self.tracks, width=self.width, binsize=self._grid,
                    signal_width=self.signal_width if self.tracks is not None else None, vars={},
                    seq=self.seq,
                )
                if len(w.intervals) != len(loci):
                    raise RuntimeError("gextract_windows dropped windows of the dataset")
                assert w.x is not None
                x, y = w.x, ({self._groups[0][0]: w.y} if isinstance(self.binsize, dict) and w.y is not None
                             else w.y)
        if y is not None and any(perm is not None for perm in self._perms.values()):
            minus = _minus_strand(loci)
            if minus.any():
                for size, array in self._arrays(y):
                    perm = self._perms[size]
                    if perm is not None:
                        array[minus] = array[minus][:, perm]
        return x, y

    def _arrays(self, y: _Signals) -> list[tuple[int, _numpy.ndarray]]:
        """The signals of a batch as (bin size, array), whether one array or one per bin size."""
        if y is None:
            return []
        return list(y.items()) if isinstance(y, dict) else [(self._groups[0][0], y)]

    def _indices(self, indices: Any) -> _numpy.ndarray:
        """*indices* as the sample numbers of an epoch, checked."""
        arr = _numpy.asarray(indices)
        if arr.ndim == 0:
            arr = arr.reshape(1)
        if arr.ndim != 1:
            raise ValueError("indices must be a sample index or a sequence of them")
        if arr.dtype.kind not in "iuf" or (arr.dtype.kind == "f" and (arr != _numpy.round(arr)).any()):
            raise ValueError("indices must be whole numbers")
        out = arr.astype(_numpy.int64)
        bad = out[(out < 0) | (out >= self._n)]
        if len(bad):
            raise ValueError(f"sample index {int(bad[0])} is outside the {self._n} windows of an epoch "
                             "(they are counted from 0, over all the ranks)")
        return out

    def windows(self, indices: Any, *, epoch: int | None = None) -> _pandas.DataFrame:
        """The windows this dataset reads for the samples *indices* of an epoch.

        A sample index numbers the windows of an epoch, from 0 to the number
        of windows - 1, before any shuffling and over all the ranks, as the
        crops and augmentation are drawn from it (see :meth:`set_epoch`). The
        rows are returned in the order the indexes were given, and
        :meth:`read` reads exactly these windows.

        Parameters
        ----------
        indices : int or sequence of int
            The samples, each from 0 to :attr:`n_windows` - 1.
        epoch : int, optional
            The epoch whose draws to give. Default: the current epoch
            (:meth:`set_epoch`), which this argument does not change.

        Returns
        -------
        DataFrame
            One row per index, with ``chrom``, ``start`` and ``end`` of the
            sequence window (the shift included), ``strand`` where the
            dataset has one, ``signal_start`` and ``signal_end`` with tracks,
            the other columns of the intervals, ``index`` (the 0-based row of
            the input), ``set`` for a dict of intervals, and the draws of
            this epoch: ``shift``, the shift of the sequence window, and
            ``flip``, whether *reverse_complement* flipped the window
            (``strand`` already gives the orientation that is read).

        See Also
        --------
        read : Read these windows, or any sample indexes.

        Examples
        --------
        >>> import pymisha as pm
        >>> from pymisha import ml
        >>> _ = pm.gdb_init_examples()
        >>> tiles = pm.gsample_tiles(2000, chroms=["chr1"])
        >>> ds = ml.WindowDataset(tiles, {"dense": "dense_track"}, width=2000, binsize=50,
        ...                       shift_max=50, reverse_complement=True)
        >>> w = ds.windows([0, 1])
        >>> list(w.columns)
        ['chrom', 'start', 'end', 'signal_start', 'signal_end', 'index', 'strand', 'shift', 'flip']
        """
        if epoch is not None:
            epoch = _whole(epoch, "epoch", 0)
        meta, _, _, shifts, flips = self._draw(self._indices(indices), epoch)
        return meta.assign(shift=shifts, flip=flips)

    def _check_windows(self, windows: _pandas.DataFrame) -> _pandas.DataFrame:
        """A table of windows given to :meth:`read`, checked against the dataset's geometry."""
        loci = _load_1d(windows, "windows").reset_index(drop=True)
        starts, ends = _whole_coords(loci)
        wrong = _numpy.flatnonzero(ends - starts != self.width)
        if len(wrong):
            i = int(wrong[0])
            raise ValueError(f"the window in row {i} is {int(ends[i] - starts[i])} bp long; every window "
                             f"must be the dataset's width ({self.width} bp)")
        shifts = _numpy.zeros(len(loci), dtype=_numpy.int64)
        if "shift" in loci.columns:
            values = _pandas.to_numeric(loci["shift"], errors="coerce").to_numpy(dtype=_numpy.float64)
            if not _numpy.isfinite(values).all() or (values != _numpy.round(values)).any():
                raise ValueError("the shift column of windows must hold whole numbers")
            shifts = values.astype(_numpy.int64)
        if self.tracks is not None:
            missing = [c for c in ("signal_start", "signal_end") if c not in loci.columns]
            if missing:
                raise ValueError(f"windows must have {' and '.join(missing)}: this dataset reads tracks, "
                                 "so every window needs its signal window (ds.windows gives it)")
            sig = loci[["signal_start", "signal_end"]].rename(
                columns={"signal_start": "start", "signal_end": "end"})
            sig_start, sig_end = _whole_coords(sig)
            wrong = _numpy.flatnonzero(sig_end - sig_start != self.signal_width)
            if len(wrong):
                i = int(wrong[0])
                raise ValueError(f"the signal window in row {i} is {int(sig_end[i] - sig_start[i])} bp long; "
                                 f"every one must be the dataset's signal_width ({self.signal_width} bp)")
            want = starts - shifts + self.width // 2 - self.signal_width // 2
            wrong = _numpy.flatnonzero(sig_start != want)
            if len(wrong):
                i = int(wrong[0])
                raise ValueError(f"the signal window in row {i} starts at {int(sig_start[i])}, but this "
                                 f"dataset centres it on the sequence window: signal_start must be "
                                 f"{int(want[i])} (start - shift + width // 2 - signal_width // 2)")
        self._check_bins(loci, starts - shifts, shifts)
        return loci

    def _check_bins(self, loci: _pandas.DataFrame, starts: _numpy.ndarray, shifts: _numpy.ndarray) -> None:
        """Refuse a table of windows (:meth:`read`) that the targets or the contacts cannot be read
        for: a chromosome they do not hold, or a window that does not start on their bins, whose
        values would be those of other positions. *starts* are the starts of the sequence windows
        without their *shifts*, which move the signal window of the *shift_tracks*."""
        held: list[tuple[str, str, dict[str, str], int, _numpy.ndarray, str]] = [
            ("targets", self._target_dirs[size].path, self._target_dirs[size].chroms, size,
             loci["signal_start"].to_numpy(dtype=_numpy.int64), "signal window")
            for size, _, _ in self._groups if self._target_dirs]
        if self._contact_dir is not None:
            cd = self._contact_dir
            held.append(("contacts", cd.path, cd.chroms, cd.bin_size, starts, "sequence window"))
        chroms = loci["chrom"].astype(str)
        for what, path, names, size, at, window in held:
            missing = [c for c in chroms.unique() if c not in names]
            if missing:
                raise ValueError(f"The {what} at {path} have no array for {', '.join(missing)}, which windows names")
            off = _numpy.flatnonzero(at % size)
            if len(off):
                i = int(off[0])
                raise ValueError(f"the {window} in row {i} starts at {int(at[i])} (without its shift), which is not "
                                 f"on the {size} bp bins of the {what} this dataset reads; give the windows of a "
                                 f"dataset made with the same {what}")
        if not self._target_dirs:
            return
        for size, _, follows in self._groups:
            off = _numpy.flatnonzero(shifts % size)
            if follows and len(off):
                i = int(off[0])
                raise ValueError(f"the shift in row {i} is {int(shifts[i])} bp, but the tracks of shift_tracks are "
                                 f"read from targets with bins of {size} bp, which hold only the bins of the grid: "
                                 "give shifts of whole bins, or read those tracks at bin size 1")

    def _check_on_chrom(self, loci: _pandas.DataFrame, lengths: _numpy.ndarray) -> None:
        """Refuse, naming the row, a window of :meth:`read` whose sequence or signal window runs past
        either end of its chromosome, which only a dataset with *pad* reads."""
        lo = loci["start"].to_numpy(dtype=_numpy.int64)
        hi = loci["end"].to_numpy(dtype=_numpy.int64)
        if self.tracks is not None:
            sig = loci["signal_start"].to_numpy(dtype=_numpy.int64)
            lo, hi = _numpy.minimum(lo, sig), _numpy.maximum(hi, sig + self.signal_width)
        off = _numpy.flatnonzero((lo < 0) | (hi > lengths))
        if len(off):
            i = int(off[0])
            raise ValueError(f"read: the window in row {i} ({loci['chrom'].iloc[i]}:{int(lo[i])}-{int(hi[i])}) "
                             f"runs past the end of its chromosome ({int(lengths[i])} bp); only a dataset "
                             "with pad=True reads such windows")

    def _empty(self) -> _Batch:
        """What :meth:`read` returns for no windows."""
        x = _numpy.empty((0, 4, self.width), dtype=_numpy.uint8)
        y: _Signals = None
        if self.tracks is not None:
            arrays = {size: _numpy.empty((0, len(tracks), self.signal_width // size), dtype=_numpy.float32)
                      for size, tracks, _ in self._groups}
            y = arrays if isinstance(self.binsize, dict) else arrays[self._groups[0][0]]
        meta = self.windows(_numpy.zeros(0, dtype=_numpy.int64))
        if self._contact_dir is None:
            return x, y, meta
        n = self.width // self._contact_dir.bin_size
        return x, y, meta, _numpy.empty((0, n, n), dtype=_numpy.float32)

    def read(self, windows: Any, *, epoch: int | None = None) -> _Batch:
        """Read any samples of the dataset, or any windows of another one.

        ``ds.read(indices)`` reads the samples *indices* of the current epoch,
        or of *epoch* (:meth:`windows`), in the order given and however many
        there are;
        ``ds.read(ds.windows(indices))`` reads the same windows, and a table
        of windows from another dataset of the same geometry reads those,
        with this dataset's tracks, sequence and contacts. The crop, shift and
        flip are the ones the table holds, so nothing is drawn again.

        ``ds[i]`` returns the same ``x``, ``y`` and contact maps as
        ``ds.read`` of the sample indexes of batch ``i``; its ``meta`` is that
        of ``read`` without the ``shift`` and ``flip`` columns.

        Parameters
        ----------
        windows : sequence of int or DataFrame
            Sample indexes of the current epoch, or a table of windows as
            :meth:`windows` returns: ``chrom``, ``start``, ``end``, with
            ``signal_start`` and ``signal_end`` when the dataset reads
            tracks, ``strand`` for the orientation to read, and ``shift``,
            which moves the window of the *shift_tracks* with the sequence.
            Every window must be *width* long and its signal window
            *signal_width* long, centred on it as this dataset centres it,
            and, without *pad*, every window must lie within its chromosome.
            With *targets* or *contacts*, its chromosomes must be in them,
            and every window, before its shift, must start on their bins, as
            the windows of a dataset made with them do. *shift_tracks* read
            from *targets* take only shifts of whole bins.
        epoch : int, optional
            With sample indexes, the epoch whose draws to read. Default: the
            current epoch, which this argument does not change. A table
            holds its draws, so it takes no epoch.

        Returns
        -------
        tuple
            ``(x, y, meta)`` as one batch of :class:`WindowDataset`: ``x``
            the one-hot sequences ``(N, 4, width)``, ``y`` the signals (None
            without tracks, a dict of one array per bin size when *binsize*
            names the tracks) and ``meta`` the windows read. With *contacts*,
            ``(x, y, meta, contacts)``: the contact maps of the windows are
            the fourth item, as in ``ds[i]``.

        See Also
        --------
        windows : The windows of given samples, without reading them.

        Examples
        --------
        >>> import numpy as np
        >>> import pymisha as pm
        >>> from pymisha import ml
        >>> _ = pm.gdb_init_examples()
        >>> tiles = pm.gsample_tiles(2000, chroms=["chr1"])
        >>> ds = ml.WindowDataset(tiles, {"dense": "dense_track"}, width=2000, binsize=50,
        ...                       batch_size=32)
        >>> x, y, meta = ds.read([3, 0, 1])
        >>> x.shape, y.shape, meta["index"].tolist()
        ((3, 4, 2000), (3, 1, 40), [3, 0, 1])
        >>> bx, by, _ = ds[0]
        >>> np.array_equal(x[1], bx[0]) and np.array_equal(y[1], by[0])
        True
        """
        self._check_db()
        table = isinstance(windows, (_pandas.DataFrame, str))
        if table and epoch is not None:
            raise ValueError("read: epoch is for sample indexes; a table of windows holds its own draws")
        loci = self._check_windows(windows) if table else self.windows(windows, epoch=epoch)
        if not len(loci):
            return self._empty()
        names, codes = _chrom_codes(loci["chrom"])
        lengths = _chrom_sizes(names)[codes]
        shifts = (_pandas.to_numeric(loci["shift"]).to_numpy(dtype=_numpy.int64) if "shift" in loci.columns
                  else _numpy.zeros(len(loci), dtype=_numpy.int64))
        if not self.pad:
            self._check_on_chrom(loci, lengths)
        key = loci["signal_start" if self.tracks is not None else "start"].to_numpy(dtype=_numpy.int64)
        order = _numpy.lexsort((key, codes))
        x, y = self._extract(loci.iloc[order], lengths[order], shifts[order])
        back = _numpy.empty(len(loci), dtype=_numpy.int64)
        back[order] = _numpy.arange(len(loci))
        if self._contact_dir is None:
            return x[back], _select(y, back), loci
        maps = self._contact_maps(loci.iloc[order], lengths[order], shifts[order])
        return x[back], _select(y, back), loci, maps[back]

    def __getitem__(self, i: int) -> _Batch:
        db_generation = _shared._DB_GEN
        reads_tracks = self.tracks is not None and self.targets is None
        track_generations = (_shared._VTRACK_GEN, _shared._TRACK_GEN) if reads_tracks else (0, 0)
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
            windows, order, lengths, shifts = self._plan(rows)
            x, y = self._extract(windows.iloc[order], lengths, shifts)
            maps = None if self._contact_dir is None else self._contact_maps(windows.iloc[order], lengths, shifts)
            back = _numpy.empty(len(rows), dtype=_numpy.int64)
            back[order] = _numpy.arange(len(rows))
            self._check_db()
            if db_generation != _shared._DB_GEN:
                raise RuntimeError("The database changed while reading a WindowDataset batch. Retry the read.")
            if reads_tracks and track_generations != (_shared._VTRACK_GEN, _shared._TRACK_GEN):
                raise RuntimeError("Tracks changed while reading a WindowDataset batch. Retry the read.")
            batches = []
            for k in range(last - first):
                sel = back[k * b:(k + 1) * b]
                meta = windows.iloc[k * b:(k + 1) * b].reset_index(drop=True)
                batches.append((x[sel], _select(y, sel), meta) + (() if maps is None else (maps[sel],)))
            self._cache = (key, batches)
        # In-place augmentation must not mutate a prefetched batch.
        batch: tuple[Any, ...] = self._cache[1][i - key[1] * self.prefetch]
        bx, by, metadata = batch[:3]
        if len(batch) == 4:
            return bx.copy(), _copy(by), metadata.copy(), batch[3].copy()
        return bx.copy(), _copy(by), metadata.copy()

    def __iter__(self):
        return (self[i] for i in range(len(self)))


# --------------------------------------------------------------------------- torch


def _worker_init(worker_id: int = 0) -> None:
    """Set up a worker process: pymisha's own processes and its progress bar are turned off."""
    CONFIG["multitasking"] = False
    CONFIG["progress"] = False


def _touch_tracks(ds: WindowDataset) -> None:
    """Read one window of every track, so that the database is open and the track directories
    are known before worker processes are forked. With targets, the arrays are mapped instead,
    so that the forked workers inherit the mappings."""
    ds._check_db()
    if ds.contacts is not None:
        for chrom in _pandas.unique(ds.intervals["chrom"].to_numpy()):
            ds._contact_array(str(chrom))
    if ds.tracks is None:
        return
    if ds.targets is not None:
        for size in ds._target_dirs:
            for chrom in _pandas.unique(ds.intervals["chrom"].to_numpy()):
                ds._array(size, str(chrom))
        return
    loc = _pandas.DataFrame({"chrom": [ds.intervals["chrom"].iloc[0]], "start": ds._mids[:1], "end": ds._mids[:1] + 1})
    with gwith_config(multitasking=False, progress=False):
        for size, tracks, _ in ds._groups:
            for expr in tracks.values():
                gextract_windows(loc, [expr], width=ds.signal_width, binsize=size, sequence=False, vars={})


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
    ``y`` as tensors (``y`` a dict of tensors when the dataset's *binsize*
    names the tracks) and ``meta`` the DataFrame of the batch, and with the
    dataset's *contacts* a fourth item, the maps as a tensor. Worker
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
