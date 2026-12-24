"""Centered contact maps from cis POINTS tracks."""

from __future__ import annotations

import numbers
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from ._shared import _check_memory, _check_result_size, _checked_int64, _checkroot, _pymisha
from .intervals import _normalize_chroms, gintervals_all, gintervals_load


def _group(names: str | Sequence[str]) -> list[str]:
    if isinstance(names, str):
        names = [names]
    if not isinstance(names, Sequence) or not names or any(
        not isinstance(t, str) or not t or "\0" in t for t in names
    ):
        raise ValueError("gpileup needs a nonempty track name or sequence of track names")
    return list(names)


def _init_worker(root, user):
    from .db import gdb_init

    gdb_init(root, user)


def _chromosome(args):
    groups, chrom, center, binsize, radius, upper, pooled = args
    ids = np.full(len(center), _pymisha.pm_chrom_ids([chrom])[0], dtype=np.int64)
    return _pymisha.pm_pileup(groups, ids, center, binsize, radius, upper, pooled)


def gpileup(
    tracks: str | Sequence[str] | Mapping[str, str | Sequence[str]],
    anchors: pd.DataFrame | str,
    binsize: int = 5000,
    radius: int = 150000,
    *,
    triangle: str = "upper",
    reduce: str = "none",
    workers: int = 1,
) -> np.ndarray:
    """Sum cis contact weights on a grid centered on each anchor.

    Each point contributes its stored value to the cell containing its two
    coordinates, as in a ``weighted.sum`` virtual track. Empty cells, absent
    chromosome pairs and NaN weights contribute zero. Each anchor receives
    all points in its window, even for duplicated or overlapping anchors.
    The calculation reads the POINTS tracks in genomic strips, without
    materializing one rectangle per anchor and cell.

    Parameters
    ----------
    tracks : str, sequence of str or mapping
        Physical 2D POINTS track names in output order. To pool replicates,
        give a mapping of group names to track names or lists of names.
        Groups follow insertion order and weights are summed within a group.
    anchors : DataFrame or str
        1D intervals or the name of an interval set. Each center is
        ``start + (end - start) // 2``. With just chrom and start columns,
        start is the center. Strand is ignored.
    binsize : int, default 5000
        Width in bp. The central bin starts at ``center - binsize // 2``.
    radius : int, default 150000
        Distance between the center and the outermost bin centers in bp.
        Must be a nonnegative multiple of binsize. The grid has
        ``n = 2 * (radius // binsize) + 1`` bins per axis. Bins remain on
        this grid at chromosome ends, with no contacts outside the genome.
    triangle : {"upper", "full"}, default "upper"
        Keep cells i <= j or all cells, respectively. No mirroring.
        Both point orientations count inside a diagonal cell.
    reduce : {"none", "sum"}, default "none"
        Keep individual anchors or accumulate the sum across anchors
        directly in memory.
    workers : int, default 1
        Maximum number of simultaneous chromosome readers. With multiple
        chromosomes and workers, processes start with spawn. In scripts,
        call under an ``if __name__ == "__main__":`` guard. Each reader
        needs access to the database and its own memory for one chromosome.

    Returns
    -------
    numpy.ndarray
        Float64 array of shape (anchors, cells, tracks) in input order,
        or (cells, tracks) for ``reduce="sum"``. The final axis is retained
        even for one track. Upper cells follow ``numpy.triu_indices(n)``.
        Full cells follow row-major order, first genomic axis outermost.
        The default upper triangle has 1,891 cells.

    Examples
    --------
    >>> import pymisha as pm
    >>> anchors = pm.gintervals("chr1", [200000, 250000], [200001, 250001])  # doctest: +SKIP
    >>> pm.gpileup({"obs": ["rep1", "rep2"], "control": "shuffle"}, anchors).shape  # doctest: +SKIP
    (2, 1891, 2)
    """
    _checkroot()
    if isinstance(workers, bool) or not isinstance(workers, numbers.Integral) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if isinstance(tracks, Mapping):
        if not tracks:
            raise ValueError("gpileup needs at least one track group")
        groups = [_group(v) for v in tracks.values()]
    else:
        groups = [[t] for t in _group(tracks)]
    if triangle not in ("upper", "full"):
        raise ValueError("triangle must be 'upper' or 'full'")
    if reduce not in ("none", "sum"):
        raise ValueError("reduce must be 'none' or 'sum'")
    for name, value in (("binsize", binsize), ("radius", radius)):
        if isinstance(value, bool) or not isinstance(value, numbers.Integral) or not 0 <= int(value) < 2**61:
            raise ValueError(f"{name} must be a nonnegative integer smaller than 2**61")
    binsize, radius = int(binsize), int(radius)
    if not binsize or radius % binsize:
        raise ValueError("binsize must be positive and radius must be a multiple of binsize")
    if isinstance(anchors, str):
        anchors = gintervals_load(anchors)
    if not isinstance(anchors, pd.DataFrame) or not {"chrom", "start"} <= set(anchors.columns):
        raise ValueError("anchors must be 1D intervals with chrom and start")
    if anchors["chrom"].isna().any():
        raise ValueError("anchors contain a missing chromosome")
    codes, names = pd.factorize(anchors["chrom"].astype(str))
    canonical = _normalize_chroms(names.tolist()) if len(names) else []
    ids = np.asarray(_pymisha.pm_chrom_ids(canonical) if canonical else [], dtype=np.int64)[codes]
    sizes = gintervals_all().set_index("chrom")["end"].loc[canonical].to_numpy(dtype=np.int64)[codes]
    center = _checked_int64(anchors["start"], "anchor starts")
    if (center < 0).any() or (center >= sizes).any():
        raise ValueError("anchor start must be inside its chromosome")
    if "end" in anchors:
        end = _checked_int64(anchors["end"], "anchor ends")
        if (end <= center).any() or (end > sizes).any():
            raise ValueError("anchor intervals must have positive length and lie inside their chromosome")
        center = center + (end - center) // 2
    side = 2 * (radius // binsize) + 1
    upper = triangle == "upper"
    cells = side * (side + 1) // 2 if upper else side * side
    _check_result_size(cells * (1 if reduce == "sum" else len(center)), "gpileup", "cells")
    _check_memory("gpileup", cells * (1 if reduce == "sum" else len(center)) * len(groups), 16, "cells", False)
    if workers > 1 and len(canonical) > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor, wait

        from . import _shared

        pooled = reduce == "sum"
        shape = (cells, len(groups)) if pooled else (len(center), cells, len(groups))
        output = np.zeros(shape, dtype=np.float64)
        indices = [np.flatnonzero(codes == i) for i in range(len(canonical))]
        pool = ProcessPoolExecutor(max_workers=min(int(workers), len(indices)),
                                   mp_context=multiprocessing.get_context("spawn"),
                                   initializer=_init_worker, initargs=(_shared._GROOT, _shared._UROOT))
        try:
            with _shared._sigint_deferred():    # the processes start here
                futures = [pool.submit(_chromosome, (groups, name, center[idx], binsize, radius, upper, pooled))
                           for name, idx in zip(canonical, indices, strict=True)]
            for idx in indices:     # in genome order: the sums are the same at every call
                future = futures.pop(0)
                while not wait([future], _shared._FORKED_WAIT).done:
                    pass
                if pooled:
                    output += future.result()
                else:
                    output[idx] = future.result()
        except BaseException:       # an error or Ctrl-C: the chromosomes being read are not waited for
            for proc in list((pool._processes or {}).values()):
                proc.terminate()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        return output
    result: np.ndarray = _pymisha.pm_pileup(groups, ids, center, binsize, radius, upper, reduce == "sum")
    return result
