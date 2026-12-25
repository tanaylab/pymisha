"""Per-group ATAC cut-site tracks from a 10x-style fragments file."""

from __future__ import annotations

import csv
import gzip
import io
import math
import os
import re
import warnings
from collections.abc import Iterator
from itertools import pairwise
from typing import Any

import numpy as np
import pandas as pd

from ._log import user_stacklevel
from ._shared import _check_bgzf_end, _checkroot, _import_chrom_lines, _pymisha
from .intervals import gintervals_all
from .tracks import _writer_binsize, gtrack_writer

_BLOCK_BYTES = 32 << 20


def _fragment_blocks(path: str) -> Iterator[bytes]:
    """The file in blocks of whole lines, decompressed, without ``#`` lines."""
    with open(path, "rb") as probe:
        gzipped = probe.read(2) == b"\x1f\x8b"   # gzip and bgzip, whatever the extension
    if gzipped:
        _check_bgzf_end(path)
    carry = b""
    with (gzip.open(path, "rb") if gzipped else open(path, "rb")) as fh:
        while True:
            data = fh.read(_BLOCK_BYTES)
            block = carry + data
            if data:
                cut = block.rfind(b"\n") + 1
                block, carry = block[:cut], block[cut:]
            if block.startswith(b"#") or b"\n#" in block:
                block = b"\n".join(ln for ln in block.split(b"\n") if not ln.startswith(b"#"))
            if block.strip():
                yield block
            if not data:
                return


def _cell_groups(cells: Any) -> tuple[pd.Index, np.ndarray, list[str], list[str]]:
    """Barcodes, the group number of each, and the groups' track labels and given names."""
    if isinstance(cells, pd.DataFrame):
        if cells.shape[1] != 2:
            raise ValueError("cells must have two columns: barcode and group")
        groups = pd.Series(cells.iloc[:, 1].to_numpy(), index=cells.iloc[:, 0].to_numpy())
    else:
        groups = pd.Series(cells, dtype=object)
    groups = groups[groups.notna()].astype(str)
    groups = groups[groups != ""]
    groups.index = groups.index.astype(str)
    if groups.empty:
        raise ValueError("cells has no barcode with a group")
    if groups.index.has_duplicates:
        raise ValueError(f"barcode given more than once in cells: {groups.index[groups.index.duplicated()][0]}")
    # as the lab recipe: a label must be usable as a track name component
    labels = groups.map(lambda g: re.sub(r"[^a-z0-9]+", "_", g.lower()).strip("_"))
    if (labels == "").any():
        raise ValueError(f"group has no letter or digit to name a track by: {groups[labels == ''].iloc[0]!r}")
    given = groups.groupby(labels.to_numpy()).unique()
    clash = given[given.map(len) > 1]
    if len(clash):
        raise ValueError(f"groups {', '.join(map(repr, clash.iloc[0]))} would share the track label {clash.index[0]!r}")
    uniq, codes = np.unique(labels.to_numpy().astype(str), return_inverse=True)
    return pd.Index(groups.index), codes, [str(u) for u in uniq], [str(given[u][0]) for u in uniq]


_SIGNALS = {"cutsite": "ATAC cut sites", "fragment": "ATAC fragment", "midpoint": "ATAC fragment midpoints"}


def _length_classes(breaks: Any) -> tuple[list[int], list[str]]:
    """The checked breaks and the label of each class of fragment length."""
    if breaks is None:
        return [], [""]
    ok = isinstance(breaks, (list, tuple, np.ndarray)) and len(breaks) > 0 and all(
        isinstance(b, (int, np.integer)) and not isinstance(b, bool) for b in breaks)
    if not ok:
        raise ValueError(f"length_breaks must be a list of integers, got {breaks!r}")
    breaks = [int(b) for b in breaks]
    if breaks[0] <= 0 or any(a >= b for a, b in pairwise(breaks)):
        raise ValueError(f"length_breaks must be positive and increasing, got {breaks}")
    middle = [f"{a}_{b}" for a, b in pairwise(breaks)]
    return breaks, [f"lt{breaks[0]}", *middle, f"ge{breaks[-1]}"]


def gtrack_import_fragments(
    prefix: str,
    file: str,
    cells: Any,
    binsize: int = 20,
    description: str | None = None,
    pooled: bool = True,
    suffix: str | None = None,
    overwrite: bool = False,
    signal: str = "cutsite",
    fragment_value: str | None = None,
    length_breaks: list[int] | None = None,
) -> dict[str, Any]:
    """
    Create Dense ATAC tracks per group of cells from a fragments file.

    Reads a 10x-style fragments file once and makes, for every group of cells, a
    track of the Tn5 cut sites in each bin (both ends of every fragment of a cell of
    the group), of the fragments themselves, or of their midpoints (*signal*). With
    *length_breaks* each group gets one track per class of fragment length. The
    tracks are named ``<prefix>.<group><suffix>``, or
    ``<prefix>.<group><suffix>_<class>`` with length classes. Publication starts
    after import, and a failure rolls back the tracks written by the import.

    Parameters
    ----------
    prefix : str
        Track name prefix, e.g. ``"atac.pbmc"``.
    file : str
        Fragments file: tab-delimited ``chrom, start, end, barcode`` (further columns
        are ignored), plain, gzipped or bgzipped; lines starting with ``#`` are
        skipped. Each fragment must have ``start < end``. The file must be sorted
        by chromosome (any order of chromosomes, any order
        inside one); no index is needed.
    cells : pandas.DataFrame, dict or pandas.Series
        The group of each cell: a DataFrame whose first column is the barcode and
        second the group, or a dict or Series of barcode -> group. Barcodes are
        spelled as in the file (10x writes ``AAACAGCCAAACAACA-1``). Cells with a
        missing or empty group are left out.
    binsize : int, default 20
        Bin size of the tracks in base pairs.
    description : str, optional
        Description of the tracks. By default it names the signal, the group, the
        length class and the file.
    pooled : bool, default True
        Also create ``<prefix>.pooled<suffix>`` (one per length class), the sum of
        the group tracks.
    suffix : str, optional
        End of every track name, before the length class. By default ``"_cutsite"``,
        ``"_fragment"`` or ``"_midpoint"``, after *signal*.
    overwrite : bool, default False
        Replace tracks that exist.
    signal : {"cutsite", "fragment", "midpoint"}, default "cutsite"
        What a track counts (see Notes).
    fragment_value : {"coverage", "count"}, optional
        With ``signal="fragment"``: ``"coverage"`` (the default) or ``"count"`` (see
        Notes). Setting it with another signal is an error.
    length_breaks : list of int, optional
        Increasing positive fragment lengths that cut the length ``end - start``
        into classes: ``[120, 150, 250]`` gives ``[0, 120)``, ``[120, 150)``,
        ``[150, 250)`` and ``[250, inf)``, labelled ``lt120``, ``120_150``,
        ``150_250`` and ``ge250`` in the track names. By default the fragments are
        not split by length.

    Returns
    -------
    dict
        ``fragments`` (lines read), ``used``, ``skipped_barcode`` (barcode not in
        *cells*), ``skipped_chrom`` (chromosome not in the database, whatever the
        barcode), ``skipped_chroms`` (their names), ``cut_sites_dropped`` (cut sites
        outside the chromosome, whatever *signal*) and ``groups``, a DataFrame with
        one row per track: ``group``, ``track``, ``length_class`` (with
        *length_breaks* only), ``n_cells``, ``cells_found`` (cells with a fragment in
        the file), ``n_fragments`` and ``n_cut_sites`` (of the fragments of the
        track's length class).

    Raises
    ------
    ValueError
        If the file is not sorted by chromosome, no fragment could be used, a line
        cannot be parsed, a barcode is given twice, two groups get the same track
        label, an argument is not valid, or a track exists and *overwrite* is False.

    See Also
    --------
    gtrack_import_mappedseq : One coverage track from a whole fragments file.
    gtrack_writer : Create Dense tracks one chromosome at a time.

    Notes
    -----
    A fragment ``start, end`` has its cut sites at ``start - 1`` and ``end - 1``
    (0-based), as in the lab's mcATAC recipe (``mcc_to_marginal_track`` with
    ``window_size = NULL, normalize = FALSE``). Cut sites are not shifted further
    (cellranger and chromap already applied the Tn5 shift), the duplicate count in
    column 5 is not used, and the values are not normalized: divide by the
    ``n_cut_sites`` or ``n_fragments`` attribute of a track to compare groups. Bins
    without a fragment are 0.

    - ``signal="cutsite"``: a bin holds the number of cut sites in it.
    - ``signal="midpoint"``: a bin holds the number of fragment midpoints in it, the
      midpoint being ``floor((start - 1 + end - 1) / 2)``, halfway between the cut
      sites.
    - ``signal="fragment"``: the fragment covers ``[start - 1, end)``, from one cut
      site to the other. With ``fragment_value="coverage"`` a bin holds the mean
      number of fragments covering its bases, as
      ``gtrack_import_mappedseq(paired=True)``: the last, partial bin of a
      chromosome is also divided by *binsize*. With ``fragment_value="count"`` a bin
      holds the number of fragments that overlap it by at least 1 bp.

    Cut sites and midpoints outside the chromosome are dropped and fragments are cut
    at its ends. The length class of a fragment comes from ``end - start``; the cut
    sites of a class are both ends of its fragments.

    Group names are lowercased and every run of other characters than letters and
    digits becomes ``_`` to make the track name; the name as given is kept in the
    ``group`` attribute. Each track also gets the attributes ``n_cells``,
    ``n_fragments``, ``n_cut_sites`` and ``signal_type`` (``atac_cutsite``,
    ``atac_fragment`` or ``atac_midpoint``); with *length_breaks* also
    ``min_length`` and ``max_length``, the shortest and longest fragment length of
    the class (no ``max_length`` for the last class).

    Memory grows with the number of fragments on one chromosome (8 bytes per cut
    site, midpoint or fragment end) and with the number of bins of one chromosome,
    not with the number of groups or length classes: the tracks are computed and
    written one at a time.

    Examples
    --------
    >>> import os, tempfile
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> path = os.path.join(tempfile.mkdtemp(), "fragments.tsv")
    >>> with open(path, "w") as f:
    ...     _ = f.write("chr1\\t101\\t301\\tAAAC-1\\t1\\nchr1\\t121\\t501\\tGGGT-1\\t2\\n")
    >>> res = pm.gtrack_import_fragments("frag", path, {"AAAC-1": "T cell", "GGGT-1": "B"})
    >>> res["groups"][["group", "track", "n_cut_sites"]]
        group                track  n_cut_sites
    0       B       frag.b_cutsite            2
    1  T cell  frag.t_cell_cutsite            2
    2  pooled  frag.pooled_cutsite            4
    >>> pm.gtrack_attr_get("frag.t_cell_cutsite", "n_cut_sites")
    '2'
    >>> res = pm.gtrack_import_fragments("frag", path, {"AAAC-1": "T cell", "GGGT-1": "B"},
    ...                                  signal="fragment", length_breaks=[300], pooled=False)
    >>> res["groups"][["track", "length_class", "n_fragments"]]
                         track length_class  n_fragments
    0       frag.b_fragment_lt300        lt300            0
    1       frag.b_fragment_ge300        ge300            1
    2  frag.t_cell_fragment_lt300        lt300            1
    3  frag.t_cell_fragment_ge300        ge300            0
    >>> for track in pm.gtrack_ls("^frag[.]"):
    ...     pm.gtrack_rm(track, force=True)
    """
    _checkroot()
    if not isinstance(signal, str) or signal not in _SIGNALS:
        raise ValueError(f"signal must be one of {', '.join(map(repr, _SIGNALS))}, got {signal!r}")
    if signal != "fragment" and fragment_value is not None:
        raise ValueError(f"fragment_value is used only with signal='fragment', not {signal!r}")
    value = "coverage" if fragment_value is None else fragment_value
    if signal == "fragment" and value not in ("coverage", "count"):
        raise ValueError(f"fragment_value must be 'coverage' or 'count', got {fragment_value!r}")
    breaks, classes = _length_classes(length_breaks)
    if suffix is None:
        suffix = f"_{signal}"
    file = os.path.expanduser(str(file))
    binsize = _writer_binsize(binsize)
    barcodes, group_of, labels, given = _cell_groups(cells)
    if pooled:
        if "pooled" in labels:
            raise ValueError("a group is named 'pooled', as the track of all cells; rename it or pass pooled=False")
        labels, given = [*labels, "pooled"], [*given, "pooled"]
    n_groups = len(labels) - bool(pooled)
    n_classes = len(classes)
    n_group_tracks = n_groups * n_classes   # the track of group g and class c is g * n_classes + c
    tracks = [f"{prefix}.{label}{suffix}" + (f"_{cls}" if cls else "") for label in labels for cls in classes]
    track_given = [g for g in given for _ in classes]
    track_class = classes * len(labels)

    all_chroms = gintervals_all()
    sizes = {str(c): int(e) for c, e in zip(all_chroms["chrom"], all_chroms["end"], strict=True)}
    db_name: dict[str, str | None] = {}
    not_in_db: dict[str, int] = {}
    found = np.zeros(len(barcodes), dtype=bool)
    n_fragments = np.zeros(n_group_tracks, dtype=np.int64)
    n_cut_sites = np.zeros(n_group_tracks, dtype=np.int64)
    n_read = n_no_group = n_dropped = 0
    first_barcode = None
    done: set[str] = set()
    current: str | None = None
    # track * stride + position, per cut site or midpoint (ends unused), or per fragment start and end
    starts_keys: list[np.ndarray] = []
    ends_keys: list[np.ndarray] = []

    if signal == "fragment":
        what = f"ATAC fragment {'coverage' if value == 'coverage' else 'counts'}"
    else:
        what = _SIGNALS[signal]
    lengths = [f", fragments of {lo}-{hi - 1} bp" for lo, hi in pairwise([0, *breaks])]
    lengths += [f", fragments of {breaks[-1]} bp or more"] if breaks else [""]
    attrs: dict[str, Any] = {
        "signal_type": f"atac_{signal}",
        "group": dict(zip(tracks, track_given, strict=True)),
        "description": {t: description or f"{what} of {g}{lengths[i % n_classes]}, {os.path.basename(file)}"
                        for i, (t, g) in enumerate(zip(tracks, track_given, strict=True))},
    }
    if breaks:
        attrs["min_length"] = {t: [0, *breaks][i % n_classes] for i, t in enumerate(tracks)}
        attrs["max_length"] = {t: [*(b - 1 for b in breaks), None][i % n_classes] for i, t in enumerate(tracks)}

    with gtrack_writer(tracks, binsize=binsize, overwrite=overwrite, attrs=attrs) as writer:

        def stride(chrom: str) -> int:
            return sizes[chrom] + 1    # a fragment end may be the chromosome size

        def finish(chrom: str) -> None:
            num_bins = math.ceil(sizes[chrom] / binsize)
            step = stride(chrom)
            sorted_keys = []
            for parts in (starts_keys, ends_keys):
                key = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
                parts.clear()
                key.sort()
                sorted_keys.append((key, np.searchsorted(key, np.arange(n_group_tracks + 1) * step)))

            def positions(key: np.ndarray, edges: np.ndarray, track_ids: range) -> np.ndarray:
                if track_ids.step == 1:     # one run of tracks
                    return np.asarray(key[edges[track_ids.start]:edges[track_ids.stop]] % step)
                return np.asarray(np.concatenate([key[edges[j]:edges[j + 1]] for j in track_ids]) % step)

            def column(track_ids: range) -> np.ndarray:
                (skey, sedges), (ekey, eedges) = sorted_keys
                first = positions(skey, sedges, track_ids)
                if signal != "fragment":
                    first //= binsize   # in place: positions() returns a copy
                    return np.bincount(first, minlength=num_bins).astype(np.float32)
                last = positions(ekey, eedges, track_ids)
                n = num_bins + 1
                if value == "count":    # +1 at the first bin of a fragment, -1 after its last
                    first //= binsize
                    last -= 1
                    last //= binsize
                    diff = np.bincount(first, minlength=n)
                    diff -= np.bincount(last + 1, minlength=n)
                    return np.cumsum(diff)[:num_bins].astype(np.float32)
                # covered bases of bin j: binsize times the fragments open at its start, plus,
                # for each fragment start (end) in it, the bases from there to the end of the bin
                sbin, ebin = first // binsize, last // binsize
                open_at = np.cumsum(np.bincount(sbin, minlength=n) - np.bincount(ebin, minlength=n))
                bases = np.bincount(sbin, weights=(sbin + 1) * binsize - first, minlength=n)
                bases -= np.bincount(ebin, weights=(ebin + 1) * binsize - last, minlength=n)
                bases[1:] += open_at[:-1] * binsize
                return (bases[:num_bins] / binsize).astype(np.float32)

            def columns() -> Iterator[np.ndarray]:
                for j in range(n_group_tracks):
                    yield column(range(j, j + 1))
                if pooled:
                    for c in range(n_classes):
                        yield column(range(c, n_group_tracks, n_classes))

            writer._write_dense(chrom, columns())
            done.add(chrom)

        for block in _fragment_blocks(file):
            try:
                frags = pd.read_csv(
                    io.BytesIO(_import_chrom_lines(block)), sep="\t", header=None, usecols=[0, 1, 2, 3],
                    encoding_errors="backslashreplace", keep_default_na=False,
                    names=["chrom", "start", "end", "barcode"],
                    dtype={"chrom": "category", "start": np.int64, "end": np.int64, "barcode": "category"},
                    quoting=csv.QUOTE_NONE,
                )
            except (ValueError, pd.errors.ParserError) as e:
                raise ValueError(f"{file} is not a fragments file (chrom, start, end, barcode): {e}") from e
            starts, ends = frags["start"].to_numpy(), frags["end"].to_numpy()
            invalid = starts >= ends
            if invalid.any():
                row = int(np.argmax(invalid))
                raise ValueError(f"{file}: fragment record {n_read + row + 1} has start {starts[row]} "
                                 f"and end {ends[row]}; start must be less than end")
            n_read += len(frags)
            if first_barcode is None:
                first_barcode = str(frags["barcode"].iloc[0])

            in_table = barcodes.get_indexer(frags["barcode"].cat.categories)
            found[in_table[in_table >= 0]] = True
            # the last element answers code -1, a missing barcode
            group_of_category = np.append(np.where(in_table >= 0, group_of[in_table], -1), -1)
            group = group_of_category[frags["barcode"].cat.codes.to_numpy()]

            chrom_names = frags["chrom"].cat.categories
            chrom_codes = frags["chrom"].cat.codes.to_numpy()
            run_starts = np.concatenate([[0], np.flatnonzero(np.diff(chrom_codes)) + 1, [len(frags)]])
            for lo, hi in zip(run_starts[:-1], run_starts[1:], strict=True):
                raw = str(chrom_names[chrom_codes[lo]]) if chrom_codes[lo] >= 0 else ""
                if raw not in db_name:
                    try:
                        db_name[raw] = str(_pymisha.pm_normalize_chroms([raw])[0])
                    except (_pymisha.error, IndexError):
                        db_name[raw] = None
                    if db_name[raw] not in sizes:
                        db_name[raw] = None
                chrom = db_name[raw]
                if chrom is None:
                    not_in_db[raw] = not_in_db.get(raw, 0) + int(hi - lo)
                    continue
                if chrom != current:
                    if current is not None:
                        finish(current)
                    if chrom in done:
                        raise ValueError(
                            f"{file} is not sorted by chromosome: {chrom} appears again after other "
                            f"chromosomes. Sort it first, e.g. sort -s -k1,1."
                        )
                    current = chrom
                size = sizes[chrom]
                run_group = group[lo:hi]
                ok = run_group >= 0
                n_no_group += int(hi - lo - ok.sum())
                start, end = starts[lo:hi][ok], ends[lo:hi][ok]
                track = run_group[ok].astype(np.int64) * n_classes
                if breaks:
                    track += np.searchsorted(breaks, end - start, side="right")
                n_fragments += np.bincount(track, minlength=n_group_tracks)
                # the cut sites of a fragment, as mcATAC places them
                left, right = start - 1, end - 1
                left_in, right_in = (left >= 0) & (left < size), (right >= 0) & (right < size)
                n_in = left_in.astype(np.int64) + right_in
                n_cut_sites += np.bincount(track, weights=n_in, minlength=n_group_tracks).astype(np.int64)
                n_dropped += int(2 * len(n_in) - n_in.sum())
                base = track * stride(chrom)
                if signal == "cutsite":
                    starts_keys += [base[left_in] + left[left_in], base[right_in] + right[right_in]]
                elif signal == "midpoint":
                    mid = (left + right) // 2
                    inside = (mid >= 0) & (mid < size)
                    starts_keys.append(base[inside] + mid[inside])
                else:
                    first, last = np.maximum(left, 0), np.minimum(end, size)
                    inside = first < last
                    starts_keys.append(base[inside] + first[inside])
                    ends_keys.append(base[inside] + last[inside])
        if current is not None:
            finish(current)

        if not_in_db:
            warnings.warn(
                f"{sum(not_in_db.values())} fragments on chromosomes that are not in the database were "
                f"skipped: {', '.join(not_in_db)}",
                stacklevel=user_stacklevel(),
            )
        if n_fragments.sum() == 0:
            raise ValueError(
                f"no fragment of {file} could be used ({n_read} read, {n_no_group} with a barcode that is "
                f"not in cells, {sum(not_in_db.values())} on chromosomes not in the database). The file "
                f"spells barcodes like {first_barcode!r}, cells like {barcodes[0]!r}."
            )
        for chrom, size in sizes.items():   # no fragment is 0, not NaN
            if chrom not in done:
                empty = np.zeros(math.ceil(size / binsize), dtype=np.float32)
                writer._write_dense(chrom, (empty for _ in tracks))

        per_group = pd.DataFrame({
            "group": track_given[:n_group_tracks],
            "track": tracks[:n_group_tracks],
            "length_class": track_class[:n_group_tracks],
            "n_cells": np.repeat(np.bincount(group_of, minlength=n_groups), n_classes),
            "cells_found": np.repeat(np.bincount(group_of[found], minlength=n_groups), n_classes),
            "n_fragments": n_fragments,
            "n_cut_sites": n_cut_sites,
        })
        if pooled:
            counts = ["n_cells", "cells_found", "n_fragments", "n_cut_sites"]
            total = per_group.groupby("length_class", sort=False)[counts].sum()
            per_group = pd.concat([per_group, total.reset_index().assign(
                group="pooled", track=tracks[n_group_tracks:])], ignore_index=True)
        if not breaks:
            per_group = per_group.drop(columns="length_class")
        for column in ("n_cells", "n_fragments", "n_cut_sites"):
            attrs[column] = dict(zip(per_group["track"], per_group[column], strict=True))

    return {
        "fragments": n_read,
        "used": int(n_fragments.sum()),
        "skipped_barcode": n_no_group,
        "skipped_chrom": sum(not_in_db.values()),
        "skipped_chroms": list(not_in_db),
        "cut_sites_dropped": n_dropped,
        "groups": per_group,
    }
