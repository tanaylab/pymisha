"""Where the input windows of a model virtual track go, and which output bins each one gives.

A window is ``seq_len`` bp of sequence fed to the model; its output span is the central
``span`` bp, cut into bins of ``bin_size``. Only numpy planning lives here.

On a fixed-bin iterator (:func:`plan_grid`) the windows follow tgseq2f's inference: the
chromosome end is rounded down to a whole bin, output spans start at ``offset`` (tgseq2f's
``tile_offset``, 0 by default) and step by ``stride``, the last one is cut at the end and its
window re-centred on the shortened span. The bins before ``offset`` are in no window.

On an intervals iterator (:func:`plan_frames`) each interval is a frame: one window centred on
the frame if it is no longer than ``stride``, else an odd number of windows whose centres step by
``stride`` symmetrically about the frame's centre, enough that the ``stride`` bp around the
centres cover the frame. The bins of a frame window are counted from its own span start.

With an even bin count a window's centre is a bin boundary; with an odd count it is the middle
bin's, which starts at ``centre - bin_size // 2`` (on the grid, the cut last span's middle bin is
the grid bin holding its centre). The output span starts ``(seq_len - span) // 2`` bp into the
input window.

A bin covered by several windows takes the window whose centre is nearest the bin's centre, ties
to the lower span start (:func:`bins_of`).

:func:`window_codes` reads the windows' sequence and :func:`run_model` scores them.
:func:`prepared` turns the model and function virtual tracks of a query into in-memory value
sources for the C++ scan.
"""
from __future__ import annotations

import collections
import contextlib
import functools
import hashlib
import inspect
import numbers
import sys
import threading
import warnings
import weakref
from typing import Any, NamedTuple, TypeGuard

import numpy as np

# The most output bins a query may plan for one head of a model
MAX_BINS = 20_000_000

# A model's input codes: 0..3 = A, C, G, T, N_CODE = any other base or a position outside the
# chromosome (as gseq_extract_edited writes them)
N_CODE = 4
# "No substitution" in the substitutions of gextract_variants: not a base code
NO_SUB = -1


class Windows(NamedTuple):
    chrom: np.ndarray
    seq_start: np.ndarray
    pred_start: np.ndarray
    pred_end: np.ndarray


def pred_center(pred_start, pred_end, bin_size):
    """Centre of a span on the bin grid, as tgseq2f's ``pred_center``."""
    return (pred_start + pred_end) // 2 // bin_size * bin_size


def _out_start(ps, pe, span: int, bin_size: int):
    """Where the output span of a window starts: the span itself if whole, else (a cut last
    span on the grid) re-centred so its middle bin (odd count) or its centre (even count) is at
    :func:`pred_center`."""
    return np.where(pe - ps == span, ps, pred_center(ps, pe, bin_size) - span // bin_size // 2 * bin_size)


def _i64(x) -> np.ndarray:
    return np.asarray(x, dtype=np.int64)


def _ranges(lo: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each i, the integers lo[i] .. lo[i] + n[i] - 1; returns (owner index, value)."""
    n = np.maximum(n, 0)
    owner = np.repeat(np.arange(len(n), dtype=np.int64), n)
    first = np.cumsum(n) - n
    return owner, lo[owner] + np.arange(owner.size, dtype=np.int64) - first[owner]


def plan_grid(chrom, start, end, chrom_size, seq_len: int, span: int, stride: int,
              bin_size: int, offset: int = 0) -> Windows:
    """Windows of the chromosome grid whose output span meets a scope piece.

    The output spans start at ``offset + k * stride`` (k = 0, 1, ...) on each chromosome.
    ``chrom``, ``start`` and ``end`` are the scope pieces (chromosome index into
    ``chrom_size``). Windows are unique and sorted by chromosome and span start.
    """
    chrom, start, end = _i64(chrom), _i64(start), _i64(end)
    chrom_end = _i64(chrom_size)[chrom] // bin_size * bin_size
    hi = np.minimum(end, chrom_end)
    k_lo = np.maximum(np.floor_divide(start - span - offset, stride) + 1, 0)
    k_hi = -np.floor_divide(offset - hi, stride)    # first k with offset + k * stride >= hi
    owner, k = _ranges(k_lo, k_hi - k_lo)
    c = chrom[owner]
    ps = offset + k * stride
    pe = np.minimum(ps + span, chrom_end[owner])
    meets = pe > start[owner]
    c, ps, pe = c[meets], ps[meets], pe[meets]
    key = np.unique(np.stack([c, ps, pe], axis=1), axis=0)
    c, ps, pe = key[:, 0], key[:, 1], key[:, 2]
    seq_start = _out_start(ps, pe, span, bin_size) - (seq_len - span) // 2
    return Windows(c, seq_start, ps, pe)


def plan_frames(chrom, start, end, chrom_size, seq_len: int, span: int, stride: int,
                bin_size: int) -> tuple[Windows, np.ndarray]:
    """Windows of each frame (an iterator interval after shifts) and the frame of each window.

    A frame window's span is never cut; its bins outside the chromosome are dropped by
    :func:`bins_of`.
    """
    del chrom_size, bin_size
    chrom, start, end = _i64(chrom), _i64(start), _i64(end)
    centre = (start + end) // 2
    m = np.maximum(-np.floor_divide(-(end - start - stride), 2 * stride), 0)
    frame, j = _ranges(-m, 2 * m + 1)
    # odd bin count: the middle bin starts at the centre - bin_size // 2 (span // 2 is that far)
    ps = centre[frame] + j * stride - span // 2
    return Windows(chrom[frame], ps - (seq_len - span) // 2, ps, ps + span), frame


def bins_of(w: Windows, span: int, bin_size: int, chrom_size, group: np.ndarray | None = None
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Output bins of the windows after the nearest-centre rule.

    ``group`` holds one id per window (the frame index :func:`plan_frames` returns); the
    nearest-centre rule then runs only among windows of the same group. ``None`` puts all
    windows in group 0.

    Returns ``chrom, start, end, window index, output bin index, group`` per kept bin, sorted
    by chromosome, start and group. Bins not inside ``[0, chromosome end rounded down to a
    bin)`` are dropped.
    """
    ps, pe = _i64(w.pred_start), _i64(w.pred_end)
    g_win = np.zeros_like(ps) if group is None else _i64(group)
    out_start = _out_start(ps, pe, span, bin_size)
    twice_centre = 2 * out_start + span
    win, b = _ranges(np.zeros_like(ps), (pe - ps) // bin_size)
    bstart = ps[win] + b * bin_size
    c = _i64(w.chrom)[win]
    chrom_end = _i64(chrom_size)[c] // bin_size * bin_size
    keep = (bstart >= 0) & (bstart + bin_size <= chrom_end)
    win, bstart, c = win[keep], bstart[keep], c[keep]
    g = g_win[win]
    twice_dist = np.abs(2 * bstart + bin_size - twice_centre[win])
    order = np.lexsort((ps[win], twice_dist, g, bstart, c))
    first = np.ones(order.size, dtype=bool)
    first[1:] = np.diff(bstart[order]) != 0
    first[1:] |= np.diff(c[order]) != 0
    first[1:] |= np.diff(g[order]) != 0
    k = order[first]
    win, bstart, c = win[k], bstart[k], c[k]
    return c, bstart, bstart + bin_size, win, (bstart - out_start[win]) // bin_size, g_win[win]


def is_model(obj) -> bool:
    """Whether ``obj`` is meant as a sequence model: it has a ``score`` attribute (a DataFrame's
    column does not count). :func:`check_model` checks the rest."""
    import pandas as pd

    return not isinstance(obj, (str, pd.DataFrame)) and hasattr(obj, "score")


def is_function_source(obj) -> bool:
    """Whether ``obj`` is a function of intervals: callable and not a model."""
    return callable(obj) and not is_model(obj)


def _positive_int(v) -> TypeGuard[numbers.Integral]:
    return isinstance(v, numbers.Integral) and not isinstance(v, (bool, np.bool_)) and int(v) > 0


def _bin_size(model) -> int:
    # Only supplied sequences may leave bin_size unset, as a missing attribute or as None. A
    # size that is there and is not a size is still refused. Zero cannot match a real size.
    size = getattr(model, "bin_size", None)
    return 0 if size is None else int(size)


def check_model(model, name: str, *, require_bin_size: bool = True) -> tuple[int, int]:
    """Check a model's attributes without running it; returns ``(seq_len, bin_size)``. ``name``
    is the virtual track named in errors. A declared bin count (``bins``) is checked against
    ``seq_len`` when there is a ``bin_size``."""
    required = ("seq_len", "bin_size", "track_names", "score") if require_bin_size else (
        "seq_len", "track_names", "score")
    missing = [a for a in required if not hasattr(model, a)]
    if missing:
        hint = ("; without bin_size, score supplied sequences with gseq_model_score(model, sequences=...)"
                if "bin_size" in missing else "")
        raise ValueError(f"Virtual track {name}: the model has no {', '.join(missing)}; a model "
                         f"needs {', '.join(required[:-1])} and score{hint}")
    if not callable(model.score):
        raise ValueError(f"Virtual track {name}: the model's score must be callable")
    unset = not require_bin_size and getattr(model, "bin_size", None) is None
    for attr in ("seq_len", "batch_size") if unset else ("seq_len", "bin_size", "batch_size"):
        v = getattr(model, attr, 1)
        if not _positive_int(v):
            raise ValueError(f"Virtual track {name}: the model's {attr} must be a positive "
                             f"integer, got {v!r}"
                             + ("; without a bin_size, score supplied sequences with "
                                "gseq_model_score(model, sequences=...)" if attr == "bin_size" else ""))
    heads = model.track_names
    if (not isinstance(heads, (list, tuple)) or not heads or not all(isinstance(h, str) for h in heads)
            or len(set(heads)) != len(heads)):
        raise ValueError(f"Virtual track {name}: the model's track_names must be a non-empty list "
                         f"of distinct strings, got {heads!r}")
    seq_len, bin_size, bins = int(model.seq_len), _bin_size(model), getattr(model, "bins", None)
    if bins is not None:
        if not _positive_int(bins):
            raise ValueError(f"Virtual track {name}: the model's bins must be a positive integer, or "
                             f"None if not known, got {bins!r}")
        _check_span(name, seq_len, bin_size, int(bins))
    return seq_len, bin_size


def _check_span(name: str, seq_len: int, bin_size: int, bins: int) -> None:
    span = bins * bin_size
    if span > seq_len:
        raise ValueError(f"Virtual track {name}: the model's output span ({bins} bins of "
                         f"{bin_size} bp = {span} bp) exceeds its seq_len ({seq_len})")


# id(model) -> (weak reference to the model, (seq_len, bin_size, track_names, cache_key, declared
# bins), geometry)
_GEOMETRY: dict[int, tuple[Any, tuple, tuple[int, int, int, int]]] = {}


def model_geometry(model, name: str, *, require_bin_size: bool = True) -> tuple[int, int, int, int]:
    """``(seq_len, bin_size, bins, span)`` of a model, ``bins`` as the model declares it, else
    from one ``score`` call on a single all-N window. For supplied sequences only, a missing
    bin_size gives zero for both bin_size and span. Validate before lookup so genomic callers
    never use that entry.

    The result is kept per model object (without keeping the model alive) and found again when
    its ``seq_len``, ``bin_size``, ``track_names``, ``bins`` or ``cache_key`` change (a new
    ``cache_key`` says the outputs changed, and the bin count may have); a model that declares no
    ``bins`` and cannot be weakly referenced is probed on every call."""
    seq_len, bin_size = check_model(model, name, require_bin_size=require_bin_size)
    declared = getattr(model, "bins", None)
    key = (seq_len, bin_size, tuple(model.track_names), getattr(model, "cache_key", None), declared)
    i = id(model)
    hit = _GEOMETRY.get(i)
    if hit is not None and hit[0]() is model and _same(hit[1], key):
        return hit[2]
    geometry = (_probe_geometry(model, name, seq_len, bin_size) if declared is None
                else (seq_len, bin_size, int(declared), int(declared) * bin_size))

    def forget(ref) -> None:    # the model is gone: drop its entry unless a newer one took the id
        if _GEOMETRY.get(i, (None,))[0] is ref:
            _GEOMETRY.pop(i, None)
    with contextlib.suppress(TypeError):    # a model that cannot be weakly referenced is not kept
        _GEOMETRY[i] = (weakref.ref(model, forget), key, geometry)
    return geometry


def _same(a, b) -> bool:
    """a == b as one answer; False when the comparison does not give one (arrays in a key)."""
    try:
        return bool(a == b)
    except (TypeError, ValueError):
        return False


def _probe_geometry(model, name: str, seq_len: int, bin_size: int) -> tuple[int, int, int, int]:
    names = list(model.track_names)
    codes = np.full((1, seq_len), N_CODE, dtype=np.int8)
    out = model.score(codes, heads=names) if _accepts_heads(model.score) else model.score(codes)
    _, bins = _head_stack(out, names, 1, None, f"Virtual track {name}", None)
    _check_span(name, seq_len, bin_size, bins)
    return seq_len, bin_size, bins, bins * bin_size


def _accepts_heads(score) -> bool:
    """Whether ``score`` has a parameter named ``heads`` that can be passed by keyword
    (``**kwargs`` alone does not count)."""
    try:
        p = inspect.signature(score).parameters.get("heads")
    except (TypeError, ValueError):
        return False
    return p is not None and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)


def _head_stack(out, names: list[str], n: int, bins: int | None, who: str, asked: list[str] | None):
    """``score``'s output for ``n`` windows as ``(n, bins, len(names))`` (numpy or torch, as
    returned) and its bin count. A dict gives each head ``(n, bins)``, or ``(n,)`` for one value
    per window, repeated over the window's bins; with no profile head ``bins`` is 1. An array is
    ``(n, bins, len(names))``. ``bins`` is the expected count (None: any). ``who`` starts the
    errors; ``asked`` is the ``heads`` given to ``score``, if any."""
    if not isinstance(out, dict):
        shape = tuple(out.shape)
        if len(shape) == 3 and bins is None and shape[1] > 0:
            bins = int(shape[1])
        if shape != (n, bins, len(names)):
            note = "" if asked is None else f" (score was given heads={asked} and must return only those)"
            if bins and len(shape) == 3 and shape[1] != bins:
                note += f"; expected {bins} bins, got {shape[1]}"
            raise ValueError(f"{who}: score returned shape {shape} for {n} windows; expected "
                             f"({n}, {bins or 'bins'}, {len(names)}){note}")
        return out, bins
    for h in names:
        if h not in out:
            raise ValueError(f"{who}: score returned no head {h} (it returned {sorted(map(str, out))})")
    torch = sys.modules.get("torch")    # a tensor means torch is imported
    for h in names:
        if not (isinstance(out[h], np.ndarray) or (torch is not None and isinstance(out[h], torch.Tensor))):
            raise ValueError(f"{who}: score returned head {h} as {type(out[h]).__name__}; expected a "
                             f"numpy array or a tensor")
    shapes = {h: tuple(out[h].shape) for h in names}
    for h, shape in shapes.items():
        if len(shape) == 2 and bins is None and shape[1] > 0:
            bins = shape[1]
        if shape != (n,) and shape != (n, bins):
            note = f"; expected {bins} bins, got {shape[1]}" if bins and len(shape) == 2 and shape[1] != bins else ""
            raise ValueError(f"{who}: score returned head {h} with shape {shape} for {n} windows; "
                             f"expected ({n}, {bins or 'bins'}) or ({n},){note}")
    bins = bins or 1
    vals = [out[h] for h in names]
    if all(isinstance(v, np.ndarray) for v in vals):
        return np.stack([v if v.ndim == 2 else np.broadcast_to(v[:, None], (n, bins)) for v in vals],
                        axis=2), bins
    assert torch is not None
    dev = next(v.device for v in vals if isinstance(v, torch.Tensor))
    vals = [torch.as_tensor(v, device=dev) for v in vals]
    return torch.stack([v if v.ndim == 2 else v[:, None].expand(n, bins) for v in vals], dim=2), bins


def head_index(cfg: dict, name: str) -> int:
    """The index of a model virtual track's head in the model's current ``track_names``: the head
    is kept by name, so a reordered ``track_names`` still reads the same head."""
    heads = [str(h) for h in cfg["src"].track_names]
    h = cfg["head"]
    if h not in heads:
        raise ValueError(f"Virtual track {name}: head {h!r} is no longer a head of the model; "
                         f"heads are {', '.join(heads)}")
    return heads.index(h)


def resolve_stride(cfg: dict, span: int, bin_size: int, name: str) -> int:
    """The stride of a model virtual track: its registered stride, else the whole span. Checked
    against the model's current ``bin_size`` and span on every query."""
    stride = cfg.get("stride")
    if stride is None:
        return span
    if stride % bin_size:
        raise ValueError(f"Virtual track {name}: stride {stride} is not a multiple of the model's "
                         f"bin_size ({bin_size}); create the virtual track again with a stride that is")
    if stride > span:
        raise ValueError(f"Virtual track {name}: stride {stride} is larger than the model's "
                         f"output span ({span} bp)")
    return int(stride)


def resolve_offset(cfg: dict, stride: int, bin_size: int, name: str) -> int:
    """The offset of a model virtual track's grid (0 if it has none), checked against the
    model's current ``bin_size`` and the stride (:func:`resolve_stride`) on every query on a
    bin-size iterator (an intervals iterator has no grid)."""
    offset = int(cfg.get("offset") or 0)
    if offset % bin_size:
        raise ValueError(f"Virtual track {name}: offset {offset} is not a multiple of the model's "
                         f"bin_size ({bin_size})")
    if offset >= stride:
        raise ValueError(f"Virtual track {name}: offset {offset} must be smaller than the stride "
                         f"({stride} bp)")
    return offset


def window_codes(w: Windows, chrom_names: list[str], seq_len: int, seq_root: str = "") -> np.ndarray:
    """Base codes ``(n, seq_len)`` int8 of the windows: 0..3 = A, C, G, T (either case), 4
    (``N_CODE``) for any other base and outside the chromosome. ``w.chrom`` indexes
    ``chrom_names``. Written by C++ straight from the sequence (the channel of ``gseq_onehot``
    with ``pad=True``, ``N_CODE`` for none). ``seq_root``, when it is not empty, is the root of
    the genome the bases come from (``_seq_source``), in place of the open database's."""
    from . import _pymisha

    n = len(w.chrom)
    codes = np.empty((n, seq_len), dtype=np.int8)
    if n:
        _pymisha.pm_seq_codes(list(chrom_names), np.asarray(w.chrom, dtype=np.int32), _i64(w.seq_start), codes,
                              seq_root)
    return codes


_ANCHOR_CODES = {"left": 0, "right": 1, "center": 2}


class _EditArrays(NamedTuple):
    """Literal edits as arrays, sorted by ``group`` and start: ``group`` is what a window is
    matched on (the chromosome index, or the iterator row of a ``row`` table), ``chrom`` the
    chromosome index of each edit. ``gone[i]`` is the number of bases that edits ``0 .. i - 1``
    remove beyond what they write (0 for an edit that does not shorten the sequence)."""
    group: np.ndarray
    chrom: np.ndarray
    start: np.ndarray
    end: np.ndarray
    seq: list[str]
    gone: np.ndarray


def _gone(start: np.ndarray, end: np.ndarray, seq) -> np.ndarray:
    """Cumulative count of the bases the edits remove beyond what they write, from 0."""
    m = np.fromiter((len(x) for x in seq), dtype=np.int64, count=len(start))
    out: np.ndarray = np.r_[0, np.cumsum(np.maximum(end - start - m, 0))]
    return out


def _meeting(eg: np.ndarray, es: np.ndarray, ee: np.ndarray, gone: np.ndarray, rg: np.ndarray,
             rs: np.ndarray, re: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per piece of sequence ``[rs, re)`` of group ``rg``, the edits ``lo .. hi - 1`` that can
    change what it reads, and whether any does. Edits (group ``eg``, span ``[es, ee)``, ``gone``
    of :func:`_gone`) are sorted by group and start and do not overlap inside a group.

    A piece is touched by the edits of its group whose span (an insertion: its position) meets
    ``[rs, re]``; an untouched piece reads the reference under every anchor and gets no edits.
    A touched piece also gets the edits that its deletions can pull into view: bases removed
    inside the piece are made up from beyond its far edge, so the edits within that many bases
    of either end are added, and so on for what they remove."""
    n = len(rg)
    if not n or not len(es):
        z = np.zeros(n, dtype=np.int64)
        return z, z.copy(), np.zeros(n, dtype=bool)
    # group and position on one line: positions -1 .. m - 2 of a group at group * m + position + 1
    m = max(int(ee.max()), int(re.max())) + 3
    by_end, by_start = eg * m + ee + 1, eg * m + es + 1

    def find(reach):
        lo = np.searchsorted(by_end, rg * m + np.clip(rs - reach, -1, m - 2) + 1, side="left")
        hi = np.searchsorted(by_start, rg * m + np.clip(re + reach, -1, m - 2) + 1, side="right")
        return lo, np.maximum(hi, lo)

    lo, hi = find(0)
    touched = hi > lo
    if gone[-1]:
        while True:
            lo2, hi2 = find(np.where(touched, gone[hi] - gone[lo], 0))
            if np.array_equal(lo2, lo) and np.array_equal(hi2, hi):
                break
            lo, hi = lo2, hi2
    return lo, hi, touched


def _edit_arrays(edits, chrom_names: list[str], by_row: bool) -> _EditArrays:
    """The literal edits (``chrom``, ``start``, ``end``, ``seq``; with ``by_row`` also ``row``,
    sorted by it) as arrays. Edits of one chromosome (row) are sorted by start and do not overlap,
    as ``_vt_edits.literal`` makes them."""
    import pandas as pd

    chrom = np.asarray(pd.Index(list(chrom_names)).get_indexer(edits["chrom"].astype(str)), dtype=np.int64)
    if (chrom < 0).any():
        raise ValueError(f"Edits on chromosome {edits['chrom'].to_numpy()[chrom < 0][0]}, which is not "
                         f"in the genome")
    group = edits["row"].to_numpy(dtype=np.int64) if by_row else chrom
    start, end = edits["start"].to_numpy(dtype=np.int64), edits["end"].to_numpy(dtype=np.int64)
    seq = edits["seq"].astype(str).tolist()
    if (np.diff(group) < 0).any():      # a genome whose chromosome order differs from the edits'
        order = np.argsort(group, kind="stable")
        group, chrom, start, end = group[order], chrom[order], start[order], end[order]
        seq = [seq[i] for i in order.tolist()]
    return _EditArrays(group, chrom.astype(np.int32), start, end, seq, _gone(start, end, seq))


def _edit_ranges(arr: _EditArrays, w: Windows, seq_len: int, owner: np.ndarray | None
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per window, the edits ``lo .. hi - 1`` of ``arr`` it is read with and whether it touches
    an edit (:func:`_meeting`, the window as the piece): the edits of its chromosome (of its row
    ``owner``, if given). A window that touches no edit is the reference under every anchor."""
    g = _i64(w.chrom) if owner is None else _i64(owner)
    a = _i64(w.seq_start)
    return _meeting(arr.group, arr.start, arr.end, arr.gone, g, a, a + seq_len)


def _edited(arr: _EditArrays, w: Windows, chrom_names: list[str], seq_len: int,
            owner: np.ndarray | None, anchor: str | None) -> tuple[np.ndarray, np.ndarray]:
    """:func:`edited_codes` on edits as arrays."""
    from . import _pymisha

    lo, hi, touched = _edit_ranges(arr, w, seq_len, owner)
    win, j = _ranges(lo, hi - lo)
    codes: np.ndarray = _pymisha.pm_seq_edited(
        list(chrom_names), np.asarray(w.chrom, dtype=np.int32), _i64(w.seq_start), seq_len, arr.chrom[j],
        arr.start[j], arr.end[j], [arr.seq[k] for k in j.tolist()], win, _ANCHOR_CODES.get(anchor or "", 0))
    return codes, touched


def edited_codes(w: Windows, chrom_names: list[str], seq_len: int, edits, owner: np.ndarray | None,
                 anchor: str | None) -> tuple[np.ndarray, np.ndarray]:
    """Base codes ``(n, seq_len)`` int8 of the windows read with edits (codes as
    :func:`window_codes`), and whether each window touches an edit, ``(n,)`` bool.

    ``edits`` are literal edits (``_vt_edits.literal``: ``chrom``, ``start``, ``end``, ``seq``),
    those of one chromosome sorted by start and not overlapping. A window takes the edits of its
    chromosome that touch it (:func:`_edit_ranges`) and is read as ``gseq_extract_edited`` reads it
    with ``anchor`` ("left", "right" or "center"; None for edits that all keep the length). With
    ``owner``, one iterator row per window, the edits have a ``row`` column, are sorted by it, and
    a window takes the edits of its row."""
    return _edited(_edit_arrays(edits, chrom_names, owner is not None), w, chrom_names, seq_len, owner, anchor)


def vtrack_edits(name: str, cfg: dict, chrom_names, chrom_size) -> tuple | None:
    """The edits of a model virtual track as :func:`run_model` takes them, checked against the
    current genome: ``(literal edits, None, anchor)``, or None without edits.

    For edits that address rows of the iterator it is ``(literal edits, True, anchor)``, the
    literal edits being those :func:`prepared` made for the query (``cfg["row_edits"]``);
    :func:`frame_values` puts the iterator row of each window in place of ``True``. Without them
    the query does not apply such edits, which is an error."""
    edits = cfg.get("edits")
    if edits is None or not len(edits):
        return None
    if cfg.get("edits_by") != "chrom":
        if cfg.get("row_edits") is None:
            from . import _vt_edits

            raise _vt_edits.rows_unsupported(name)
        return (cfg["row_edits"], True, cfg.get("anchor")) if len(cfg["row_edits"]) else None
    import pandas as pd

    c = pd.Index([str(x) for x in chrom_names]).get_indexer(edits["chrom"].astype(str))
    if (c < 0).any():
        missing = sorted(set(edits["chrom"].astype(str).to_numpy()[c < 0]))
        raise ValueError(f"Virtual track {name}: edits on chromosomes that are not in the genome: "
                         f"{', '.join(missing[:5])}")
    if (edits["end"].to_numpy(dtype=np.int64) > _i64(chrom_size)[c]).any():
        raise ValueError(f"Virtual track {name}: an edit is not inside its chromosome in the current genome")
    return edits, None, cfg.get("anchor")


def _edits_key(edits: tuple) -> tuple:
    """A key equal for equal edits (table content and anchor) of :func:`vtrack_edits`."""
    import pandas as pd

    rows = pd.util.hash_pandas_object(edits[0], index=False).to_numpy()
    return hashlib.blake2b(rows.tobytes(), digest_size=16).digest(), edits[2]


def takes_parameter(func, param: str, default: bool = False) -> bool:
    """Whether ``func`` has a parameter named ``param`` that can be passed by keyword
    (``**kwargs`` alone does not count); with ``default``, one that has a default."""
    try:
        p = inspect.signature(func).parameters.get(param)
    except (TypeError, ValueError):
        return False
    return (p is not None and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
            and (not default or p.default is not p.empty))


def _edits_meeting(edits, rows, owner: np.ndarray | None = None):
    """The literal edits of each row of ``rows``: those of its chromosome whose span (an
    insertion: its position) meets it, as a frame ``gseq_extract_edited`` takes for ``rows`` as
    windows. Columns ``row`` (0-based position in ``rows``), ``chrom``, ``start``, ``end``, ``op``
    ("seq") and ``seq``, sorted by row, then as ``edits``; an edit that meets several rows is
    there once per row. A span and a row that only touch meet, and a row that meets a deletion
    also gets the edits the deletion can pull into it, as a model window does (:func:`_meeting`).
    ``edits`` are as ``_vt_edits.literal`` makes them: those of a
    chromosome together, sorted by start and not overlapping.

    With ``owner``, the iterator row of each row of ``rows``, the edits are those of
    ``_vt_edits.literal_rows`` (a ``row`` column, sorted by it) and a row takes the edits of its
    iterator row that meet it."""
    import pandas as pd

    if owner is None:
        ec, rc = edits["chrom"].astype(str), rows["chrom"].astype(str)
        names = pd.Index(pd.unique(pd.concat([ec, rc], ignore_index=True)))    # edits first: in their order
        eg, rg = _i64(names.get_indexer(ec)), _i64(names.get_indexer(rc))
    else:
        eg, rg = edits["row"].to_numpy(dtype=np.int64), _i64(owner)
    es, ee = edits["start"].to_numpy(dtype=np.int64), edits["end"].to_numpy(dtype=np.int64)
    rs, re = rows["start"].to_numpy(dtype=np.int64), rows["end"].to_numpy(dtype=np.int64)
    lo, hi, _ = _meeting(eg, es, ee, _gone(es, ee, edits["seq"].astype(str)), rg, rs, re)
    row, j = _ranges(lo, hi - lo)
    return pd.DataFrame({"row": row, "chrom": edits["chrom"].to_numpy()[j], "start": es[j], "end": ee[j],
                         "op": "seq", "seq": edits["seq"].to_numpy()[j]})


def source_function(name: str, cfg: dict, rows, owner: np.ndarray | None = None):
    """The function of a function virtual track as it is called on ``rows``: the source itself,
    or for a virtual track with edits the source with ``edits=`` its literal edits by row of
    ``rows`` (:func:`_edits_meeting`) and, if it has a parameter named ``anchor``, ``anchor=``
    the virtual track's.

    Edits that address rows of the iterator need ``owner``, the iterator row (0-based) of each
    row of ``rows``, and the literal edits :func:`prepared` made for the query
    (``cfg["row_edits"]``); without them the query does not apply such edits, which is an
    error."""
    func = cfg["src"]
    edits = cfg.get("edits")
    if edits is None:
        return func
    if cfg.get("edits_by") != "chrom":
        if owner is None or cfg.get("row_edits") is None:
            from . import _vt_edits

            raise _vt_edits.rows_unsupported(name)
        kw = {"edits": _edits_meeting(cfg["row_edits"], rows, owner)}
    else:
        kw = {"edits": _edits_meeting(edits, rows)}
    if takes_parameter(func, "anchor"):
        kw["anchor"] = cfg.get("anchor")
    return functools.partial(func, **kw)


def function_values(name: str, func, rows):
    """``func(rows)`` as one float per row: a 1D array, a Series or a one-column DataFrame, in
    the order of ``rows``, in a new array (the function's own is never written to). ``name`` is
    the virtual track named in errors."""
    values = np.array(func(rows.copy()), dtype=np.float64)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.shape != (len(rows),):
        raise ValueError(f"Virtual track {name}: the function returned shape {values.shape} for "
                         f"{len(rows)} intervals; expected one value per interval (a 1D array, a "
                         f"Series or a one-column DataFrame)")
    return values


def _take(out, *idx):
    """out[idx], the indices (numpy) moved to a tensor's device."""
    if not isinstance(out, np.ndarray):
        import torch

        idx = tuple(torch.as_tensor(i, device=out.device) for i in idx)
    return out[idx]


_Inputs = Windows | np.ndarray | list[str]


def _input_count(w: _Inputs) -> int:
    return len(w.chrom) if isinstance(w, Windows) else len(w)


def run_model(model, w: _Inputs, chrom_names: list[str], device=None, *, bins: int | None = None,
              edits: tuple | None = None, keep: list[int] | None = None,
              kept: tuple[np.ndarray, np.ndarray] | None = None, name: str = "",
              seq_root: str = "", emit=None):
    """``model.score`` on the windows in batches of ``model.batch_size`` (default 64).

    ``w`` holds genomic windows or checked sequences (strings or codes).
    ``edits`` is ``(literal edits, owner, anchor)``: the windows are read as :func:`edited_codes`
    reads them.
    ``keep`` keeps only those heads (indices into ``track_names``) of each batch, in that order; if ``score`` takes a
    ``heads`` keyword it is given their names (all heads without ``keep``). ``kept`` (window
    index, output bin index per kept bin, as :func:`bins_of` gives them) keeps only those bins
    of each batch.

    Returns ``(n, bins, heads kept)`` as ``score`` returned it (a numpy array or a torch
    tensor), batches concatenated; with ``kept``, ``(len(kept[0]), heads kept)`` in the order of
    ``kept``. ``bins`` is the expected bin count (from :func:`model_geometry`); without it the
    first batch sets it, and no windows give shape ``(0, 0, heads)``. ``device`` is the query's
    device; the result is not moved. ``name``: the virtual track(s) named in errors.

    ``score`` may return a dict by head name (:func:`_head_stack`); a head with one value per
    window gives that value at every bin of the window. A run that returns both arrays and
    tensors gives a host array.

    ``seq_root`` is the root of another genome the bases are read from (``_seq_source``), in place
    of the open database's.

    With ``emit``, the track writer has checked that the kept bins are in window order.
    Send it consecutive float32 batches and return only the remaining rows, if any.

    A model with a ``cache_key`` (any hashable value; None for none) goes through the session cache
    of model outputs (:data:`_CACHE`, about ``CONFIG["model_cache_size"]`` bytes at most, 0 for
    none; the limit is read again at every lookup and store), except in a query run in pieces
    (:func:`in_pieces`): a window whose codes (after ``edits``) were scored before under the same
    ``cache_key``, ``seq_len``, ``bin_size`` and genome takes the stored bins of each head it
    needs, and only the other windows are scored; only the heads kept are stored. The result is
    then a host array (bfloat16 as float32), whatever ``score`` returned.
    """
    del device
    seq_len, bin_size = int(model.seq_len), _bin_size(model)
    names = list(model.track_names)
    nkeep = len(names) if keep is None else len(keep)
    asked = None
    if _accepts_heads(model.score):
        asked = names if keep is None else [names[i] for i in keep]
    who = f"Virtual track{'s' if ',' in name else ''} {name}" if name else "Model"
    n = _input_count(w)
    if not n:
        return np.empty((0, nkeep) if kept is not None else (0, bins or 0, nkeep), dtype=np.float64)
    batch = int(getattr(model, "batch_size", 64))
    if edits is not None and not isinstance(edits[0], _EditArrays):
        edits = (_edit_arrays(edits[0], chrom_names, edits[1] is not None), edits[1], edits[2])
    kwin: np.ndarray = np.zeros(0, dtype=np.int64)
    kob, korder, kcut = kwin, kwin, kwin
    if kept is not None:    # the kept bins by window, and where each batch's begin
        kwin, kob = _i64(kept[0]), _i64(kept[1])
        if emit is None:
            korder = np.argsort(kwin, kind="stable")
            kwin, kob = kwin[korder], kob[korder]
        kcut = np.searchsorted(kwin, np.arange(0, n + batch, batch))
    cache_key = getattr(model, "cache_key", None)
    size = _cache_size()
    _CACHE.trim(size)       # a limit lowered since the last query, also for a model without a key
    batches_from_model = cache_key is None or size <= 0 or getattr(_IN_PIECES, "on", False)
    if batches_from_model:
        batches = _scored_batches(model, w, chrom_names, edits, batch, names, asked, keep, bins, who,
                                  seq_root)
    else:
        try:
            hash(cache_key)
        except TypeError:
            raise ValueError(f"{who}: the model's cache_key must be hashable, got "
                             f"{type(cache_key).__name__}") from None
        heads = names if keep is None else [names[i] for i in keep]
        batches = _cached_batches(model, w, chrom_names, edits, batch, names, asked, heads, bins, who,
                                  (cache_key, seq_len, bin_size, seq_root), seq_root)
    parts: list[Any] = []
    emitted = False
    for lo, out in batches:
        if kept is not None:
            j = slice(kcut[lo // batch], kcut[lo // batch + 1])
            out = _take(out, kwin[j] - lo, kob[j])
            if emit is not None and not parts:
                if type(out) is np.ndarray and out.dtype == np.float32:
                    emit(out)
                    emitted = True
                    continue
                if emitted:
                    # Keep NumPy concatenation and the prefix dtype even for a tensor suffix.
                    parts.append(np.empty((0, nkeep), dtype=np.float32))
        elif batches_from_model and (keep is None or asked is not None):
            # Without advanced indexing the result may still alias a scorer's reusable buffer.
            out = out.copy() if isinstance(out, np.ndarray) else out.clone()
        parts.append(out)
    if not parts and emitted:
        return None
    if len(parts) == 1:
        res = parts[0]
    elif all(isinstance(p, np.ndarray) for p in parts):
        res = np.concatenate(parts)
    elif any(isinstance(p, np.ndarray) for p in parts):
        # arrays and tensors in one run (a streamed prefix among them): joined on the host
        res = np.concatenate([_on_host(p) for p in parts])
    else:
        import torch

        res = torch.cat(parts)
    if kept is not None and emit is None:
        inv = np.empty_like(korder)
        inv[korder] = np.arange(len(korder))
        res = _take(res, inv)
    return res


def _batch_codes(w: _Inputs, lo: int, batch: int, chrom_names: list[str], seq_len: int,
                 edits: tuple | None, seq_root: str = "") -> np.ndarray:
    """The codes of windows ``lo .. lo + batch - 1``, with their edits (see :func:`run_model`)."""
    if isinstance(w, list):
        from .windows import _string_codes

        return _string_codes(w[lo:lo + batch], seq_len)
    if isinstance(w, np.ndarray):
        return np.array(w[lo:lo + batch], dtype=np.int8, order="C", copy=True)
    sub = Windows(*(np.asarray(a)[lo:lo + batch] for a in w))
    if edits is None:
        return window_codes(sub, chrom_names, seq_len, seq_root)
    if seq_root:
        raise ValueError("the sequence of another genome cannot be edited: give edits or seq, not both")
    owner = None if edits[1] is None else _i64(edits[1])[lo:lo + batch]
    return _edited(edits[0], sub, chrom_names, seq_len, owner, edits[2])[0]


def _score(model, codes: np.ndarray, names: list[str], asked: list[str] | None, bins: int | None,
           who: str):
    """``score`` on the codes as ``(n, bins, heads)`` (all heads, or ``asked`` if given) and the
    bin count, checked against the model's ``seq_len``."""
    n = codes.shape[0]
    if asked is None:
        out, bins = _head_stack(model.score(codes), names, n, bins, who, None)
    else:
        out, bins = _head_stack(model.score(codes, heads=asked), asked, n, bins, who, asked)
    seq_len, bin_size = int(model.seq_len), _bin_size(model)
    if bins * bin_size > seq_len:
        raise ValueError(f"{who}: score returned {bins} bins of {bin_size} bp, more than the "
                         f"model's seq_len ({seq_len})")
    return out, bins


def _scored_batches(model, w: _Inputs, chrom_names: list[str], edits, batch: int, names: list[str],
                    asked: list[str] | None, keep: list[int] | None, bins: int | None, who: str,
                    seq_root: str = ""):
    """Each batch of windows scored: yields ``(first window, (n, bins, heads kept))``."""
    seq_len = int(model.seq_len)
    for lo in range(0, _input_count(w), batch):
        out, bins = _score(model, _batch_codes(w, lo, batch, chrom_names, seq_len, edits, seq_root),
                           names, asked, bins, who)
        if keep is not None and asked is None:
            out = out[:, :, keep]
        yield lo, out


# What an entry of the cache takes beyond its array's data: the key tuple, the digest, the
# array object and the table's bookkeeping. Measured as resident memory per entry over 400,000
# one-bin entries (CPython 3.12, numpy 2): about 450 bytes with one head, 400 with four.
_ENTRY_OVERHEAD = 450


class _ModelCache:
    """Model outputs by ``(cache_key, seq_len, bin_size, the genome the bases came from, head
    name, digest of the window's codes)``: per head, the window's bins as a host array. The bin
    count is not in the key: a lookup compares it with the count of the model at hand
    (:func:`_cached_batches`). The
    digest is of the bases themselves, so a window of another genome is another entry even
    where the genome is not named. Least recently used first out.
    ``nbytes`` estimates the memory held: per entry its array's bytes and ``_ENTRY_OVERHEAD``."""

    def __init__(self) -> None:
        self._table: collections.OrderedDict[tuple, np.ndarray] = collections.OrderedDict()
        self._lock = threading.Lock()
        self.nbytes = 0

    def clear(self) -> None:
        with self._lock:
            self._table.clear()
            self.nbytes = 0

    def _trim(self, size: int) -> None:
        while self.nbytes > size and self._table:
            self.nbytes -= self._table.popitem(last=False)[1].nbytes + _ENTRY_OVERHEAD

    def trim(self, size: int) -> None:
        """Drop the least recently used entries until at most ``size`` bytes are held."""
        with self._lock:
            self._trim(size)

    def get(self, keys: list[tuple], size: int) -> list[np.ndarray | None]:
        """The entries of ``keys`` (None for one not held), after a trim to ``size``."""
        with self._lock:
            self._trim(size)
            hits = [self._table.get(k) for k in keys]
            for k, h in zip(keys, hits, strict=True):
                if h is not None:
                    self._table.move_to_end(k)
            return hits

    def put(self, items: list[tuple[tuple, np.ndarray]], size: int) -> None:
        with self._lock:
            for k, v in items:
                old = self._table.pop(k, None)
                if old is not None:
                    self.nbytes -= old.nbytes + _ENTRY_OVERHEAD
                self._table[k] = v
                self.nbytes += v.nbytes + _ENTRY_OVERHEAD
            self._trim(size)


_CACHE = _ModelCache()


def _cache_size() -> int:
    """CONFIG["model_cache_size"]: about the bytes the cache of model outputs holds at most."""
    from . import _shared

    v: Any = _shared.CONFIG.get("model_cache_size", 1 << 30)
    ok = isinstance(v, numbers.Real) and not isinstance(v, (bool, np.bool_))
    if not ok or not np.isfinite(v) or v < 0 or v != int(v):
        raise ValueError(f"CONFIG['model_cache_size'] must be a non-negative whole number of "
                         f"bytes, got {v!r}")
    size: int = int(v)
    return size


# The most batches of windows :func:`_cached_batches` holds back for a missing window before it
# scores the missing ones it has, fewer than a full batch
_MAX_PENDING = 16


def _cached_batches(model, w: _Inputs, chrom_names: list[str], edits, batch: int, names: list[str],
                    asked: list[str] | None, heads: list[str], bins: int | None, who: str,
                    prefix: tuple, seq_root: str = ""):
    """As :func:`_scored_batches`, through :data:`_CACHE`: per batch of windows, the digests of
    their codes are looked up for ``heads`` (the heads kept); windows missing any of them, or
    whose stored bins are not ``bins`` long, are scored ``batch`` at a time (equal codes once),
    and their ``heads`` are stored. Yields ``(first window, (n, bins, len(heads)))`` in window
    order, a host array.

    The codes of a missing window are copied, so at most ``batch`` windows of codes wait to be
    scored and no batch of codes outlives its lookup. When ``_MAX_PENDING`` batches wait for a
    missing window, the missing ones are scored as they are."""
    seq_len = int(model.seq_len)
    # per batch not yet yielded: [first window, per window head values]
    pending: collections.deque[list] = collections.deque()
    miss_codes: list[np.ndarray] = []
    waiting: dict[bytes, list[tuple[list, int]]] = {}    # digest of a missing window -> its places

    def flush():
        nonlocal bins
        if not miss_codes:
            return
        out, bins = _score(model, np.stack(miss_codes), names, asked, bins, who)
        host = _on_host(out)
        col = {h: j for j, h in enumerate(names if asked is None else asked)}
        items = []
        for i, (digest, places) in enumerate(waiting.items()):
            got = [np.array(host[i, :, col[h]]) for h in heads]
            items += [((*prefix, h, digest), v) for h, v in zip(heads, got, strict=True)]
            for values, k in places:
                values[k] = got
        _CACHE.put(items, _cache_size())
        miss_codes.clear()
        waiting.clear()

    def ready():
        while pending and all(v is not None for v in pending[0][1]):
            lo, values = pending.popleft()
            yield lo, np.stack([np.stack(v, axis=1) for v in values])

    for lo in range(0, _input_count(w), batch):
        codes = _batch_codes(w, lo, batch, chrom_names, seq_len, edits, seq_root)
        digests = [hashlib.blake2b(c.tobytes(), digest_size=16).digest() for c in codes]
        hits = _CACHE.get([(*prefix, h, d) for d in digests for h in heads], _cache_size())
        values: list = []
        for k, d in enumerate(digests):
            got = [g for g in hits[k * len(heads):(k + 1) * len(heads)] if g is not None]
            if len(got) == len(heads):
                if bins is None:
                    bins = len(got[0])
                if all(len(g) == bins for g in got):
                    values.append(got)
                    continue
            values.append(None)
            if d not in waiting:
                waiting[d] = []
                miss_codes.append(codes[k].copy())
            waiting[d].append((values, k))
            if len(miss_codes) == batch:
                flush()
        del codes
        pending.append([lo, values])
        if len(pending) >= _MAX_PENDING:
            flush()
        yield from ready()
    flush()
    yield from ready()


def _join(n: int, parts: list[tuple]):
    """One value per kept bin from ``parts``, each (bins or None for all of them, their values);
    a later part goes over an earlier one."""
    if not parts:
        return np.empty(0)
    if len(parts) == 1 and parts[0][0] is None:
        return parts[0][1]
    first = parts[0][1]
    if isinstance(first, np.ndarray):
        out = np.empty(n, dtype=np.result_type(*(v.dtype for _, v in parts)))
        for at, v in parts:
            out[slice(None) if at is None else at] = v
        return out
    import torch

    dtype = functools.reduce(torch.promote_types, (v.dtype for _, v in parts))
    res = torch.empty(n, dtype=dtype, device=first.device)
    for at, v in parts:
        res[slice(None) if at is None else torch.as_tensor(at, device=first.device)] = v.to(dtype)
    return res


def run_plan(model, w: Windows, kept: tuple[np.ndarray, np.ndarray], chrom_names: list[str],
             bins: int | None, users: dict[str, tuple], device=None, conv=None) -> dict[str, Any]:
    """The values of the virtual tracks that share one plan of a model's windows.

    ``users`` gives per virtual track its head (index into ``track_names``) and its edits
    (:func:`vtrack_edits`; None for none). ``kept`` is the plan's kept bins (window index, output
    bin index, as :func:`bins_of` gives them). One reference run scores the windows that a
    virtual track without edits needs (all of them) or that touch no edit of a virtual track with
    edits; then each distinct edits table scores the windows that touch one of its edits, read
    with the edits (:func:`edited_codes`). Each run keeps the heads its virtual tracks read, and
    scores once the windows at one place (repeated iterator rows) that are read with the same
    edits.

    Returns per virtual track one value per kept bin, as ``conv`` returns a run's output (the
    default moves it to the host)."""
    conv = _on_host if conv is None else conv
    win, ob = _i64(kept[0]), _i64(kept[1])
    n = len(w.chrom)
    seq_len = int(model.seq_len)
    tables: dict[tuple, list] = {}      # edits key -> [edits, whether each window is touched, users]
    table_of: dict[str, tuple | None] = {}
    for name, (_, ed) in users.items():
        key = table_of[name] = None if ed is None else _edits_key(ed)
        if key is None:
            continue
        if key not in tables:
            arr = _edit_arrays(ed[0], chrom_names, ed[1] is not None)
            tables[key] = [(arr, ed[1], ed[2]), _edit_ranges(arr, w, seq_len, ed[1])[2], []]
        tables[key][2].append(name)
    need = np.zeros(n, dtype=bool)      # the windows of the reference run, and who reads it
    readers = []
    for name, key in table_of.items():
        untouched = np.ones(n, dtype=bool) if key is None else ~tables[key][1]
        if key is None or untouched.any():
            need |= untouched
            readers.append(name)

    def run(sel: np.ndarray, names: list[str], edits):
        """The kept bins of the selected windows (None: all), their values and the heads kept."""
        heads = sorted({users[x][0] for x in names})
        at = None if sel.all() else np.flatnonzero(sel[win])
        idx = np.flatnonzero(sel)
        owner = None if edits is None or edits[1] is None else _i64(edits[1])[idx]
        # windows read alike (one place, and one row's edits) are scored once
        place = [_i64(w.chrom)[idx], _i64(w.seq_start)[idx]] + ([] if owner is None else [owner])
        _, first, inverse = np.unique(np.stack(place, axis=1), axis=0, return_index=True, return_inverse=True)
        scored = np.full(n, -1, dtype=np.int64)
        scored[idx] = np.ravel(inverse)
        sub = Windows(*(np.asarray(a)[idx[first]] for a in w))
        k = (scored[win] if at is None else scored[win[at]], ob if at is None else ob[at])
        if owner is not None:
            edits = (edits[0], owner[first], edits[2])
        out = conv(run_model(model, sub, chrom_names, device, bins=bins, edits=edits, keep=heads, kept=k,
                             name=", ".join(names)))
        return at, out, heads

    runs: dict[tuple | None, tuple] = {}
    if readers:
        runs[None] = run(need, readers, None)
    for key, (ed, touched, names) in tables.items():
        if touched.any():
            runs[key] = run(touched, names, ed)
    values = {}
    for name, (head, _) in users.items():
        parts = []
        for key in ([None] if name in readers else []) + [table_of[name]] * (table_of[name] in runs):
            at, out, heads = runs[key]
            parts.append((at, out[:, heads.index(head)]))
        values[name] = _join(len(win), parts)
    return values


def run_rows(model, w: Windows, kept: tuple[np.ndarray, np.ndarray], chrom_names: list[str],
             bins: int | None, users: dict[str, tuple]) -> dict[str, Any]:
    """As :func:`run_plan`, for virtual tracks that all have the same edits by iterator row
    (or none), in one run of the model (``gextract_variants``: a row per substitution, and the
    rows without one).

    A window that touches an edit of its row is read with the row's edits. The other windows
    read the reference, and of those at one place (chromosome and start) one is scored and
    stands for the rest: a row's windows that do not hold its substitution are those of the
    row without one. Returns per virtual track one value per kept bin, on the host."""
    win, ob = _i64(kept[0]), _i64(kept[1])
    n = len(w.chrom)
    heads = sorted({h for h, _ in users.values()})
    ed = next(iter(users.values()))[1]
    touched = np.zeros(n, dtype=bool)
    arr = None
    if ed is not None:
        arr = _edit_arrays(ed[0], chrom_names, True)
        touched = _edit_ranges(arr, w, int(model.seq_len), ed[1])[2]
    rep = np.arange(n)      # the window scored for each window
    u = np.flatnonzero(~touched)
    if len(u):
        place = np.stack([_i64(w.chrom)[u], _i64(w.seq_start)[u]], axis=1)
        _, first, inverse = np.unique(place, axis=0, return_index=True, return_inverse=True)
        rep[u] = u[first[np.ravel(inverse)]]
    scored = np.unique(rep)
    m = int(ob.max()) + 1 if len(ob) else 1
    pairs, at = np.unique(np.searchsorted(scored, rep[win]) * m + ob, return_inverse=True)
    edits = None
    if arr is not None and touched.any():
        edits = (arr, np.where(touched, _i64(ed[1]), -1)[scored], ed[2])     # row -1: no edits
    out = _on_host(run_model(model, Windows(*(np.asarray(a)[scored] for a in w)), chrom_names, bins=bins,
                             edits=edits, keep=heads, kept=(pairs // m, pairs % m), name=", ".join(users)))
    return {name: out[np.ravel(at), heads.index(h)] for name, (h, _) in users.items()}


def _computed_vtracks(exprs: list[str]) -> list[str]:
    """The model and function virtual tracks of exprs that have no value source in this thread."""
    from . import _shared
    from .expr import _find_vtracks_in_expr

    overlay = _shared._VtrackRegistry._overlay()
    reg = _shared._VTRACKS
    return list(dict.fromkeys(
        vt for e in exprs for vt in _find_vtracks_in_expr(e)
        if vt not in overlay and (dict.get(reg, vt) or {}).get("kind") in ("model", "function")))


def needs_prepare(exprs: list[str]) -> bool:
    """Whether exprs use a model or function virtual track that :func:`prepared` must evaluate."""
    from . import _shared

    return bool(_shared._VTRACKS) and bool(_computed_vtracks(exprs))


def _overlap(c: np.ndarray, s: np.ndarray, e: np.ndarray) -> bool:
    """Whether two of the intervals overlap."""
    off = c << 40       # positions on one line, chromosome after chromosome
    order = np.lexsort((s, c))
    s, e = (s + off)[order], (e + off)[order]
    return len(s) > 1 and bool(np.any(s[1:] < np.maximum.accumulate(e)[:-1]))


def _rows_overlap(cfg: dict, it: int | None, c: np.ndarray, s: np.ndarray, e: np.ndarray,
                  chrom_size: np.ndarray) -> bool:
    """Whether :func:`prepared` leaves a virtual track to the Python path (its shifted rows
    overlap) on the scope rows ``c, s, e`` (as prepared gets them, sorted). ``it``: the bin
    size, None for an intervals iterator. On a bin size the rows are not listed: two bins of one
    row overlap once shifted when ``sshift < eshift``, and rows are compared by their extent, so
    the answer may be True where no rows overlap (never False where they do)."""
    ss, es = int(cfg.get("sshift") or 0), int(cfg.get("eshift") or 0)
    if it is None:
        fs, fe = s + ss, e + es
        if cfg["kind"] == "model":      # cut to the chromosome first, as prepared does
            fs, fe = np.maximum(fs, 0), np.minimum(fe, chrom_size[c])
            k = fe > fs
            return _overlap(c[k], fs[k], fe[k])
        return _overlap(c, fs, fe)
    if cfg["kind"] == "model":      # the scan reads a model's bins on the grid with its shifts
        return False
    hi = np.minimum(e, chrom_size[c])
    lo = np.minimum(s, hi)
    k = hi > lo
    c, lo, hi = c[k], lo[k], hi[k]
    if ss < es and np.any(-(-hi // it) - lo // it > 1):
        return True
    return _overlap(c, lo + ss, hi + es)


# set while a query runs in pieces (see scope_pieces and run_pieces)
_IN_PIECES = threading.local()


@contextlib.contextmanager
def in_pieces():
    """While open, :func:`_check_bins` reports a piece over the cap: a piece holds more than one
    iterator interval only while they fit, so it is one interval that needs too many bins."""
    prev = getattr(_IN_PIECES, "on", False)
    _IN_PIECES.on = True
    try:
        yield
    finally:
        _IN_PIECES.on = prev


def _check_bins(name: str, n: int) -> None:
    if n <= MAX_BINS:
        return
    if getattr(_IN_PIECES, "on", False):
        raise ValueError(
            f"Virtual track {name}: a piece of the query holding one iterator interval needs "
            f"{n:,} output bins of the model, more than {MAX_BINS:,}; use a smaller iterator or "
            f"smaller intervals")
    raise ValueError(
        f"Virtual track {name}: the query needs {n:,} output bins of the model, more than "
        f"{MAX_BINS:,}; write the model's output to a track with gtrack_create without "
        f"device= (which runs in pieces) and query the track instead")


def scope_pieces(exprs: list[str], intervals: Any, iterator: Any, *, canonic_scope: bool = False,
                 rows: bool = False):
    """The scope of a query in pieces when one :func:`prepared` would hold more than
    ``MAX_BINS`` bins of a model or rows of a function source of exprs (the queries run piece by
    piece with :func:`run_pieces`); None when it would not.

    Returns (pieces, iterator): the iterator is a bin size or -1 (an intervals iterator: the
    rows of each piece are its iterator intervals). The pieces follow each other in genome
    order; a bin-size scope is cut on the chromosome grid of the iterator, an intervals scope
    between whole rows. The model's windows sit on the chromosome grid whatever the piece, so
    the values do not depend on where the pieces end. The bins of a piece are counted from
    above: all the bins of all the windows over each scope interval (frame on an intervals
    iterator) and its shifts, before the nearest-centre rule drops any.

    ``rows`` (not with ``canonic_scope``): each piece also has an ``intervalID`` column, the
    1-based row of the given scope (``intervals`` loaded, all the genome for None) that each of
    its rows comes from, as gextract numbers them; the rows of all the pieces, in turn, are then
    in the order of gextract's rows (by the scope row's chromosome, start and number; a cut row
    in the order of its parts).

    None also when pieces could change a value: a virtual track with a filter, or one whose
    shifted iterator intervals overlap (the whole query evaluates it in Python, a piece might
    not). The whole query then runs, and a model over the cap is refused as in any query. A
    scope row that cannot be cut and plans more than ``MAX_BINS`` bins alone is refused here,
    before its bins are listed.
    """
    import pandas as pd

    from . import _shared
    from .extract import _implicit_iterator, _is_2d_intervals, _maybe_load_intervals_set
    from .intervals import gintervals_all

    names = _computed_vtracks(exprs)
    if not names:
        return None
    reg = _shared._VTRACKS
    cfgs = {name: dict.__getitem__(reg, name) for name in names}
    if any(cfg.get("filter") is not None for cfg in cfgs.values()):
        # a filter can make a row's value depend on bins of other rows (nearest searches past a
        # masked row), which a piece does not hold: no pieces
        return None
    # the warnings of the iterator's preprocessing: given only if the query runs in pieces (the
    # whole query gives them itself)
    caught: list = []
    id_map = None   # the row of the given scope of each row of scope, 1-based (None: the same row)
    it: Any = iterator
    if isinstance(iterator, _shared._ScopeIterator) and isinstance(intervals, pd.DataFrame):
        scope = intervals     # already the iterator intervals cut by the scope
    else:
        scope = gintervals_all() if intervals is None else _maybe_load_intervals_set(intervals)
        if not isinstance(scope, pd.DataFrame) or _is_2d_intervals(scope) or (
                isinstance(iterator, pd.DataFrame) and _is_2d_intervals(iterator)):
            return None     # prepared refuses it
        if iterator is None:
            iterator = _implicit_iterator(exprs)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            scope, it, id_map = _shared._preprocess_intervals_iterator(
                _shared._with_canonical_chroms(scope), iterator, canonic_scope=canonic_scope)
    grid = isinstance(it, numbers.Real) and not isinstance(it, (bool, np.bool_)) and float(it) > 0
    if not len(scope) or not (grid or it == -1):
        return None
    if grid:
        it = int(it)

    genome = gintervals_all()
    chrom_size = genome["end"].to_numpy(dtype=np.int64)
    cidx = {str(c): i for i, c in enumerate(genome["chrom"])}
    given = scope
    if rows and canonic_scope:
        raise ValueError("scope_pieces: rows of a merged scope")
    if grid and canonic_scope and len(scope) > 1:
        scope = _shared._canonic_scope(scope)     # as prepared and the scan merge it
    try:
        c = np.array([cidx[str(x)] for x in scope["chrom"]], dtype=np.int64)
    except KeyError:
        return None     # prepared gives the error
    s, e = scope["start"].to_numpy(dtype=np.int64), scope["end"].to_numpy(dtype=np.int64)
    # with rows, rows that start together stay in scope order, as gextract gives their rows
    order = np.lexsort((s, c)) if rows else np.lexsort((e, s, c))
    c, s, e = c[order], s[order], e[order]
    row = order     # the row of scope each row comes from
    if any(_rows_overlap(cfg, it if grid else None, c, s, e, chrom_size) for cfg in cfgs.values()):
        # the whole query evaluates the virtual track in Python (prepared), a piece might not
        return None

    # the bins each vtrack materialises (windows x bins per window, before the nearest-centre
    # rule keeps one window per bin): rate per bp and pad (bp around a scope interval) per row
    costs = []      # (rate, pad before, pad after, extra per row)
    models = []     # the model behind each cost, None for a function
    for name, cfg in cfgs.items():
        ss, es = int(cfg.get("sshift") or 0), int(cfg.get("eshift") or 0)
        models.append(None if cfg["kind"] == "function" else name)
        if cfg["kind"] == "function":
            costs.append((1 / it, 0, 0, 2) if grid else (0, 0, 0, 1))
            continue
        _, bin_size, bins, span = model_geometry(cfg["src"], name)
        stride = resolve_stride(cfg, span, bin_size, name)
        # grid: the windows whose span starts in [s + ss - span, e + es), at most
        # (e + es - s - ss + span) / stride + 1; frames: at most (frame length / stride + 2)
        costs.append((bins / stride, span - ss, es, bins + 2) if grid
                     else (bins / stride, -ss, es, 2 * bins + 2))

    if grid:    # long scope intervals cut on the iterator's grid, so that each fits alone
        rate = max(r for r, *_ in costs)
        over = max(r * (a + b) + x for r, a, b, x in costs)
        step = max(int((MAX_BINS - over) / rate) // it, 1) * it
        first = s // it * it
        n = np.maximum(-(-(e - first) // step), 1)
        owner, j = _ranges(np.zeros_like(n), n)
        c, s, e = c[owner], np.maximum(s[owner], first[owner] + j * step), \
            np.minimum(e[owner], first[owner] + (j + 1) * step)
        row = row[owner]
    new_chrom = np.r_[True, c[1:] != c[:-1]]
    alone = np.zeros(len(c))       # a row's bins, as the first of a piece
    added = np.zeros(len(c))       # a row's bins not already in the previous row's
    over_cap = False
    worst = (0.0, "")   # the most bins one row plans alone, and its model
    for (r, a, b, x), model in zip(costs, models, strict=True):
        lo, hi = s - a, e + b
        full = np.maximum(hi - lo, 0) * r + x
        more = full
        if grid:    # the windows of touching or close rows are shared: those of the previous row's
            # extent (rows in genome order, but a cut row's parts are followed by the rows that
            # start in it)
            prev_lo, prev_hi = np.r_[lo[0], lo[:-1]], np.r_[lo[0], hi[:-1]]
            prev_hi[new_chrom] = prev_lo[new_chrom]
            shared = np.maximum(np.minimum(hi, prev_hi) - np.maximum(lo, prev_lo), 0)
            more = np.maximum(hi - lo - shared, 0) * r + x
        over_cap |= bool(more.sum() > MAX_BINS)
        alone, added = np.maximum(alone, full), np.maximum(added, more)
        if model is not None and full.max() > worst[0]:
            worst = (float(full.max()), model)
    if not over_cap:
        return None
    # as the whole query would check the scope (the pieces keep only chrom, start and end)
    _shared._check_intervals_strand(given)
    _shared._check_iterator_intervals(given)
    with in_pieces():   # a row that cannot be cut: refused before its bins are listed
        _check_bins(worst[1], int(np.ceil(worst[0])))
    for w in caught:
        warnings.warn(w.message, stacklevel=3)
    cuts = [0]
    acc = alone[0]
    for i in range(1, len(c)):
        acc += added[i]
        if acc > MAX_BINS:
            cuts.append(i)
            acc = alone[i]
    cuts.append(len(c))
    chroms = genome["chrom"].to_numpy()
    pieces = [pd.DataFrame({"chrom": chroms[c[a:b]], "start": s[a:b], "end": e[a:b]})
              for a, b in zip(cuts[:-1], cuts[1:], strict=True)]
    if rows:
        ids = row + 1 if id_map is None else np.asarray(id_map, dtype=np.int64)[row]
        for p, a in zip(pieces, cuts[:-1], strict=True):
            p["intervalID"] = ids[a:a + len(p)]
    return pieces, it


@contextlib.contextmanager
def run_pieces(exprs: list[str], pieces: list, iterator: Any, *, canonic_scope: bool = False,
               progress: Any = None, progress_desc: str | None = None):
    """A query run in the pieces of :func:`scope_pieces` (``pieces`` and ``iterator`` as it returns
    them). Yields an iterator over ``(scope, it)``, one per piece in turn: ``scope`` the piece's
    chrom, start and end, ``it`` the iterator its query takes (``iterator``: -1 takes the rows of
    ``scope`` as the iterator intervals). While the caller works on a piece, the model and
    function virtual tracks of exprs read its values (:func:`prepared`, with ``canonic_scope``).

    One progress bar (``progress`` and ``progress_desc`` as the query's) counts the pieces; the
    calls made on a piece report none. The session cache of model outputs is not used
    (:func:`in_pieces`), and the C++ calls draw one random stream, as one call over the whole
    scope does. Leaving the block, after the last piece or by an error or an interrupt within or
    between pieces, removes the values of the piece."""
    each = _each_piece(exprs, pieces, iterator, canonic_scope, progress, progress_desc)
    try:
        yield each
    finally:
        each.close()


def _each_piece(exprs: list[str], pieces: list, iterator: Any, canonic_scope: bool, progress: Any,
                progress_desc: str | None):
    from . import _shared

    n = len(pieces)
    cb, close = _shared._make_progress_callback(progress, total=n, desc=progress_desc)
    try:
        with in_pieces(), _shared._thread_progress(None), \
                (_shared._one_random_stream() if n > 1 else contextlib.nullcontext()):
            for i, piece in enumerate(pieces):
                scope = piece[["chrom", "start", "end"]]
                with prepared(exprs, scope, iterator, canonic_scope=canonic_scope) as it:
                    yield scope, it
                if cb:
                    cb(i + 1, n, int((i + 1) * 100 / n))
    finally:
        if close:
            close()


def _frame_bins(fc, fs, fe, chrom_size, geometry: tuple[int, int, int, int], stride: int):
    """Windows of the frames, the frame of each window, and their bins (as :func:`bins_of`,
    group = frame index), each bin cut to its own frame."""
    seq_len, bin_size, _, span = geometry
    w, frame = plan_frames(fc, fs, fe, chrom_size, seq_len, span, stride, bin_size)
    b = bins_of(w, span, bin_size, chrom_size, frame)
    g = b[5]
    bs, be = np.maximum(b[1], fs[g]), np.minimum(b[2], fe[g])
    k = be > bs
    return w, frame, (b[0][k], bs[k], be[k], b[3][k], b[4][k], g[k])


def _on_host(out) -> np.ndarray:
    """A model's output as a numpy array; a tensor is moved to the host (bfloat16, which numpy
    lacks, as float32)."""
    if isinstance(out, np.ndarray):
        return out
    import torch

    out = out.detach().cpu()
    res: np.ndarray = (out.float() if out.dtype == torch.bfloat16 else out).numpy()
    return res


@contextlib.contextmanager
def prepared(exprs: list[str], intervals: Any, iterator: Any, device: Any = None, *,
             canonic_scope: bool = False, row_tables: bool = False):
    """While open, each model or function virtual track of exprs reads an in-memory value source
    (chrom, start, end, value) in the calling thread, so the C++ scan evaluates it as any
    DataFrame value source; the registry is not changed. Yields the iterator to scan: the given
    one, or the implicit one when it is None.

    On a bin-size iterator (or none) the source holds the model's bins on the chromosome grid
    over the scope extended by the virtual track's shifts; on an intervals iterator it holds the
    bins of each frame (iterator interval cut by the scope, shifted), cut to the frame. A
    function source holds its values on those intervals. ``canonic_scope``: the query merges an
    overlapping or touching scope, as the aggregating functions do.

    When the shifted iterator intervals of a virtual track overlap, one source cannot hold the
    values of both; its entry stays a model or function entry (with a ``runs`` cache shared in
    this call), which sends the query to the Python path and :func:`frame_values`.

    Virtual tracks that share a model, stride, shifts and (on a bin-size iterator) offset share
    one plan of windows; a virtual track with edits takes the windows that touch none of them
    from the plan's reference run, and only the others are scored on edited sequence
    (:func:`run_plan`). When one of them goes to the Python path on an intervals iterator, those
    that :func:`frame_values` can evaluate go with it and share its run.

    ``row_tables``: the query gives each row of its iterator once, numbered by its position (gextract
    with the iterator as its intervals), so a virtual track whose edits address iterator rows
    can be evaluated: its entry stays a model entry with the literal edits of this query
    (``row_edits``), and :func:`frame_values` reads each frame with the edits of its row. Such a
    virtual track is an error otherwise.
    """
    import pandas as pd

    from . import _shared
    from .extract import _implicit_iterator, _is_2d_intervals, _maybe_load_intervals_set
    from .intervals import gintervals_all

    names = _computed_vtracks(exprs)
    if not names:
        yield iterator
        return
    from . import _vt_edits

    reg = _shared._VTRACKS
    row_edits = {}
    for name in names:
        cfg = dict.__getitem__(reg, name)
        if _vt_edits.by_row(cfg):
            if not row_tables:
                raise _vt_edits.rows_unsupported(name)
            row_edits[name] = _vt_edits.query_rows(name, cfg, intervals, iterator)
    scope = gintervals_all() if intervals is None else _maybe_load_intervals_set(intervals)
    if not isinstance(scope, pd.DataFrame) or _is_2d_intervals(scope) or (
            isinstance(iterator, pd.DataFrame) and _is_2d_intervals(iterator)):
        raise ValueError(f"Virtual track {names[0]}: a model or function source needs a 1D scope "
                         f"and iterator")
    if iterator is None:
        iterator = _implicit_iterator(exprs)
    scope = _shared._with_canonical_chroms(scope)
    with warnings.catch_warnings():     # the query's own preprocessing of the iterator warns
        warnings.simplefilter("ignore")
        pieces, it, _ = _shared._preprocess_intervals_iterator(scope, iterator, canonic_scope=canonic_scope)
    grid = isinstance(it, numbers.Real) and not isinstance(it, (bool, np.bool_)) and float(it) > 0
    if grid and canonic_scope and len(pieces) > 1:
        pieces = _shared._canonic_scope(pieces)     # the scan iterates the merged scope

    genome = gintervals_all()
    chrom_names = [str(c) for c in genome["chrom"]]
    chrom_size = genome["end"].to_numpy(dtype=np.int64)
    cidx = {c: i for i, c in enumerate(chrom_names)}

    def chrom_idx(chroms) -> np.ndarray:
        try:
            return np.array([cidx[str(c)] for c in chroms], dtype=np.int64)
        except KeyError as exc:
            raise ValueError(f"Chromosome {exc.args[0]} does not exist in the database") from None

    pc = chrom_idx(pieces["chrom"])
    ps = pieces["start"].to_numpy(dtype=np.int64)
    pe = pieces["end"].to_numpy(dtype=np.int64)

    cfgs = {name: dict.__getitem__(reg, name) for name in names}
    for name, literal in row_edits.items():
        cfgs[name] = {**cfgs[name], "row_edits": literal}
    if grid:
        it = int(it)    # a bin size, as the scan reads it
    if grid and any(cfg["kind"] == "function" for cfg in cfgs.values()):
        # the rows the scan gives: bins of the chromosome grid cut to each scope piece (merged
        # with canonic_scope, as the scan merges them)
        hi = np.minimum(pe, chrom_size[pc])
        lo = np.minimum(ps, hi)
        owner, k = _ranges(lo // it, -(-hi // it) - lo // it)
        ic = pc[owner]
        is_, ie = np.maximum(k * it, lo[owner]), np.minimum((k + 1) * it, hi[owner])
    else:
        ic, is_, ie = pc, ps, pe

    none = pd.DataFrame({"chrom": pd.Series([], dtype=object), "start": pd.Series([], dtype=np.int64),
                         "end": pd.Series([], dtype=np.int64), "value": pd.Series([], dtype=np.float64)})
    if not len(ic):     # nothing to evaluate
        cfgs = {}
    # plan every model run (one per model, stride, shifts and offset) before running any
    geometry: dict[int, tuple[int, int, int, int]] = {}
    plans: dict[tuple, Any] = {}
    python: set[str] = set()    # overlapping frames: evaluated per frame by frame_values
    run_of: dict[str, tuple] = {}
    calls: dict[str, pd.DataFrame] = {}
    for name, cfg in cfgs.items():
        ss, es = int(cfg.get("sshift") or 0), int(cfg.get("eshift") or 0)
        if cfg["kind"] == "function":   # its rows: the iterator intervals the scan produces, shifted
            fc, fs, fe = ic, is_ + ss, ie + es
            if name in row_edits or _overlap(fc, fs, fe):   # called by frame_values, with the rows' edits
                python.add(name)
                continue
            fs, fe = np.maximum(fs, 0), np.minimum(fe, chrom_size[fc])
            k = fe > fs
            order = np.lexsort((fs[k], fc[k]))
            c, s, e = fc[k][order], fs[k][order], fe[k][order]
            calls[name] = pd.DataFrame({"chrom": np.array(chrom_names, dtype=object)[c], "start": s, "end": e})
            continue
        fc, fs, fe = pc, ps + ss, pe + es
        fs, fe = np.maximum(fs, 0), np.minimum(fe, chrom_size[fc])     # as frame_values cuts them
        k = fe > fs
        fc, fs, fe = fc[k], fs[k], fe[k]
        model = cfg["src"]
        if id(model) not in geometry:
            geometry[id(model)] = model_geometry(model, name)
        seq_len, bin_size, bins, span = geometry[id(model)]
        stride = resolve_stride(cfg, span, bin_size, name)
        offset = resolve_offset(cfg, stride, bin_size, name) if grid else 0     # frames have no grid
        key = run_of[name] = (id(model), stride, ss, es, offset)
        if name in row_edits or (not grid and _overlap(fc, fs, fe)):
            python.add(name)    # a frame of its own per iterator row, each with its row's edits
        if key in plans:
            continue
        if grid:
            w = plan_grid(fc, fs, fe, chrom_size, seq_len, span, stride, bin_size, offset)
            b = bins_of(w, span, bin_size, chrom_size)
        else:
            w, _, b = _frame_bins(fc, fs, fe, chrom_size, geometry[id(model)], stride)
        _check_bins(name, len(b[0]))
        plans[key] = [model, w, b, bins, None,
                      _tails(fc, fs, fe, chrom_size, bin_size, None if grid else b[5], offset)]

    # a run with a virtual track on the Python path takes there the others that can be evaluated
    # there (frame_values: its funcs, no filter), so that the run's windows are scored once
    with_python = {run_of[name] for name in python if name in run_of}
    if not grid:
        for name, key in run_of.items():
            flt = cfgs[name].get("filter")
            if (key in with_python and str(cfgs[name].get("func") or "avg").lower() in _FRAME_FUNCS
                    and (flt is None or (isinstance(flt, pd.DataFrame) and not len(flt)))):
                python.add(name)

    entries = {name: _overlay_entry(dict.__getitem__(reg, name), none) for name in names if name not in cfgs}
    for name, rows in calls.items():
        values = function_values(name, source_function(name, cfgs[name], rows), rows)
        entries[name] = _overlay_entry(cfgs[name], rows.assign(value=values))
    # the virtual tracks of each run on each path: their head and their edits
    users: dict[tuple, dict[str, tuple]] = {}
    for name, key in run_of.items():
        users.setdefault((name in python, key), {})[name] = (
            head_index(cfgs[name], name), vtrack_edits(name, cfgs[name], chrom_names, chrom_size))
    # model runs (and geometry) shared by the Python path's virtual tracks
    runs: dict[tuple, Any] = {("geometry", k): v for k, v in geometry.items()}
    for name in sorted(python):
        entries[name] = {**cfgs[name], "runs": runs}
        if name in run_of:
            entries[name]["users"] = users[True, run_of[name]]
    for name, key in run_of.items():
        if name in python:
            continue
        plan = plans[key]
        model, w, b, bins, out, (tc, ts, te) = plan
        c, s, e, win, ob, _ = b
        if out is None:
            out = plan[4] = run_plan(model, w, (win, ob), chrom_names, bins, users[False, key], device)
        v = np.r_[np.asarray(out[name], dtype=np.float64), np.full(len(tc), np.nan)]
        c, s, e = np.r_[c, tc], np.r_[s, ts], np.r_[e, te]
        order = np.lexsort((s, c))
        df = pd.DataFrame({"chrom": np.array(chrom_names, dtype=object)[c[order]], "start": s[order],
                           "end": e[order], "value": v[order]})
        entries[name] = _overlay_entry(cfgs[name], df)

    prev = getattr(_shared._VT_OVERLAY, "entries", None)
    _shared._VT_OVERLAY.entries = {**(prev or {}), **entries}
    try:
        yield iterator
    finally:
        _shared._VT_OVERLAY.entries = prev


def _tails(fc, fs, fe, chrom_size, bin_size: int, frame_of_bin: np.ndarray | None, offset: int = 0):
    """NaN intervals for the overlay where a row would otherwise have no bin, so it has no value
    for any func (nearest included) instead of the nearest bin elsewhere: on a bin-size iterator
    (``frame_of_bin`` None) each scoped chromosome past its end rounded down to a whole bin, and
    before the grid's first window (``offset``); on an intervals iterator each whole frame
    without a kept bin (``frame_of_bin``: the frame of each kept bin). Returns (chrom, start,
    end)."""
    if frame_of_bin is None:
        c = np.unique(fc)
        whole = chrom_size[c] // bin_size * bin_size
        s = np.r_[whole, np.zeros_like(whole)]
        e = np.r_[chrom_size[c], np.minimum(whole, offset)]
        c = np.r_[c, c]
        k = e > s
        return c[k], s[k], e[k]
    k = np.ones(len(fc), dtype=bool)
    k[np.asarray(frame_of_bin, dtype=np.int64)] = False
    return fc[k], fs[k], fe[k]


def _overlay_entry(cfg: dict, src) -> dict[str, Any]:
    """The registry entry of a model or function virtual track as a DataFrame value source (the
    values already hold a model's edits)."""
    drop = {"kind", "head", "head_name", "stride", "offset", "edits", "edits_by", "anchor"}
    return {**{k: v for k, v in cfg.items() if k not in drop}, "src": src}


def _covered(fc, fs, fe, flt, chrom_names) -> np.ndarray:
    """Per frame, how many of its bases the filter (merged intervals) covers."""
    import pandas as pd

    from . import _shared

    flt = _shared._with_canonical_chroms(flt)
    k = np.asarray(pd.Index(chrom_names).get_indexer(flt["chrom"].astype(str)), dtype=np.int64)
    a = (k << 40) + flt["start"].to_numpy(dtype=np.int64)
    b = (k << 40) + flt["end"].to_numpy(dtype=np.int64)
    order = np.argsort(a[k >= 0], kind="stable")
    a, b = a[k >= 0][order], b[k >= 0][order]
    cum = np.r_[0, np.cumsum(b - a)]

    def before(x):      # covered bases before position x
        j = np.searchsorted(b, x, side="right")     # intervals ending at or before x
        part = np.where(j < len(a), x - a[np.minimum(j, len(a) - 1)], 0) if len(a) else 0
        return cum[j] + np.maximum(part, 0)
    res: np.ndarray = before((fc << 40) + fe) - before((fc << 40) + fs)
    return res


_FRAME_FUNCS = {"avg", "mean", "sum", "min", "max", "nearest", "stddev", "std", "first", "last",
                "exists", "size"}


def _reduce_frames(func: str, v: np.ndarray, g: np.ndarray, n: int) -> np.ndarray:
    """func over the values ``v`` of each frame ``g`` (0..n-1; within a frame by start), as the
    C++ scan reduces an in-memory value source: NaN skipped, each bin counted once, float32."""
    keep = ~np.isnan(v)
    v, g = v[keep].astype(np.float32), g[keep]
    order = np.argsort(g, kind="stable")
    v, g = v[order], g[order]
    cnt = np.bincount(g, minlength=n)
    if func == "exists":
        return (cnt > 0).astype(np.float64)
    if func == "size":
        return cnt.astype(np.float64)
    out = np.full(n, np.nan)
    if not len(v):
        return out
    first = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    k = cnt[g[first]]
    if func == "first":
        r = v[first]
    elif func == "last":
        r = v[first + k - 1]
    elif func == "min":
        r = np.minimum.reduceat(v, first)
    elif func == "max":
        r = np.maximum.reduceat(v, first)
    else:
        v64 = v.astype(np.float64)
        total = np.add.reduceat(v64, first)
        if func == "sum":
            r = total
        elif func in ("stddev", "std"):
            dev = v64 - np.repeat(total / k, k)
            m2 = np.add.reduceat(dev * dev, first)
            r = np.where(k > 1, np.sqrt(m2 / np.maximum(k - 1, 1)), np.nan)
        else:   # avg, mean, nearest: a frame with bins has its nearest value in them
            r = total / k
    out[g[first]] = np.asarray(r, dtype=np.float32)
    return out


def frame_values(name: str, cfg: dict, intervals,
                 subs: tuple[np.ndarray, np.ndarray] | None = None, rows=None) -> np.ndarray:
    """Values of a model or function virtual track on the given intervals, on the Python path.

    Each interval, shifted by the virtual track's ``sshift`` and ``eshift`` and cut to the
    chromosome, is a frame. A function source is called once on the frames (with its edits, if it
    has any: :func:`source_function`). A model's windows are
    planned per frame (:func:`plan_frames`), its bins cut to their own frame and reduced per frame
    with ``func`` as the C++ scan reduces an in-memory value source. Model runs are shared through
    ``cfg["runs"]`` (one per model, stride, shifts and frames).

    ``subs`` (``gextract_variants``, a function source only) gives one substitution per
    interval, a position and a base code (0..3; ``NO_SUB`` for none). The function is called as
    ``f(frames)`` on the frames with no substitution and as ``f(frames, variants=df)`` on the
    others, ``df`` row-aligned with them (``chrom``, ``start`` the 0-based position, ``ref`` and
    ``alt``).

    A model's run is :func:`run_plan` over ``cfg["users"]``, the virtual tracks that share it
    (this one alone if not set), so one with edits scores only the windows of the frames that
    touch an edit on edited sequence.

    ``rows`` gives the iterator row (0-based) of each interval, for the virtual tracks whose
    edits address iterator rows: the windows of a frame are read with the edits of its row, and
    a function gets, for each frame, the edits of its row.
    ``gextract_variants`` gives a model its substitutions this way, each a one-base edit of its
    row, with ``cfg["one_run"]``: every virtual track of ``users`` has these edits, and the run is
    :func:`run_rows`.
    """
    import pandas as pd

    from . import _vt_edits
    from .intervals import gintervals_all

    if subs is not None:
        _vt_edits.refuse(name, cfg)     # a substitution is not applied over edits
    func = str(cfg.get("func") or "avg").lower()
    if cfg["kind"] == "model" and func not in _FRAME_FUNCS:
        raise NotImplementedError(
            f"Virtual track {name}: function '{func}' is not supported for a model source on "
            f"overlapping intervals; use one of {', '.join(sorted(_FRAME_FUNCS))}")
    flt = cfg.get("filter")
    if flt is not None and isinstance(flt, pd.DataFrame) and len(flt) == 0:
        flt = None
    if flt is not None and cfg["kind"] == "model":
        raise NotImplementedError(
            f"Virtual track {name}: a filter is not supported for a model source on overlapping "
            f"shifted iterator intervals or in gextract_variants")
    genome = gintervals_all()
    chrom_names = np.array([str(c) for c in genome["chrom"]], dtype=object)
    chrom_size = genome["end"].to_numpy(dtype=np.int64)
    c = pd.Index(chrom_names).get_indexer(intervals["chrom"].astype(str))
    if (c < 0).any():
        raise ValueError(f"Chromosome {intervals['chrom'].to_numpy()[c < 0][0]} does not exist "
                         f"in the database")
    c = c.astype(np.int64)
    ss, es = int(cfg.get("sshift") or 0), int(cfg.get("eshift") or 0)
    s = np.maximum(intervals["start"].to_numpy(dtype=np.int64) + ss, 0)
    e = np.minimum(intervals["end"].to_numpy(dtype=np.int64) + es, chrom_size[c])
    ok = e > s
    fc, fs, fe = c[ok], s[ok], e[ok]
    out = np.full(len(intervals), np.nan)
    if not ok.any():
        return out
    if cfg["kind"] == "function":
        frames_df = pd.DataFrame({"chrom": chrom_names[fc], "start": fs, "end": fe})
        if subs is None:
            owner = None if rows is None else _i64(rows)[ok]
            values = function_values(name, source_function(name, cfg, frames_df, owner), frames_df)
        else:
            values = np.empty(len(frames_df))
            base = _i64(subs[1])[ok]
            plain = base == NO_SUB
            if plain.any():
                values[plain] = function_values(name, cfg["src"], frames_df[plain].reset_index(drop=True))
            if not plain.all():
                from .sequence import gseq_extract

                edited = frames_df[~plain].reset_index(drop=True)
                pos = _i64(subs[0])[ok][~plain]
                ref = gseq_extract(pd.DataFrame({"chrom": edited["chrom"], "start": pos, "end": pos + 1}))
                df = pd.DataFrame({"chrom": edited["chrom"], "start": pos,
                                   "ref": [r.upper() for r in ref],
                                   "alt": np.array(list("ACGT"))[base[~plain]]})
                values[~plain] = function_values(name, functools.partial(cfg["src"], variants=df), edited)
        if flt is not None:     # as the scan: no value on a frame the filter covers whole
            values[_covered(fc, fs, fe, flt, chrom_names) >= fe - fs] = np.nan
        out[ok] = values.astype(np.float32)
        return out
    runs = cfg.get("runs")
    runs = {} if runs is None else runs
    model = cfg["src"]
    geometry = runs.get(("geometry", id(model)))
    if geometry is None:
        geometry = runs["geometry", id(model)] = model_geometry(model, name)
    stride = resolve_stride(cfg, geometry[3], geometry[1], name)
    key = (id(model), stride, ss, es)
    frames: tuple[np.ndarray, ...] = (fc, fs, fe)
    users = cfg.get("users")
    if users is None:
        users = {name: (head_index(cfg, name), vtrack_edits(name, cfg, chrom_names, chrom_size))}
    by_row = [ed for _, ed in users.values() if ed is not None and ed[1] is True]
    sig: tuple = ()
    if rows is not None:
        frames += (_i64(rows)[ok],)
        sig = tuple(_edits_key(ed) for ed in by_row)    # the edits the run was made with
    elif by_row:
        raise _vt_edits.rows_unsupported(name)
    run = runs.get(key)
    if run is None or len(run[0]) != len(frames) or name not in run[2] or run[3] != sig or not all(
            np.array_equal(a, b) for a, b in zip(run[0], frames, strict=True)):
        runs.pop(key, None)     # release the previous run's output before scoring
        run = None
        w, frame, b = _frame_bins(fc, fs, fe, chrom_size, geometry, stride)
        _check_bins(name, len(b[0]))
        if rows is not None:    # a window has the edits of its frame's row
            owner = frames[3][frame]
            users = {n: (h, (ed[0], owner, ed[2]) if ed is not None and ed[1] is True else ed)
                     for n, (h, ed) in users.items()}
        plan = run_rows if cfg.get("one_run") else run_plan
        run = runs[key] = (frames, b, plan(model, w, (b[3], b[4]), list(chrom_names), geometry[2], users),
                           sig)
    _, b, values, _ = run
    out[ok] = _reduce_frames(func, np.asarray(values[name], dtype=np.float64), b[5], len(fc))
    return out
