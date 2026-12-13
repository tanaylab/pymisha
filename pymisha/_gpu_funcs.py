"""The ``device=`` argument of the track expression functions: values computed with torch.

gextract, gscreen, gsummary, gquantiles, gdist, gcor, glookup, gpartition and gtrack_create
take ``device=``. The expressions are evaluated by :mod:`pymisha._gpu` (the evaluator of
:func:`gextract_torch`) over the function's iterator, a piece of about ``_gpu._MAX_BINS``
iterator intervals at a time, and each piece is fed to the function's reduction on the device.
Only the result goes back to the CPU.

The scope is handled as the CPU functions handle it: gscreen, gsummary, gquantiles, gdist, gcor
and gpartition merge overlapping and touching scope intervals first (as misha does), gextract
and glookup keep every scope interval and report it in ``intervalID``.

``CONFIG['max_data_size']`` limits the results as on the CPU in one process: the rows of
gextract, gscreen and glookup, the bins of gdist and the pairs of gcor's "spearman.exact" (a
larger result raises the CPU's error).

Differences from the CPU functions, which the tests check:

- sums (gsummary's Sum, Mean and Std dev, gcor's statistics) are taken in another order, so
  they agree within float64 rounding, not to the last bit;
- gquantiles is exact; the CPU estimates the quantiles from a random sample when there are more
  values than ``CONFIG['max_data_size']`` (per process when multitasking);
- gcor's "spearman" ranks all the values, as "spearman.exact" does, whatever their number; the
  CPU estimates the ranks from a sample when there are more values than
  ``CONFIG['max_data_size']``.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ._gpu import _iterator_arg, _rows, resident

_SUMMARY_INDEX = ["Total intervals", "NaN intervals", "Min", "Max", "Sum", "Mean", "Std dev"]


def _check_size(n: int, name: str = "Result", unit: str = "records", reached: bool = True) -> None:
    """The CPU's error for a result of n records over CONFIG['max_data_size']. reached: n is the
    number reached so far, and the error, as the CPU's, gives one more than the limit."""
    from ._shared import _check_result_size

    _check_result_size(n, name, unit, reached)


def _resident(device: Any):
    r = resident(device)
    r.new_call()
    return r


def user_vars(exprs: list[str], vars: dict[str, Any] | None) -> dict[str, Any]:
    """The variables of ``vars`` that the expressions name, as gextract resolves them. Only
    numbers (and booleans) can be used on the device; any other value raises."""
    if not vars:
        return {}
    from . import _shared
    from .expr import _parse_expr_vars, _resolve_user_vars

    tracks, vtracks = _shared._track_names_set(), set(_shared._VTRACKS)
    out: dict[str, Any] = {}
    for e in exprs:
        out.update(_resolve_user_vars(_parse_expr_vars(e, tracks, vtracks)[0], vars))
    for k, v in out.items():
        # kept as given: numpy computes with the type of a numpy bool or a 0-d array
        num = isinstance(v, (bool, int, float, np.bool_, np.integer, np.floating)) or \
            (isinstance(v, np.ndarray) and v.ndim == 0 and v.dtype.kind in "biuf")
        if not num:
            raise NotImplementedError(f"vars: {k} is a {type(v).__name__}; only numbers are supported "
                                      "with device=")
    return out


def _scope(intervals: Any, canonic: bool) -> pd.DataFrame:
    """The scope as a DataFrame (the whole genome for None), its strand column checked as R
    checks it; with canonic, sorted and with overlapping and touching intervals merged, as
    misha's aggregating functions take it."""
    from ._shared import _canonic_scope, _check_intervals_strand
    from .intervals import gintervals_all, gintervals_load

    if intervals is None:
        intervals = gintervals_all()
    elif isinstance(intervals, str):
        intervals = gintervals_load(intervals)
    if not isinstance(intervals, pd.DataFrame) or "chrom1" in intervals.columns:
        raise NotImplementedError("only 1D intervals are supported with device=")
    _check_intervals_strand(intervals)
    if canonic and len(intervals) > 1:
        intervals = _canonic_scope(intervals)
    return intervals


def _scanner_iterator(exprs: list[str], iterator: Any) -> Any:
    """The iterator of the functions that scan an expression in C++ (gscreen, gsummary,
    gquantiles, gdist, gtrack_create) for iterator=None: as gextract's when the expressions name
    no track or no virtual track; otherwise the scanner's implicit iterator of the expressions,
    not the sources of their virtual tracks."""
    if iterator is not None:
        return iterator
    import os

    from . import _shared
    from .expr import _parse_expr_vars
    from .extract import _build_vtracks_dict, _can_vtracks_use_cpp, _check_dense_bin_sizes
    from .tracks import _track_dir

    tracks: set[str] = set()
    vtracks: set[str] = set()
    for e in exprs:
        _, t, v, _ = _parse_expr_vars(e, _shared._track_names_set(), set(_shared._VTRACKS))
        tracks.update(t)
        vtracks.update(v)
    if not tracks or not vtracks:
        return None
    _check_dense_bin_sizes(exprs, vtracks)
    if _can_vtracks_use_cpp(vtracks):
        it = _shared._pymisha.pm_implicit_iterator(list(exprs), _build_vtracks_dict(vtracks))
    else:
        it = _shared._pymisha.pm_implicit_iterator(list(tracks))
    if isinstance(it, str):     # a track directory: its name
        real = os.path.realpath(it)
        it = next((t for t in sorted(tracks) if os.path.realpath(str(_track_dir(t))) == real), it)
    return it


def pieces(r, exprs: list[str], intervals: Any, iterator: Any, *, canonic: bool,
           raw: bool = False, uvars: dict[str, Any] | None = None, scanner: bool = False):
    """Yield (chrom, start, end, intervalID, [values per expression]) tensors over the iterator
    intervals, in gextract's order, about _gpu._MAX_BINS intervals at a time. scanner: the
    implicit iterator of the C++ scan (see _scanner_iterator), else gextract's."""
    scope = _scope(intervals, canonic)
    iterator = _iterator_arg(iterator)
    if scanner:
        iterator = _scanner_iterator(exprs, iterator)
    if iterator is None and len(scope) == 0:
        # no rows; the iterator's checks, as for a scope that is not empty
        from .extract import _implicit_iterator

        _implicit_iterator(exprs)
        return
    for c, s, e, iid in _rows(r, exprs, scope, iterator):
        if len(c) == 0:
            continue
        yield c, s, e, iid, [r.eval(x, c, s, e, raw=raw, user_vars=uvars) for x in exprs]


def _names(r) -> np.ndarray:
    return np.asarray(r.names, dtype=object)


def _not_logical(expr: str) -> Exception:
    from ._shared import _pymisha

    err: Exception = _pymisha.error(f'Expression "{expr}" does not produce a logical result')
    return err


# --------------------------------------------------------------------------- gextract

def colnames(exprs: list[str], names: list[str] | None) -> list[str]:
    """Value column names as gextract gives them: the names given, as given; without them the
    expressions, a name taken twice (or a coordinate's) with "_" appended."""
    if names is not None:
        return list(names)
    used = {"chrom", "start", "end"}
    out = []
    for n in exprs:
        while n in used:
            n += "_"
        used.add(n)
        out.append(n)
    return out


def extract_frames(exprs: list[str], intervals: Any, iterator: Any, names: list[str], device: Any,
                   uvars: dict[str, Any], limit: bool = False):
    """gextract's rows, a DataFrame per piece of iterator intervals. limit: CONFIG['max_data_size']
    limits the rows."""
    r = _resident(device)
    n = 0
    for c, s, e, iid, vals in pieces(r, exprs, intervals, iterator, canonic=False, uvars=uvars):
        n += len(c)
        if limit:
            _check_size(n, unit="rows")
        cols = [_names(r)[c.cpu().numpy()], s.cpu().numpy(), e.cpu().numpy(),
                *(v.cpu().numpy() for v in vals), iid.cpu().numpy()]
        # by position: a value column may repeat a name, as on the CPU
        out = pd.DataFrame(dict(enumerate(cols)))
        out.columns = pd.Index(["chrom", "start", "end", *names, "intervalID"])
        yield out


def extract(exprs: list[str], intervals: Any, iterator: Any, names: list[str], device: Any,
            uvars: dict[str, Any]) -> pd.DataFrame | None:
    parts = list(extract_frames(exprs, intervals, iterator, names, device, uvars, limit=True))
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------- gscreen

def screen(expr: str, intervals: Any, iterator: Any, device: Any, uvars: dict[str, Any]) -> pd.DataFrame | None:
    """The iterator intervals where expr is True, runs of touching ones merged, as gscreen."""
    r = _resident(device)
    torch = r.torch
    cs: list[np.ndarray] = []
    ss: list[np.ndarray] = []
    es: list[np.ndarray] = []
    last_kept = False      # whether the last iterator interval of the previous piece was True
    n = 0
    for c, s, e, _, (v,) in pieces(r, [expr], intervals, iterator, canonic=True, scanner=True, raw=True, uvars=uvars):
        if v.dtype != torch.bool:
            raise _not_logical(expr)
        k = v.nonzero()[:, 0]
        if len(k) == 0:
            last_kept = False
            continue
        kc, ks, ke = c[k], s[k], e[k]
        # a run continues while the next interval is the next row, on the same chromosome, touching
        new = torch.ones(len(k), dtype=torch.bool, device=r.device)
        new[1:] = (k[1:] != k[:-1] + 1) | (kc[1:] != kc[:-1]) | (ks[1:] != ke[:-1])
        first = new.nonzero()[:, 0]
        last = torch.cat([first[1:] - 1, first.new_tensor([len(k) - 1])])
        rc, rs, re_ = kc[first].cpu().numpy(), ks[first].cpu().numpy(), ke[last].cpu().numpy()
        if last_kept and int(k[0]) == 0 and cs and cs[-1][-1] == rc[0] and es[-1][-1] == rs[0]:
            es[-1][-1] = re_[0]          # the run goes on from the previous piece
            rc, rs, re_ = rc[1:], rs[1:], re_[1:]
        if len(rc):
            cs.append(rc)
            ss.append(rs)
            es.append(re_)
            n += len(rc)
            _check_size(n)
        last_kept = bool(v[-1])
    if not cs:
        return None
    return pd.DataFrame({"chrom": _names(r)[np.concatenate(cs)], "start": np.concatenate(ss),
                         "end": np.concatenate(es)})


# --------------------------------------------------------------------------- gsummary

def summary(expr: str, intervals: Any, iterator: Any, device: Any, uvars: dict[str, Any]) -> pd.Series:
    """gsummary's statistics: the parts' counts, sums, minima, maxima and sums of squared
    deviations, merged pairwise (Chan et al.)."""
    r = _resident(device)
    total = nan = 0.0
    n = 0.0
    sm = mean = m2 = 0.0
    lo, hi = np.inf, -np.inf
    for _, _, _, _, (v,) in pieces(r, [expr], intervals, iterator, canonic=True, scanner=True, uvars=uvars):
        total += len(v)
        x = v[~v.isnan()]
        nan += len(v) - len(x)
        if not len(x):
            continue
        nc = float(len(x))
        sc = float(x.sum())
        mc = sc / nc
        m2c = float(((x - mc) ** 2).sum())
        lo, hi = min(lo, float(x.min())), max(hi, float(x.max()))
        if n == 0:
            mean, m2 = mc, m2c
        else:
            d = mc - mean
            m2 += m2c + d * d * n * nc / (n + nc)
            mean += d * nc / (n + nc)
        n += nc
        sm += sc
    if n == 0:
        vals = [total, nan, np.nan, np.nan, np.nan, np.nan, np.nan]
    else:
        sd = np.sqrt(max(m2, 0.0) / (n - 1)) if n > 1 and not np.isnan(m2) else np.nan
        vals = [total, nan, lo, hi, sm, sm / n, sd]
    return pd.Series(vals, index=_SUMMARY_INDEX, dtype=float)


# --------------------------------------------------------------------------- gquantiles

def quantiles(expr: str, pct: np.ndarray, intervals: Any, iterator: Any, device: Any,
              uvars: dict[str, Any]) -> np.ndarray:
    """Exact quantiles of the non-NaN values: (N - 1) * p interpolated linearly, as gquantiles
    computes them when the values fit CONFIG['max_data_size']. The values are held on the
    device and sorted there (see the docstring of gquantiles for the memory)."""
    r = _resident(device)
    torch = r.torch
    parts = [v[~v.isnan()] for _, _, _, _, (v,) in pieces(r, [expr], intervals, iterator, canonic=True, scanner=True,
                                                         uvars=uvars)]
    x = torch.cat(parts) if parts else torch.empty(0, dtype=torch.float64, device=r.device)
    del parts
    if not len(x):
        return np.full(pct.shape, np.nan)
    x = torch.sort(x).values      # the unsorted values are freed once sorted
    idx = (len(x) - 1) * np.clip(pct, 0.0, 1.0)
    i1, i2 = np.floor(idx).astype(np.int64), np.ceil(idx).astype(np.int64)
    w = idx - i1
    v1: np.ndarray = x[torch.as_tensor(i1, device=r.device)].cpu().numpy()
    v2: np.ndarray = x[torch.as_tensor(i2, device=r.device)].cpu().numpy()
    with np.errstate(invalid="ignore"):   # inf * 0 is NaN, as in C++
        q: np.ndarray = v1 * (1.0 - w) + v2 * w
    return q


# --------------------------------------------------------------------------- binning

def bin_index(torch, v, breaks: np.ndarray, include_lowest: bool):
    """The 0-based bin of each value, -1 outside the breaks or NaN, as misha's BinFinder:
    bins (b0, b1], (b1, b2], ...; with include_lowest the first is [b0, b1]. Equal bins
    (equal in float) are found by division, others by binary search, as BinFinder does."""
    b = np.asarray(breaks, dtype=np.float64)
    nb = len(b) - 1
    size = b[1] - b[0]
    if not all(np.float32(b[i] - b[i - 1]) == np.float32(size) for i in range(1, len(b))) \
            or not np.isfinite(size):
        size = 0.0
    if size:
        # by a tensor: CUDA multiplies by the reciprocal of a number, which can cross a break
        div = torch.tensor(size, dtype=torch.float64, device=v.device)
        k = torch.clamp(torch.ceil((v - b[0]) / div).long() - 1, max=nb - 1)
    else:
        bt = torch.as_tensor(b, dtype=torch.float64, device=v.device)
        k = torch.searchsorted(bt, v.contiguous(), right=False) - 1   # b[k] < v <= b[k + 1]
    bad = v.isnan() | (v <= b[0]) | (v > b[-1])
    k = torch.where(bad, -1, k)
    if include_lowest:
        k = torch.where(v == b[0], 0, k)
    return k


def dist(exprs: list[str], breaks: list[np.ndarray], include_lowest: bool, intervals: Any, iterator: Any,
         device: Any, uvars: dict[str, Any]) -> np.ndarray:
    """gdist's counts: an N-d histogram of the iterator intervals whose every value is in a bin."""
    r = _resident(device)
    torch = r.torch
    shape = [len(b) - 1 for b in breaks]
    _check_size(int(np.prod(shape)), "Distribution result", reached=False)
    counts = torch.zeros(int(np.prod(shape)), dtype=torch.int64, device=r.device)
    for _, _, _, _, vals in pieces(r, exprs, intervals, iterator, canonic=True, scanner=True, uvars=uvars):
        flat = torch.zeros(len(vals[0]), dtype=torch.int64, device=r.device)
        ok = torch.ones(len(vals[0]), dtype=torch.bool, device=r.device)
        for v, b, nb in zip(vals, breaks, shape, strict=True):
            k = bin_index(torch, v, b, include_lowest)
            ok &= k >= 0
            flat = flat * nb + k.clamp(min=0)        # C order, as numpy's ravel_multi_index
        counts += torch.bincount(flat[ok], minlength=len(counts))
    out: np.ndarray = counts.cpu().numpy().astype(np.float64).reshape(shape)
    return out


def lookup(table: np.ndarray, exprs: list[str], breaks: list[np.ndarray], include_lowest: bool,
           force_binning: bool, intervals: Any, iterator: Any, device: Any,
           uvars: dict[str, Any]) -> pd.DataFrame | None:
    """glookup's rows: the table value of the bins of the expressions at each iterator interval;
    with force_binning a value below the breaks takes the first bin and one above the last."""
    r = _resident(device)
    torch = r.torch
    flat_table = torch.as_tensor(np.ascontiguousarray(table.ravel(order="F")), dtype=torch.float64,
                                 device=r.device)
    out = []
    n = 0
    for c, s, e, iid, vals in pieces(r, exprs, intervals, iterator, canonic=False, uvars=uvars):
        n += len(c)
        _check_size(n)
        idx = torch.zeros(len(c), dtype=torch.int64, device=r.device)
        ok = torch.ones(len(c), dtype=torch.bool, device=r.device)
        mult = 1
        for v, b in zip(vals, breaks, strict=True):
            k = bin_index(torch, v, b, include_lowest)
            if force_binning:
                k = torch.where((k < 0) & ~v.isnan(), torch.where(v <= float(b[0]), 0, len(b) - 2), k)
            ok &= k >= 0
            idx += k.clamp(min=0) * mult
            mult *= len(b) - 1
        value = torch.where(ok, flat_table[idx.clamp(max=len(flat_table) - 1)], float("nan"))
        out.append(pd.DataFrame({"chrom": _names(r)[c.cpu().numpy()], "start": s.cpu().numpy(),
                                 "end": e.cpu().numpy(), "value": value.cpu().numpy(),
                                 "intervalID": iid.cpu().numpy()}))
    if not out:
        return None
    return out[0] if len(out) == 1 else pd.concat(out, ignore_index=True)


def partition(expr: str, breaks: np.ndarray, include_lowest: bool, intervals: Any, iterator: Any,
              device: Any, uvars: dict[str, Any]) -> pd.DataFrame | None:
    """gpartition's rows: the iterator intervals whose value is in a bin, with the 1-based bin,
    a run of touching intervals in one bin merged."""
    r = _resident(device)
    torch = r.torch
    cs: list[np.ndarray] = []
    ss: list[np.ndarray] = []
    es: list[np.ndarray] = []
    bs: list[np.ndarray] = []
    last_kept = False
    for c, s, e, _, (v,) in pieces(r, [expr], intervals, iterator, canonic=True, uvars=uvars):
        b = bin_index(torch, v, breaks, include_lowest)
        k = (b >= 0).nonzero()[:, 0]
        if len(k) == 0:
            last_kept = False
            continue
        kc, ks, ke, kb = c[k], s[k], e[k], b[k]
        new = torch.ones(len(k), dtype=torch.bool, device=r.device)
        new[1:] = (k[1:] != k[:-1] + 1) | (kc[1:] != kc[:-1]) | (ks[1:] != ke[:-1]) | (kb[1:] != kb[:-1])
        first = new.nonzero()[:, 0]
        last = torch.cat([first[1:] - 1, first.new_tensor([len(k) - 1])])
        rc, rs, re_ = kc[first].cpu().numpy(), ks[first].cpu().numpy(), ke[last].cpu().numpy()
        rb = kb[first].cpu().numpy() + 1
        if (last_kept and int(k[0]) == 0 and cs and cs[-1][-1] == rc[0] and es[-1][-1] == rs[0]
                and bs[-1][-1] == rb[0]):
            es[-1][-1] = re_[0]
            rc, rs, re_, rb = rc[1:], rs[1:], re_[1:], rb[1:]
        if len(rc):
            cs.append(rc)
            ss.append(rs)
            es.append(re_)
            bs.append(rb)
        last_kept = bool(b[-1] >= 0)
    if not cs:
        return None
    return pd.DataFrame({"chrom": _names(r)[np.concatenate(cs)], "start": np.concatenate(ss),
                         "end": np.concatenate(es), "bin": np.concatenate(bs).astype(np.int64)})


# --------------------------------------------------------------------------- gcor

def _pair_values(r, e1: str, e2: str, intervals: Any, iterator: Any, uvars: dict[str, Any]):
    """Yield (x, y) tensors of a gcor pair over its iterator; without one, R's error for two
    expressions that cannot share an implicit iterator."""
    from .summary import _check_cor_pair_iterator

    iterator = _iterator_arg(iterator)
    if iterator is None:
        _check_cor_pair_iterator(e1, e2)
    for *_, (x, y) in pieces(r, [e1, e2], intervals, iterator, canonic=True, uvars=uvars):
        yield x, y


def _ranks_(torch, v):
    """Replace the values of v (float64) by their 1-based ranks, ties given their average rank,
    and return v."""
    srt, order = torch.sort(v)
    _, inv, cnt = torch.unique_consecutive(srt, return_inverse=True, return_counts=True)
    avg = torch.cumsum(cnt, 0).double() - (cnt.double() - 1) / 2
    del cnt
    torch.index_select(avg, 0, inv, out=srt)       # srt now holds the rank of each sorted value
    del inv, avg
    v[order] = srt
    return v


def cor(exprs: list[str], method: str, intervals: Any, iterator: Any, device: Any,
        uvars: dict[str, Any]) -> list[dict[str, float]]:
    """gcor's statistics of each pair (n counts every iterator interval, n.na those where either
    value is NaN): Pearson from the parts' (co)moments merged pairwise; Spearman as the Pearson
    correlation of the ranks (ties averaged) of all the pairs without NaN."""
    r = _resident(device)
    torch = r.torch
    out = []
    for i in range(0, len(exprs), 2):
        nb = nn = 0.0
        if method == "pearson":
            s1 = s2 = m1 = m2 = c11 = c22 = c12 = 0.0
            for x, y in _pair_values(r, exprs[i], exprs[i + 1], intervals, iterator, uvars):
                ok = ~x.isnan() & ~y.isnan()
                nb += len(x)
                x, y = x[ok], y[ok]
                k = float(len(x))
                if not k:
                    continue
                a1, a2 = float(x.sum()), float(y.sum())
                u1, u2 = a1 / k, a2 / k
                dx, dy = x - u1, y - u2
                q11, q22, q12 = float((dx * dx).sum()), float((dy * dy).sum()), float((dx * dy).sum())
                if nn == 0:
                    m1, m2, c11, c22, c12 = u1, u2, q11, q22, q12
                else:
                    d1, d2, w = u1 - m1, u2 - m2, nn * k / (nn + k)
                    c11 += q11 + d1 * d1 * w
                    c22 += q22 + d2 * d2 * w
                    c12 += q12 + d1 * d2 * w
                    m1 += d1 * k / (nn + k)
                    m2 += d2 * k / (nn + k)
                nn += k
                s1 += a1
                s2 += a2
            d: dict[str, float] = {"n": nb, "n.na": nb - nn, "mean1": np.nan, "mean2": np.nan, "sd1": np.nan,
                                   "sd2": np.nan, "cov": np.nan, "cor": np.nan}
            if nn > 0:
                d["mean1"], d["mean2"] = s1 / nn, s2 / nn
            if nn >= 2:
                with np.errstate(invalid="ignore"):
                    sd1 = float(np.sqrt((0.0 if c11 < 0 else c11) / (nn - 1)))
                    sd2 = float(np.sqrt((0.0 if c22 < 0 else c22) / (nn - 1)))
                cov = c12 / (nn - 1)
                d.update(sd1=sd1, sd2=sd2, cov=cov)
                if sd1 > 0 and sd2 > 0:
                    d["cor"] = cov / (sd1 * sd2)
            out.append(d)
            continue
        xs, ys = [], []
        k = 0
        for x, y in _pair_values(r, exprs[i], exprs[i + 1], intervals, iterator, uvars):
            ok = ~x.isnan() & ~y.isnan()
            nb += len(x)
            xs.append(x[ok])
            ys.append(y[ok])
            k += len(xs[-1])
            if method == "spearman.exact":
                _check_size(k)
        empty = torch.empty(0, dtype=torch.float64, device=r.device)
        x = torch.cat(xs) if xs else empty
        del xs
        y = torch.cat(ys) if ys else empty
        del ys
        nn = float(len(x))
        d = {"n": nb, "n.na": nb - nn, "cor": np.nan}
        if nn >= 2:
            # ranks in place of the values, centred in place
            rx, ry = _ranks_(torch, x), _ranks_(torch, y)
            rx -= rx.mean()
            ry -= ry.mean()
            sxx, syy = float(torch.dot(rx, rx)), float(torch.dot(ry, ry))
            if sxx > 0 and syy > 0:
                d["cor"] = float(torch.dot(rx, ry)) / (np.sqrt(sxx) * np.sqrt(syy))
        del x, y
        out.append(d)
    return out


# --------------------------------------------------------------------------- gtrack_create

def track_create(track_dir: Any, expr: str, iterator: Any, device: Any) -> None:
    """Write into track_dir the files of the track gtrack_create makes of expr over the whole
    genome: a Dense track for a bin size iterator (a file per chromosome: the bin size, then a
    float per bin), otherwise a Sparse track of every iterator interval and its value (a file
    per chromosome: -1, then start, end and the float value of each interval)."""
    import struct
    from pathlib import Path

    from ._gpu import _iterator_spec

    r = _resident(device)
    iterator = _scanner_iterator([expr], _iterator_arg(iterator))
    spec = _iterator_spec(r, [expr], iterator)
    d = Path(track_dir)
    d.mkdir(parents=True, exist_ok=True)
    dense = isinstance(spec, int)
    rec = np.dtype([("s", "<i8"), ("e", "<i8"), ("v", "<f4")])
    files: dict[int, Any] = {}
    try:
        for c, s, e, _, (v,) in pieces(r, [expr], None, iterator, canonic=False):
            cn = c.cpu().numpy()
            cut = np.flatnonzero(np.r_[True, cn[1:] != cn[:-1], True])
            vals = v.float().cpu().numpy()
            sn, en = s.cpu().numpy(), e.cpu().numpy()
            for a, b in zip(cut[:-1], cut[1:], strict=True):
                ci = int(cn[a])
                if ci not in files:
                    for f in files.values():
                        f.close()
                    files[ci] = open(d / r.names[ci], "wb")  # noqa: SIM115 - closed below
                    files[ci].write(struct.pack("<i", spec if dense else -1))
                f = files[ci]
                if dense:
                    f.write(vals[a:b].tobytes())
                else:
                    out = np.empty(b - a, rec)
                    out["s"], out["e"], out["v"] = sn[a:b], en[a:b], vals[a:b]
                    f.write(out.tobytes())
    finally:
        for f in files.values():
            f.close()
    from . import _shared
    from .tracks import _db_is_indexed

    # a chromosome without intervals: a file of the header alone, none in an indexed database
    if not dense and not _db_is_indexed(_shared._GROOT):
        for ci, name in enumerate(r.names):
            if ci not in files:
                (d / name).write_bytes(struct.pack("<i", -1))
