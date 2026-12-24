"""Virtual track functions of pymisha._gpu beyond the plain reducers: positions, weighted.sum,
global percentiles, intervals sources (distance, distance.center, distance.edge, coverage,
neighbor.count) and Array tracks.

The rules follow src/: GenomeTrackFixedBin, GenomeTrackSparse and GenomeTrackArray for the
functions of a track source, PMIntervalsVtrack for an intervals source, and pymisha/vtracks.py
for the functions under a filter.

An intervals source is held on the device as sorted arrays of starts and ends in genome
coordinates (chromosome offset plus position), and each query is answered with searchsorted.
The distance functions take the nearest source interval; when two source intervals are equally
near and would give different values (equal distances on both sides, or stranded or margin
cases with several equally near intervals), misha's answer depends on its search tree, so those
rows are computed by gextract's own code on the CPU.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

POS_FUNCS = {"max.pos.abs", "max.pos.relative", "min.pos.abs", "min.pos.relative",
             "first.pos.abs", "first.pos.relative", "last.pos.abs", "last.pos.relative",
             "sample.pos.abs", "sample.pos.relative"}
GLOBAL_PERCENTILE_FUNCS = {"global.percentile", "global.percentile.min", "global.percentile.max"}
# computed here from the padded block of items (Resident.reduce)
BLOCK_FUNCS = POS_FUNCS | GLOBAL_PERCENTILE_FUNCS | {"weighted.sum"}
INTERVAL_FUNCS = {"distance", "distance.center", "distance.edge", "coverage", "neighbor.count"}
FUNCS = BLOCK_FUNCS | INTERVAL_FUNCS
# functions that take a filter here, besides those of _gpu._FILTER_FUNCS
FILTER_FUNCS = BLOCK_FUNCS | INTERVAL_FUNCS | {"sample", "lse", "nearest"}
# vtrack keys of an array-slice vtrack (gvtrack_array_slice)
ARRAY_KEYS = {"kind", "slice"}

_ARRAY_TAB = np.dtype([("s", "<i8"), ("e", "<i8"), ("p", "<i8")])
_FLT_MAX = float(np.finfo(np.float32).max)


# --------------------------------------------------------------------------- the item block

def block(r, func: str, t: dict, v, ok, inb, a, b, c, s, e, mask):
    """func over each row of a padded block of items: v (Q, K) values, ok the items read (in the
    row, a value, not masked), inb the items in the row, a and b each item's start and end on
    the chromosome, s and e the row's interval (shifted and cut), mask the filter or None."""
    torch = r.torch
    nan = float("nan")
    n = ok.sum(1)
    Q, K = v.shape
    kk = torch.arange(K, device=v.device).expand(Q, K)
    if func == "lse":           # under a filter: logsumexp of the unmasked values, in double
        w = torch.where(ok, v.double(), -float("inf"))
        return torch.where(n > 0, torch.logsumexp(w, 1), nan)
    if func == "nearest":       # under a filter: the unmasked values' average (vtracks.py)
        return r._finish_parts("avg", v, ok, r._part(c, a, mask))
    if func in GLOBAL_PERCENTILE_FUNCS:
        if func == "global.percentile.min":
            return r._finish("min", None, v, ok)
        if func == "global.percentile.max":
            return r._finish("max", None, v, ok)
        if mask is None:
            return r._finish("avg", None, v, ok)
        vd = torch.where(ok, v.double(), 0.0)
        return torch.where(n > 0, vd.sum(1) / n, nan)     # np.mean of the unmasked values
    A = torch.maximum(a, s[:, None])
    B = torch.minimum(b, e[:, None])
    if func == "weighted.sum":
        if mask is not None:
            ov = (B - A) - _covered(r, c, A, B, mask)
            terms = torch.where(ok, v.double() * ov.double(), 0.0)
            return torch.where(n > 0, terms.sum(1), nan)
        ov = (B - A).double()
        if t["kind"] == "dense":
            # GenomeTrackFixedBin::read_interval_weighted_sum: the first and the last bin by their
            # overlap, the bins between them by the bin size
            cnt = inb.sum(1)
            edge = (kk == 0) | (kk == (cnt - 1)[:, None])
            edges = torch.where(ok & edge, v.double() * ov, 0.0).sum(1)
            inner = torch.where(ok & ~edge, v.double(), 0.0).sum(1)
            return torch.where(n > 0, edges + inner * t["binsize"], nan)
        return torch.where(n > 0, torch.where(ok, v.double() * ov, 0.0).sum(1), nan)
    # positions: an item's start, cut to the interval; under a filter, cut to the unmasked part
    # it is read with (the first it overlaps; for last.pos the last, as vtracks.py's per-part read)
    kind = func.split(".")[0]
    if mask is not None:
        P = _last_part_start(r, c, A, B, mask) if kind == "last" else _first_unmasked(r, c, A, mask)
    else:
        P = A
    if kind == "first":
        j = torch.where(ok, kk, K).amin(1)
    elif kind == "last":
        j = torch.where(ok, kk, -1).amax(1)
    elif kind in ("max", "min"):
        ext = r._finish(kind, None, v, ok).float()
        # the first item holding the extreme (strict comparisons in the C++ loop)
        j = torch.where(ok & (v == ext[:, None]), kk, K).amin(1)
    else:  # sample
        u = torch.rand(Q, generator=r.gen, device=v.device, dtype=torch.float64)
        m = (u * n).long().clamp(max=(n - 1).clamp(min=0))
        j = (ok.cumsum(1) <= m[:, None]).sum(1)
    pos = P.gather(1, j.clamp(0, K - 1)[:, None])[:, 0].double()
    if func.endswith(".relative"):
        pos = pos - s.double()
    return torch.where(n > 0, pos, nan)


def _first_unmasked(r, c, x, mask):
    """The first base at or after x (chromosome coordinates) outside the filter."""
    torch = r.torch
    ms, me = mask
    if len(ms) == 0:
        return x
    base = r.base[c][:, None]
    gx = (x + base).contiguous()
    j = torch.searchsorted(ms, gx, right=True) - 1
    jc = j.clamp(min=0)
    return torch.where((j >= 0) & (me[jc] > gx), me[jc], gx) - base


def _last_part_start(r, c, A, B, mask):
    """For each item cut to [A, B) and not wholly masked: max(A, the start of the unmasked part
    that holds its last unmasked base)."""
    torch = r.torch
    ms, me = mask
    if len(ms) == 0:
        return A
    base = r.base[c][:, None]
    gb = (B - 1 + base).contiguous()
    k = torch.searchsorted(ms, gb, right=True) - 1
    kc = k.clamp(min=0)
    x = torch.where((k >= 0) & (me[kc] > gb), ms[kc] - 1, gb).contiguous()
    k2 = torch.searchsorted(me, x, right=True) - 1
    p = torch.where(k2 >= 0, me[k2.clamp(min=0)], 0) - base
    return torch.maximum(A, p)


def _covered(r, c, A, B, mask):
    """The bp of [A, B) (chromosome coordinates, same shape) that the sorted, disjoint intervals
    of mask (genome coordinates) cover."""
    ms, me = mask
    if len(ms) == 0:
        return r.torch.zeros_like(A)
    base = r.base[c] if A.dim() == 1 else r.base[c][:, None]
    cum = _cumlen(r, mask)
    return _cov_upto(r, ms, me, cum, B + base) - _cov_upto(r, ms, me, cum, A + base)


def _cumlen(r, ivs):
    ms, me = ivs
    return r.torch.cat([ms.new_zeros(1), (me - ms).cumsum(0)])


def _cov_upto(r, ms, me, cum, gx):
    """The bp before gx (genome coordinates) that the sorted, disjoint intervals (ms, me) cover."""
    torch = r.torch
    k = torch.searchsorted(ms, gx.contiguous(), right=True)
    tail = torch.where(k > 0, (me[(k - 1).clamp(min=0)] - gx).clamp(min=0), 0)
    return cum[k] - tail


# --------------------------------------------------------------------------- global percentiles

def global_percentile(r, src: str, stats):
    """The percentile of each statistic among the track's values, by R's percentiles table of the
    track (vtracks._load_pv_table)."""
    from . import vtracks

    out = vtracks._percentile_from_pv_table(stats.cpu().numpy(), *vtracks._load_pv_table(src))
    return r.torch.as_tensor(out, device=r.device)


# --------------------------------------------------------------------------- Array tracks

def parse_array_blobs(track: str, blobs: list) -> dict:
    """The intervals and the (value, column) records of an Array track's chromosomes (format -8,
    see GenomeTrackArray.h), as flat arrays: s, e per interval; v, col per record; nrec records per
    interval; n intervals per chromosome."""
    s, e, nrec, v, col, n = [], [], [], [], [], []
    for b in blobs:
        if b is None or len(b) < 12:
            n.append(0)
            continue
        ipos = int(np.frombuffer(b, "<i8", 1, 4)[0])
        cnt = int(np.frombuffer(b, "<u8", 1, ipos)[0])
        tab = np.frombuffer(b, _ARRAY_TAB, cnt, ipos + 8)
        if cnt and (tab["p"] % 4).any():
            raise NotImplementedError(f"array track {track}: unaligned records are not supported on torch")
        words = np.frombuffer(b, "<u4", len(b) // 4)
        w0 = tab["p"] // 4
        k = words[w0].astype(np.int64)
        first = np.cumsum(k) - k
        at = np.repeat(w0 + 1, k) + 2 * (np.arange(int(k.sum())) - np.repeat(first, k))
        s.append(tab["s"])
        e.append(tab["e"])
        nrec.append(k)
        v.append(words[at].view(np.float32))
        col.append(words[at + 1].astype(np.int64))
        n.append(cnt)
    def cat(x, dt):
        return np.concatenate(x).astype(dt) if x else np.empty(0, dt)
    vals = cat(v, np.float32)
    if np.isnan(vals).any() or np.isinf(vals).any():
        raise NotImplementedError(f"array track {track}: records holding NaN or inf are not supported on torch")
    return {"kind": np.array([2]), "s": cat(s, np.int64), "e": cat(e, np.int64), "nrec": cat(nrec, np.int64),
            "v": vals, "col": cat(col, np.int64), "n": np.array(n, dtype=np.int64)}


def array_tensors(r, a) -> dict:
    """The device tensors of an Array track read by parse_array_blobs."""
    torch, dev = r.torch, r.device
    n = torch.as_tensor(np.asarray(a["n"]), device=dev)
    cidx = torch.repeat_interleave(torch.arange(len(n), device=dev), n)
    nrec = torch.as_tensor(np.asarray(a["nrec"]), device=dev)
    return {"kind": "array",
            "gs": torch.as_tensor(np.asarray(a["s"]), device=dev) + r.base[cidx],
            "ge": torch.as_tensor(np.asarray(a["e"]), device=dev) + r.base[cidx],
            "rv": torch.as_tensor(np.asarray(a["v"]), device=dev),
            "rcol": torch.as_tensor(np.asarray(a["col"]), device=dev),
            "nrec": nrec, "roff": torch.cat([nrec.new_zeros(1), nrec.cumsum(0)]), "views": {}}


def array_view(r, t: dict, cfg: dict | None, name: str | None = None) -> dict:
    """An Array track read as a Sparse one: each interval's value is its records reduced by the
    vtrack's slice (gvtrack_array_slice; by default the average of all columns), as
    GenomeTrackArray::get_sliced_val. With dtype="float16", a slice with values past 65504 (a sum,
    or the FLT_MAX that min and max give an interval without records) raises, as Resident.track
    does for the values of a track."""
    from .vtracks import _array_slice_spec

    spec = _array_slice_spec(cfg) if cfg is not None and cfg.get("kind") == "array_slice" else \
        {"slice": None, "slice_func": "avg"}
    cols = spec.get("slice")
    sfunc = spec["slice_func"]
    if sfunc not in ("avg", "min", "max", "stddev", "sum", "quantile"):
        raise NotImplementedError(f"array slice function {sfunc} is not supported on torch")
    sp = spec.get("slice_percentile")
    pct = min(max(0.5 if sp is None else float(sp), 0.0), 1.0)
    key = (None if cols is None else tuple(cols), sfunc, pct)
    if key not in t["views"]:
        v = _sliced(r, t, None if cols is None else list(cols), sfunc, pct)
        if r.dtype == r.torch.float16:
            fin = v[~r.torch.isnan(v)]
            top = float(fin.abs().max()) if len(fin) else 0.0
            if top > float(r.torch.finfo(r.torch.float16).max):
                what = f"track {name}" if name is not None else "an array track"
                alt = ' or "bfloat16"' if top <= float(r.torch.finfo(r.torch.bfloat16).max) else ""
                raise ValueError(f"the array slice ({sfunc}) of {what} has values up to {top:g}, past "
                                 f'float16\'s 65504; use dtype="float32"{alt}')
        t["views"][key] = {"kind": "sparse", "array": True, "gs": t["gs"], "ge": t["ge"], "off": t["off"],
                           "n": t["n"], "v": v.to(r.dtype)}
    view: dict = t["views"][key]
    return view


def _sliced(r, t, cols, sfunc, pct):
    from ._gpu import _quantile_interpolate

    torch = r.torch
    nan = float("nan")
    nrec, roff, rv, rcol = t["nrec"], t["roff"], t["rv"], t["rcol"]
    all_cols = cols is None
    if all_cols and sfunc == "quantile" and bool((nrec == 0).any()):
        raise NotImplementedError("quantile of all the columns of an array interval without records "
                                  "is not supported on torch")
    out = torch.full((len(nrec),), nan, dtype=torch.float32, device=r.device)
    sel_cols = None if all_cols else torch.as_tensor(sorted(set(cols)), device=r.device)
    for sl, K in r._count_chunks(nrec):
        k = torch.arange(K, device=r.device)
        ns = nrec[sl]
        flat = (roff[:-1][sl][:, None] + k).clamp(max=max(len(rv) - 1, 0))
        ok = k < ns[:, None]
        x = rv[flat].double()
        if not all_cols:
            ok &= torch.isin(rcol[flat], sel_cols)
        N = ok.sum(1)
        xd = torch.where(ok, x, 0.0)
        if sfunc in ("avg", "sum"):
            sm = xd.sum(1)
            r_ = sm / N if sfunc == "avg" else sm
            res = torch.where(N > 0, r_, nan if (sfunc == "avg" or not all_cols) else 0.0)
        elif sfunc in ("min", "max"):
            fill = _FLT_MAX if sfunc == "min" else -_FLT_MAX
            w = torch.where(ok, x, fill)
            res = w.amin(1) if sfunc == "min" else w.amax(1)
            if not all_cols:
                res = torch.where(res == fill, nan, res)
        elif sfunc == "stddev":
            # sums shifted by the first value, as R misha 5.15
            first = torch.where(ok, k, K).amin(1).clamp(max=K - 1)
            shift = x.gather(1, first[:, None])
            d = torch.where(ok, x - shift, 0.0)
            ssum, ssq = d.sum(1), (d * d).sum(1)
            Nd = N.double()
            dev = ssq - ssum * ssum / Nd
            res = torch.where(N > 1, torch.sqrt(dev.clamp(min=0) / (Nd - 1).clamp(min=1)), nan)
        else:  # quantile
            srt = torch.where(ok, x.float(), float("inf")).sort(1).values.double()
            idx = (N - 1).clamp(min=0).double() * pct
            i1, i2 = idx.floor().long(), idx.ceil().long()
            w = idx - i1
            res = _quantile_interpolate(srt.gather(1, i1[:, None])[:, 0], srt.gather(1, i2[:, None])[:, 0], w)
            res = torch.where(N > 0, res, nan)
        out[sl] = res.float()
    if all_cols and sfunc in ("min", "max"):
        empty = nrec == 0
        out = torch.where(empty, _FLT_MAX if sfunc == "min" else -_FLT_MAX, out)
    return out


# --------------------------------------------------------------------------- dispatch

def track_vtrack(r, name: str, cfg: dict, func: str, src: str, c, s, e, s2, e2, mask):
    """A vtrack on a track source (s, e: the iterator intervals; s2, e2: shifted and cut)."""
    t = r.track(src, c)
    if t["kind"] == "array":
        t = array_view(r, t, cfg, src)
    elif cfg.get("kind") == "array_slice":
        raise NotImplementedError(f"vtrack {name}: an array slice of a track that is not an Array track")
    if func in GLOBAL_PERCENTILE_FUNCS:
        if t["kind"] != "dense":
            raise NotImplementedError(f"vtrack {name}: {func} requires a dense track source")
        stats = r.reduce(t, c, s2, e2, func, None, mask, vtrack=True)
        return global_percentile(r, src, stats)
    out = r.reduce(t, c, s2, e2, func, _scalar(cfg.get("params")), mask, vtrack=True)
    if func == "nearest" and mask is not None and t["kind"] == "sparse":
        # no unmasked value: the value nearest to the unmasked parts (vtracks._nearest_unmasked)
        out = _cpu_rows(r, name, cfg, c, s2, e2, r.torch.isnan(out) & (s2 < e2), out)
    return out


def _scalar(params):
    """A vtrack's params as one value: the element of a list, tuple or array of one (R's length-1
    vector, as gvtrack_create accepts), None for an empty one."""
    if isinstance(params, np.ndarray):
        params = params.reshape(-1).tolist()
    if isinstance(params, (list, tuple)):
        return params[0] if len(params) else None
    return params


def _cpu_rows(r, name: str, cfg: dict, c, s2, e2, rows, out):
    """out with the given rows computed by gextract's vtrack code on the CPU, over the shifted
    windows (s2, e2)."""
    from . import _shared
    from .vtracks import _compute_vtrack_values

    if not bool(rows.any()):
        return out
    idx = rows.nonzero()[:, 0]
    df = pd.DataFrame({"chrom": np.asarray(r.names, dtype=object)[c[idx].cpu().numpy()],
                       "start": s2[idx].cpu().numpy(), "end": e2[idx].cpu().numpy()})
    key = "\x00gpu:" + name
    _shared._VTRACKS[key] = dict(cfg, sshift=0, eshift=0, params=_scalar(cfg.get("params")))
    try:
        v = np.asarray(_compute_vtrack_values(key, df), dtype=float)
    finally:
        del _shared._VTRACKS[key]
    out = out.clone()
    out[idx] = r.torch.as_tensor(v, device=r.device)
    return out


# --------------------------------------------------------------------------- intervals sources

def _strands(df: pd.DataFrame) -> np.ndarray:
    """The strand of each source interval as PMVTrack's converter reads it (0 without a column)."""
    from ._shared import _str2strand_values

    if "strand" not in df.columns:
        return np.zeros(len(df), dtype=np.int64)
    col = df["strand"]
    lab = _str2strand_values(col)
    if lab is not None:
        return np.asarray(lab, dtype=np.int64)
    d = pd.to_numeric(col, errors="coerce").to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        return np.where(d >= 1, 1, np.where(d <= -1, -1, 0)).astype(np.int64)


class _Source:
    """An intervals source on the device: starts sorted (S, with ends E_s, strands T_s and the
    running maximum end), ends sorted (E, with starts S_e and strands T_e), in genome coordinates;
    the local starts and ends for the center distances."""

    def __init__(self, r, df: pd.DataFrame):
        torch, dev = r.torch, r.device
        cid = r.chrom_ids(df["chrom"])
        if (cid < 0).any():
            raise ValueError(f"unknown chromosome {df['chrom'].iloc[int(np.flatnonzero(cid < 0)[0])]}")
        base = r.base.cpu().numpy()
        ls, le = df["start"].to_numpy(np.int64), df["end"].to_numpy(np.int64)
        st = _strands(df)
        gs, ge = ls + base[cid], le + base[cid]
        o = np.lexsort((gs,))
        oe = np.argsort(ge, kind="stable")
        self.stranded = bool((st != 0).any())
        self.n = len(gs)
        def T(x):
            return torch.as_tensor(np.ascontiguousarray(x), device=dev)
        self.S, self.E_s, self.T_s = T(gs[o]), T(ge[o]), T(st[o])
        self.ls, self.le, self.lc = T(ls[o]), T(le[o]), T(cid[o])
        self.pmax = T(np.maximum.accumulate(ge[o]) if len(o) else ge[o])
        self.E, self.S_e, self.T_e = T(ge[oe]), T(gs[oe]), T(st[oe])
        self.cid, self.gs, self.ge = cid, gs, ge
        self.pmi: Any = None      # _running_argmax, built on first use
        self.classes: Any = None  # _distance_center, built on first use


def _length_classes(r, gs, ge):
    """The intervals (sorted by start, genome coordinates) split by length: floor(log4(length)).
    For each class, the positions of its intervals (still sorted by start) and the running
    maximum of their ends. An interval holding x starts after x minus the longest length of its
    class, so the intervals between the first whose running maximum end passes x and the last
    starting at or before x are a few times the number holding x, however long the intervals of
    other classes are."""
    cls = np.floor(np.log2(np.maximum(ge - gs, 1))).astype(np.int64) // 2
    out = []
    for k in np.unique(cls):
        idx = np.flatnonzero(cls == k)
        out.append((r.torch.as_tensor(idx, device=r.device),
                    r.torch.as_tensor(np.maximum.accumulate(ge[idx]), device=r.device)))
    return out


def interval_vtrack(r, name: str, cfg: dict, func: str, c, s, e, s2, e2, mask):
    """A vtrack on an intervals source (a DataFrame or an intervals set), as PMIntervalsVtrack."""
    from .vtracks import _vtrack_source

    torch = r.torch
    if func not in INTERVAL_FUNCS:
        raise NotImplementedError(f"vtrack {name}: function {func} of an intervals source is not supported on torch")
    df = _vtrack_source(name, cfg)
    src = _Source(r, df)
    nan = float("nan")
    valid = s2 < e2                                      # apply_shift
    out = torch.full((len(s),), nan, dtype=torch.float64, device=r.device)
    base, size = r.base[c], r.sizes[c]
    qs, qe = s2 + base, e2 + base
    params = _scalar(cfg.get("params"))
    param = 0.0 if params is None else float(params)
    amb = torch.zeros_like(valid)
    if func == "coverage":
        out = _coverage(r, src, c, s2, e2, mask)
    elif func == "neighbor.count":
        out = _neighbor_count(r, src, param, c, s2, e2, mask)
    elif src.n == 0:
        pass
    elif func == "distance":
        out, amb = _distance(r, src, (s2 + e2) // 2, base, size, param * 0.5)
    elif func == "distance.edge":
        out, amb = _distance_edge(r, src, qs, qe, base, size)
    else:
        out, amb = _distance_center(r, src, (s2 + e2) // 2, base)
    out = torch.where(valid, out, nan)
    if mask is not None and func in ("coverage", "neighbor.count"):
        out = torch.where(r._masked(c, s2[:, None], e2[:, None], mask)[:, 0], nan, out)
    return _cpu_rows(r, name, cfg, c, s2, e2, amb & valid, out)


def _neighbors(r, src: _Source, x, y, base, size):
    """The source intervals nearest on the left (the last end at or before x) and on the right
    (the first start at or after y), on the query's chromosome: index into E / S, whether there
    is one, and how many share that end / start."""
    torch = r.torch
    iE = torch.searchsorted(src.E, x.contiguous(), right=True) - 1
    iEc = iE.clamp(min=0)
    okL = (iE >= 0) & (src.E[iEc] > base)
    nL = iE + 1 - torch.searchsorted(src.E, src.E[iEc].contiguous(), right=False)
    iS = torch.searchsorted(src.S, y.contiguous(), right=False)
    iSc = iS.clamp(max=src.n - 1)
    okR = (iS < src.n) & (src.S[iSc] < base + size)
    nR = torch.searchsorted(src.S, src.S[iSc].contiguous(), right=True) - iS
    return iEc, okL, nL, iSc, okR, nR


def _dist2coord(r, s, e, strand, coord, margin):
    """GInterval::dist2coord, in double."""
    torch = r.torch
    s, e, coord = s.double(), e.double(), coord.double()
    plus = strand == 1
    ld = torch.where(plus, coord - s, s - coord)
    rd = torch.where(plus, coord - e, e - coord)
    inside = (coord >= s) & (coord < e)
    if margin == 0:
        res = torch.where(inside, 0.0, torch.where(ld.abs() <= rd.abs(), ld, rd))
    else:
        off = torch.where(plus, margin, -margin)
        res = torch.where(inside, (margin * (ld + rd)) / (e - s),
                          torch.where(ld.abs() <= rd.abs(), ld - off, rd + off))
    return torch.where(strand != 0, res, res.abs())


def _distance(r, src: _Source, coord, base, size, margin):
    torch = r.torch
    gc = coord + base
    nan = float("nan")
    hi = torch.searchsorted(src.S, gc.contiguous(), right=True)
    n0 = hi - torch.searchsorted(src.E, gc.contiguous(), right=True)     # intervals holding the coord
    # one holding it: the one of the running maximum end (the others end before it)
    pm_idx = _running_argmax(r, src)[(hi - 1).clamp(min=0)]
    inside = _dist2coord(r, src.S[pm_idx], src.E_s[pm_idx], src.T_s[pm_idx], gc, margin)
    iE, okL, nL, iS, okR, nR = _neighbors(r, src, gc, gc + 1, base, size)
    dL = gc - src.E[iE] + 1
    dR = src.S[iS] - gc
    useL = okL & (~okR | (dL < dR))
    useR = okR & (~okL | (dR < dL))
    vL = _dist2coord(r, src.S_e[iE], src.E[iE], src.T_e[iE], gc, margin)
    vR = _dist2coord(r, src.S[iS], src.E_s[iS], src.T_s[iS], gc, margin)
    out = torch.where(useL, vL, torch.where(useR, vR, nan))
    out = torch.where(n0 >= 1, 0.0 if margin == 0 else inside, out)
    amb = (n0 == 0) & okL & okR & (dL == dR)
    if src.stranded:
        amb |= (n0 == 0) & ((useL & (nL > 1)) | (useR & (nR > 1)))
    if margin != 0:
        amb |= n0 >= 2
    return out, amb


def _running_argmax(r, src: _Source):
    """For each position in start order, the index of the interval with the largest end so far
    (the first one on a tie)."""
    if src.pmi is None:
        ge = src.E_s.cpu().numpy()
        pm = np.maximum.accumulate(ge) if len(ge) else ge
        new = np.r_[True, pm[1:] > pm[:-1]] if len(ge) else np.zeros(0, bool)
        idx = np.maximum.accumulate(np.where(new, np.arange(len(ge)), 0)) if len(ge) else np.zeros(0, np.int64)
        src.pmi = r.torch.as_tensor(idx, device=r.device)
    return src.pmi


def _distance_edge(r, src: _Source, qs, qe, base, size):
    """GInterval::dist2interv of the nearest source interval: 0 on overlap, else the gap, signed by
    the source's strand."""
    torch = r.torch
    nan = float("nan")
    n0 = (torch.searchsorted(src.S, qe.contiguous(), right=False)
          - torch.searchsorted(src.E, qs.contiguous(), right=True))
    iE, okL, nL, iS, okR, nR = _neighbors(r, src, qs, qe, base, size)
    dL = qs - src.E[iE] + 1
    dR = src.S[iS] - qe + 1
    useL = okL & (~okR | (dL <= dR))      # equal: equal values when unstranded (checked below)
    useR = okR & ~useL
    sgnL = torch.where(src.T_e[iE] == 1, -1, 1)
    sgnR = torch.where(src.T_s[iS] == 1, -1, 1)
    vL = sgnL * (src.E[iE] - qs)
    vR = sgnR * (src.S[iS] - qe)
    vL = torch.where(src.T_e[iE] != 0, vL, vL.abs()).double()
    vR = torch.where(src.T_s[iS] != 0, vR, vR.abs()).double()
    out = torch.where(useL, vL, torch.where(useR, vR, nan))
    out = torch.where(n0 >= 1, 0.0, out)
    amb = torch.zeros_like(n0, dtype=torch.bool)
    if src.stranded:
        amb = (n0 == 0) & ((okL & okR & (dL == dR)) | (useL & (nL > 1)) | (useR & (nR > 1)))
    return out, amb


def _distance_center(r, src: _Source, coord, base):
    """The signed distance to the center of the source interval holding the coord whose center is
    nearest (GInterval::dist2center); NaN if none holds it."""
    torch = r.torch
    nan, inf = float("nan"), float("inf")
    gc = (coord + base).contiguous()
    if src.classes is None:
        src.classes = _length_classes(r, src.S.cpu().numpy(), src.E_s.cpu().numpy())
    # over the classes: the smallest |distance| and the largest and smallest distance at it
    best = torch.full((len(gc),), inf, dtype=torch.float64, device=r.device)
    hi_d = torch.full_like(best, -inf)
    lo_d = torch.full_like(best, inf)
    for idx, pmax in src.classes:
        S = src.S[idx]
        lo = torch.searchsorted(pmax, gc, right=True)
        hi = torch.searchsorted(S, gc, right=True)
        cnt = (hi - lo).clamp(min=0)
        for sl, K in r._count_chunks(cnt):
            k = torch.arange(K, device=r.device)
            j = idx[(lo[sl][:, None] + k).clamp(max=len(idx) - 1)]
            hold = (k < cnt[sl][:, None]) & (src.E_s[j] > gc[sl][:, None])
            mid = (src.ls[j] + src.le[j]) // 2
            lc = coord[sl][:, None]
            st = src.T_s[j]
            d = torch.where(st == 1, lc - mid, torch.where(st == -1, mid - lc, (lc - mid).abs())).double()
            ad = torch.where(hold, d.abs(), inf)
            cb = ad.amin(1)
            at = hold & (ad == cb[:, None])
            chi = torch.where(at, d, -inf).amax(1)
            clo = torch.where(at, d, inf).amin(1)
            b0, h0, l0 = best[sl], hi_d[sl], lo_d[sl]
            better, same = cb < b0, cb == b0
            hi_d[sl] = torch.where(better, chi, torch.where(same, torch.maximum(h0, chi), h0))
            lo_d[sl] = torch.where(better, clo, torch.where(same, torch.minimum(l0, clo), l0))
            best[sl] = torch.minimum(b0, cb)
    anyh = best < inf
    return torch.where(anyh, hi_d, nan), anyh & (hi_d != lo_d)


def _merged(r, src: _Source):
    """The source intervals with overlaps merged (genome coordinates)."""
    gs, ge = src.S.cpu().numpy(), src.E_s.cpu().numpy()
    if len(gs) == 0:
        z = r.torch.zeros(0, dtype=r.torch.int64, device=r.device)
        return z, z
    run = np.maximum.accumulate(ge)
    new = np.r_[True, gs[1:] >= run[:-1]]
    first = np.flatnonzero(new)
    ms = gs[first]
    me = run[np.r_[first[1:], len(gs)] - 1]
    return (r.torch.as_tensor(ms, device=r.device), r.torch.as_tensor(me, device=r.device))


def _coverage(r, src: _Source, c, s2, e2, mask):
    """The fraction of the interval (of its unmasked bp, with a filter) the source covers."""
    torch = r.torch
    cov = _merged(r, src)
    if mask is None:
        covered = _covered(r, c, s2, e2, cov)
        return covered.double() / (e2 - s2).double()
    # the unmasked parts of each interval: the gaps between the filter intervals it overlaps
    ms, me = mask
    base = r.base[c]
    qs, qe = s2 + base, e2 + base
    k0 = torch.searchsorted(me, qs.contiguous(), right=True)
    k1 = torch.searchsorted(ms, qe.contiguous(), right=False)
    nparts = (k1 - k0 + 1).clamp(min=1)
    nparts = torch.where(s2 < e2, nparts, 0)
    covered = torch.zeros(len(c), dtype=torch.int64, device=r.device)
    total = torch.zeros_like(covered)
    msx = torch.cat([ms, ms.new_zeros(1)])
    mex = torch.cat([me, me.new_zeros(1)])
    for sl, K in r._count_chunks(nparts):
        t_ = torch.arange(K, device=r.device)
        k = k0[sl][:, None] + t_
        ps = torch.where(t_ == 0, qs[sl][:, None], mex[(k - 1).clamp(0, len(ms))])
        pe = torch.where(k == k1[sl][:, None], qe[sl][:, None], msx[k.clamp(max=len(ms))])
        use = (t_ < nparts[sl][:, None]) & (pe > ps)
        bsl = base[sl][:, None]
        cv = _covered(r, c[sl], ps - bsl, pe - bsl, cov)
        covered[sl] = torch.where(use, cv, 0).sum(1)
        total[sl] = torch.where(use, pe - ps, 0).sum(1)
    return covered.double() / total.double()


def _neighbor_count(r, src: _Source, dist: float, c, s2, e2, mask):
    """The source intervals, each grown by dist on both sides (cut to the chromosome), that meet
    the interval (with a filter: that meet one of its unmasked parts). A source at distance
    exactly dist counts, as distance.edge and gintervals_neighbors report it, so a grown interval
    that touches the query counts too."""
    torch = r.torch
    if dist < 0:
        raise ValueError("neighbor.count distance cannot be negative")
    dist = np.floor(dist)    # distances are whole numbers: a fraction reaches no further source
    sizes = r.sizes.cpu().numpy()
    # One base of room between chromosomes: a grown interval touching the end of its own
    # chromosome must not touch an interval at the start of the next one
    base = r.base.cpu().numpy() + np.arange(len(r.base))
    ls = src.ls.cpu().numpy().astype(float)
    le = src.le.cpu().numpy().astype(float)
    lc = src.lc.cpu().numpy()
    ns = np.floor(np.maximum(ls - dist, 0.0)).astype(np.int64)
    ne = np.ceil(np.minimum(le + dist, sizes[lc].astype(float))).astype(np.int64)
    ne = np.maximum(ne, ns)
    gns, gne = ns + base[lc], ne + base[lc]
    o = np.lexsort((gne, gns))
    S = torch.as_tensor(gns[o], device=r.device)
    E_s = torch.as_tensor(gne[o], device=r.device)
    E = torch.as_tensor(np.sort(gne), device=r.device)
    gb = r.base[c] + c
    qs, qe = (s2 + gb).contiguous(), (e2 + gb).contiguous()
    if mask is None:
        cnt = torch.searchsorted(S, qe, right=True) - torch.searchsorted(E, qs, right=False)
        return cnt.double()
    out = torch.zeros(len(c), dtype=torch.float64, device=r.device)
    for idx, pmax in _length_classes(r, gns[o], gne[o]):
        lo = torch.searchsorted(pmax, qs, right=False)
        hi = torch.searchsorted(S[idx], qe, right=True)
        cnt = torch.where(s2 < e2, (hi - lo).clamp(min=0), 0)
        for sl, K in r._count_chunks(cnt):
            k = torch.arange(K, device=r.device)
            j = idx[(lo[sl][:, None] + k).clamp(max=len(idx) - 1)]
            bsl = gb[sl][:, None]
            a = torch.maximum(S[j], qs[sl][:, None]) - bsl
            b = torch.minimum(E_s[j], qe[sl][:, None]) - bsl
            # The grown interval meets an unmasked part when a base of one lies in [a - 1, b]:
            # a part reaching a - 1 ends at a or later and so touches the interval, and one
            # holding b starts at b or earlier. The mask is read over that range.
            qa = qs[sl][:, None] - bsl
            qb = qe[sl][:, None] - bsl
            ma = torch.maximum(a - 1, qa)
            mb = torch.minimum(b + 1, qb)
            use = (k < cnt[sl][:, None]) & (b >= a)
            use &= ~r._masked(c[sl], ma, mb, mask)
            out[sl] += use.sum(1).double()
    return out


def is_intervals_source(src: Any) -> bool:
    """Whether a vtrack source is an intervals source (a DataFrame or the name of an intervals set)."""
    from .vtracks import _is_set_source

    return isinstance(src, pd.DataFrame) or _is_set_source(src)


# --------------------------------------------------------------------------- model and function sources

# registry keys of a model or function vtrack (vtracks._model_source_config), and of a model's
# edits (_vt_edits.prepare)
MODEL_KEYS = {"kind", "head", "head_name", "stride", "offset", "edits", "edits_by", "anchor"}


def _model_comps(r, grid: bool, c, s, e, ss: int, es: int):
    """The pieces a model's bins are laid out on, from the rows (numpy chrom, start, end) and the
    shifts: the shifted rows cut to the chromosome, merged (touching ones joined) on a bin-size
    iterator, each its own frame on an intervals iterator; rows outside the chromosome are left
    out. Returns (chrom, start, end, piece of each row or -1)."""
    size = r.np_sizes[c]
    fs, fe = s + ss, e + es
    lo, hi = np.maximum(fs, 0), np.minimum(fe, size)
    ok = hi > lo
    if not grid:
        piece = np.where(ok, np.cumsum(ok) - 1, -1)
        return c[ok], lo[ok], hi[ok], piece
    base = r.base.cpu().numpy()
    gs, ge = base[c] + lo, base[c] + hi
    order = np.argsort(gs, kind="stable")
    order = order[ok[order]]
    a, b, oc = gs[order], ge[order], c[order]
    new = np.r_[True, (a[1:] > np.maximum.accumulate(b)[:-1]) | (oc[1:] != oc[:-1])] if len(a) else \
        np.zeros(0, dtype=bool)
    first = np.flatnonzero(new)
    pc = oc[first]
    ps = a[first] - base[pc]
    pe = np.maximum.reduceat(b, first) - base[pc] if len(first) else ps
    piece = np.full(len(c), -1, dtype=np.int64)
    piece[order] = np.cumsum(new) - 1
    return pc, ps, pe, piece


def _model_plan(r, name: str, grid: bool, geometry, stride: int, pc, ps, pe, offset: int = 0):
    """Windows of the model over the pieces (as _model_vt.prepared plans them) and where each of
    their kept bins goes: a dense layout with each piece as its own row of bins starting at x0
    (on the bins' grid, at or before the piece's start). Returns (windows, x0, bins per piece,
    flat index of each kept bin, its window, its output bin). ``offset``: the start of the grid's
    first window (a bin-size iterator only); the bins of the layout before it stay NaN."""
    from . import _model_vt

    seq_len, bin_size, _, span = geometry
    size = r.np_sizes[pc]
    if grid:
        w = _model_vt.plan_grid(pc, ps, pe, r.np_sizes, seq_len, span, stride, bin_size, offset)
        bc, bs, _, win, ob, _ = _model_vt.bins_of(w, span, bin_size, r.np_sizes)
        _model_vt._check_bins(name, len(bc))
        x0 = ps // bin_size * bin_size
        nb = np.maximum(-(-np.minimum(pe, size // bin_size * bin_size) // bin_size) - ps // bin_size, 0)
        # every bin of a piece inside the chromosome's whole bins and from offset on is a planned bin
        base = r.base.cpu().numpy()
        owner, j = _model_vt._ranges(np.zeros_like(nb), nb)
        at = x0[owner] + j * bin_size
        flat = np.flatnonzero(at >= offset)
        k = np.searchsorted(base[bc] + bs, base[pc[owner[flat]]] + at[flat])
        return w, x0, nb, flat, win[k], ob[k]
    w, frame, b = _model_vt._frame_bins(pc, ps, pe, r.np_sizes, geometry, stride)
    _model_vt._check_bins(name, len(b[0]))
    _, bs, _, win, ob, g = b
    # a frame's windows share one bin grid: that of its first window
    first = np.searchsorted(frame, np.arange(len(pc)))
    p0 = np.asarray(w.pred_start)[first] if len(frame) else np.zeros(len(pc), dtype=np.int64)
    lo, hi = ps, pe      # cut to the chromosome by _model_comps
    x0 = lo - (lo - p0) % bin_size
    nb = -(-(hi - x0) // bin_size)
    off = np.cumsum(nb) - nb
    return w, x0, nb, off[g] + (bs - x0[g]) // bin_size, win, ob


def model_check(r, exprs: list[str], c, s, e, grid: bool) -> None:
    """Plan the model virtual tracks of exprs over all rows of a query (numpy chrom, start, end),
    so a query over _model_vt.MAX_BINS bins is refused before the model runs, and note the virtual
    tracks of each run (their head and edits). The plans are kept for the rows' first piece."""
    from . import _model_vt, _shared

    if not _model_vt.needs_prepare(exprs):
        return
    for name in _model_vt._computed_vtracks(exprs):
        cfg = _shared._VTRACKS[name]
        if cfg["kind"] == "model":
            _model_run(r, name, cfg, grid, c, s, e, run=False)


def _model_run(r, name: str, cfg: dict, grid: bool, c, s, e, run: bool = True):
    """The plan, pieces and output of a model vtrack's model over the rows, kept in r._model_runs
    for the query: one run per model, stride, shifts and offset, shared by the vtracks model_check noted
    (_model_vt.run_plan: the windows that touch an edit of a vtrack are scored again on edited
    sequence). The output holds per vtrack the values of the planned bins, on the device.
    Returns the run [rows, plan, output], the piece of each row and the bin size."""
    from . import _model_vt

    runs = r._model_runs
    model = cfg["src"]
    geometry = runs.get(("geometry", id(model)))
    if geometry is None:
        geometry = runs["geometry", id(model)] = _model_vt.model_geometry(model, name)
    stride = _model_vt.resolve_stride(cfg, geometry[3], geometry[1], name)
    offset = _model_vt.resolve_offset(cfg, stride, geometry[1], name) if grid else 0
    ss, es = int(cfg.get("sshift") or 0), int(cfg.get("eshift") or 0)
    key = (id(model), stride, ss, es, grid, offset)
    if not run:
        runs.setdefault(("users", key), {})[name] = (
            _model_vt.head_index(cfg, name), _model_vt.vtrack_edits(name, cfg, r.names, r.np_sizes))
    pc, ps, pe, piece = _model_comps(r, grid, c, s, e, ss, es)
    hit = runs.get(key)
    if hit is None or not all(np.array_equal(a, b) for a, b in zip(hit[0], (pc, ps, pe), strict=True)):
        runs.pop(key, None)     # release the previous piece's output first
        hit = runs[key] = [(pc, ps, pe), _model_plan(r, name, grid, geometry, stride, pc, ps, pe, offset),
                           None]
    if run and (hit[2] is None or name not in hit[2]):
        torch = r.torch
        plan = hit[1]
        users = runs.get(("users", key), {})
        if name not in users:   # not noted by model_check: scored for this vtrack alone
            users = {name: (_model_vt.head_index(cfg, name),
                            _model_vt.vtrack_edits(name, cfg, r.names, r.np_sizes))}

        def on_device(out):
            # a tensor stays where it is if on the device; a numpy array is copied there once
            out = torch.from_numpy(np.ascontiguousarray(out)) if isinstance(out, np.ndarray) else out
            return out.to(r.device)
        hit[2] = {**(hit[2] or {}), **_model_vt.run_plan(model, plan[0], (plan[4], plan[5]), r.names,
                                                        geometry[2], users, r.device, conv=on_device)}
    return hit, piece, geometry[1]


def model_vtrack(r, name: str, cfg: dict, func: str, c, s, e, s2, e2, mask):
    """A vtrack on a model or a function (_model_vt). A function is called on the host for the
    rows (shifted and cut) and its values copied to the device. A model's bins are reduced by
    Resident.reduce as a dense track whose chromosomes are the pieces the bins are laid out on
    (_model_plan), so func, shifts and partial bins follow the dense rules."""
    import copy

    from . import _model_vt

    torch = r.torch
    nan = float("nan")
    if cfg["kind"] == "function":
        out = torch.full((len(s),), nan, dtype=torch.float64, device=r.device)
        idx = (s2 < e2).nonzero()[:, 0]
        if len(idx):
            rows = pd.DataFrame({"chrom": np.asarray(r.names, dtype=object)[c[idx].cpu().numpy()],
                                 "start": s2[idx].cpu().numpy(), "end": e2[idx].cpu().numpy()})
            v = _model_vt.function_values(name, _model_vt.source_function(name, cfg, rows), rows)
            out[idx] = torch.as_tensor(v.astype(np.float32).astype(np.float64), device=r.device)
        if mask is not None:
            out = torch.where(r._masked(c, s2[:, None], e2[:, None], mask)[:, 0], nan, out)
        return out
    if func in GLOBAL_PERCENTILE_FUNCS:
        raise NotImplementedError(f"vtrack {name}: {func} is not supported for a model source")
    grid = getattr(r, "_model_grid", None)
    if grid is None:
        raise NotImplementedError(f"vtrack {name}: a model source is evaluated only over an iterator "
                                  "of gextract_torch or GpuWindows")
    cn, sn, en = (x.cpu().numpy() for x in (c, s, e))
    hit, piece, bin_size = _model_run(r, name, cfg, grid, cn, sn, en)
    (pc, _, _), (_, x0, nb, flat, _, _), res = hit
    if not len(pc):
        return torch.full((len(s),), nan, dtype=torch.float64, device=r.device)
    dev = r.device
    v = torch.full((int(nb.sum()),), nan, dtype=torch.float32, device=dev)

    def ti(a):
        return torch.as_tensor(a, device=dev)
    v[ti(flat)] = res[name].float()
    t = {"kind": "dense", "binsize": bin_size, "v": v, "n": ti(nb),
         "off": ti(np.r_[0, np.cumsum(nb)])}
    rp = copy.copy(r)       # the pieces as chromosomes: their size and genome offset from x0
    rp.sizes = ti(r.np_sizes[pc] - x0)
    rp.base = r.base[ti(pc)] + ti(x0)
    k = ti(piece)
    has = k >= 0
    kk = k.clamp(min=0)
    o = rp.base[kk] - r.base[c]     # x0 of each row's piece
    s3 = torch.where(has, s2 - o, 0)
    e3 = torch.where(has, e2 - o, 0)
    out = rp.reduce(t, kk, s3, e3, func, _scalar(cfg.get("params")), mask, vtrack=True)
    return out + o if func.endswith(".abs") else out     # positions back on the chromosome
