"""Misha track expressions and virtual tracks evaluated with torch, on a GPU or on the CPU.

Public entry points: :func:`gextract_torch`, ``gextract(..., device=)`` and :class:`GpuWindows`.
torch is imported on first use, so pymisha imports without it.

Tracks are read once from the misha files (per-chromosome or indexed) into device memory as one
flat array per track, with offsets per chromosome. A query is a set of intervals (chromosome
index, start, end), cut to their chromosome; every value is computed from the items (Dense bins
or Sparse intervals) that overlap each interval, gathered into a padded (intervals, items)
block. The rules follow GenomeTrackFixedBin / GenomeTrackSparse in src/: NaN and inf values are
missing, sums are taken in double and rounded to float once, a window shifted off the
chromosome is NaN.

Agreement with gextract, with float32 storage: the values match in the tests and on hg38, but
not by construction. Sums are taken in a different order than the C++ loop, so a sum that falls
on a float rounding tie can differ in the last bit (Sparse vtrack avg and sum are returned in
double, unrounded, as pymisha's C++ returns them). lse and pwm agree within float rounding.
quantile is exact; gextract estimates it from a sample of 10000 values when a window holds more.
sample draws from torch's generator.

Loaded tracks are kept per device and checked against their files (name, size, mtime) once per
call, so a rewritten track is read again; clear() frees them.
"""
from __future__ import annotations

import hashlib
import os
import re
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# functions computed here from the padded block of items
_ITEM_FUNCS = {"avg", "mean", "sum", "min", "max", "nearest", "stddev", "std", "quantile",
               "sample", "exists", "size", "first", "last", "lse"}
_PWM_FUNCS = {"pwm", "pwm.max"}
_FILTER_FUNCS = {"avg", "mean", "sum", "min", "max", "stddev", "std", "quantile", "exists", "size",
                 "first", "last"}
# vtrack keys the evaluator reads; any other key with a value raises NotImplementedError, so a
# parameter it does not know is never silently ignored
_VT_KEYS = {"src", "func", "params", "sshift", "eshift", "filter", "filter_key", "filter_stats"}
_PWM_KEYS = {"pssm", "bidirect", "extend", "prior", "strand"}
_SPARSE_REC = np.dtype([("s", "<i8"), ("e", "<i8"), ("v", "<f4")])
_CODE_LUT = np.full(256, 4, dtype=np.uint8)
for _i, _b in enumerate(b"ACGT"):
    _CODE_LUT[_b] = _CODE_LUT[_b + 32] = _i


def _torch():
    import torch

    return torch


# --------------------------------------------------------------------------- reading misha files

def _genome() -> tuple[list[str], np.ndarray]:
    """Chromosome names and sizes in chrom id order (the order indexed files are keyed by)."""
    from .intervals import gintervals_all

    a = gintervals_all()
    return a["chrom"].astype(str).tolist(), a["end"].to_numpy(np.int64)


def _chrom_file(d: Path, name: str) -> Path | None:
    stripped = name[3:] if name.startswith("chr") else name
    for n in (name, stripped, "chr" + stripped):
        if (d / n).exists():
            return d / n
    return None


def _read_index(path: Path, magic: bytes) -> dict[int, tuple[int, int]]:
    """chrom id -> (offset, length) from a track.idx (MISHATDX) or genome.idx (MISHAIDX)."""
    raw = path.read_bytes()
    if raw[:8] != magic:
        raise ValueError(f"{path}: not a misha index")
    out = {}
    if magic == b"MISHATDX":
        n = struct.unpack_from("<I", raw, 16)[0]
        for i in range(n):
            cid, off, ln, _ = struct.unpack_from("<IQQI", raw, 36 + 24 * i)
            out[cid] = (off, ln)
        return out
    n = struct.unpack_from("<I", raw, 12)[0]
    p = 24
    for _ in range(n):
        cid, nl = struct.unpack_from("<IH", raw, p)
        p += 6 + nl
        off, ln, _ = struct.unpack_from("<QQQ", raw, p)
        p += 24
        out[cid] = (off, ln)
    return out


def _pread(path: Path, off: int, ln: int) -> bytes:
    fd = os.open(path, os.O_RDONLY)
    try:
        out = bytearray()
        while len(out) < ln:
            b = os.pread(fd, min(ln - len(out), 1 << 28), off + len(out))
            if not b:
                break
            out += b
        return bytes(out)
    finally:
        os.close(fd)


def _chrom_blobs(d: Path, names: list[str], data_file: str, idx_file: str, magic: bytes,
                 threads: int) -> tuple[list[bytes | None], list[Path]]:
    """The bytes of each chromosome (None when absent), read in parallel, and the files read.
    Indexed storage (``idx_file`` present) is one file sliced by the index; otherwise one file per
    chromosome."""
    if (d / idx_file).exists():
        idx = _read_index(d / idx_file, magic)
        dat = d / data_file

        def one(i):
            return _pread(dat, *idx[i]) if i in idx else None
        files = [d / idx_file, dat]
    else:
        paths = [_chrom_file(d, n) for n in names]

        def one(i):
            return paths[i].read_bytes() if paths[i] is not None else None
        files = [p for p in paths if p is not None]
    with ThreadPoolExecutor(max(1, threads)) as ex:
        return list(ex.map(one, range(len(names)))), files


def _cache_key(kind: str, files: list[Path], extra: str = "") -> str:
    h = hashlib.sha1(f"{kind}|{extra}".encode())
    for f in files:
        st = f.stat()
        h.update(f"{os.path.realpath(f)}|{st.st_size}|{st.st_mtime_ns}".encode())
    return h.hexdigest()[:20]


def _remove_stale_tmp(cache_dir: Path) -> None:
    """Remove the temporary directories that a process killed while writing the cache left behind
    (``<key>.tmp<pid>`` of a pid that no longer runs; the cache is node-local)."""
    import shutil

    for p in cache_dir.glob("*.tmp*"):
        pid = p.name.rpartition(".tmp")[2]
        if not pid.isdigit():
            continue
        try:
            os.kill(int(pid), 0)
        except ProcessLookupError:
            shutil.rmtree(p, ignore_errors=True)
        except PermissionError:
            pass


def _cached(cache_dir: str | None, key_fn, build):
    """build() -> dict of numpy arrays; kept as .npy files under cache_dir/key_fn() and read back
    with mmap. The key holds the source files' paths, sizes and mtimes, so a changed track is read
    again. Without a cache_dir nothing is stat'ed. Old keys are not evicted."""
    if cache_dir is None:
        return build()
    key = key_fn()
    _remove_stale_tmp(Path(cache_dir))
    d = Path(cache_dir) / key
    done = d / "done"
    if done.exists():
        return {p.stem: np.load(p, mmap_mode="r") for p in d.glob("*.npy")}
    arrs = build()
    tmp = Path(cache_dir) / f"{key}.tmp{os.getpid()}"
    tmp.mkdir(parents=True, exist_ok=True)
    for k, v in arrs.items():
        np.save(tmp / f"{k}.npy", v)
    (tmp / "done").touch()
    try:
        os.rename(tmp, d)
    except OSError:  # another process won the race
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)
    return arrs


def _dir_state(d: str) -> tuple:
    """(name, size, mtime) of the data files of a track directory (dot files and vars/ left out)."""
    with os.scandir(d) as it:
        return tuple(sorted((x.name, x.stat().st_size, x.stat().st_mtime_ns) for x in it
                            if not x.name.startswith(".") and x.is_file()))


def _track_dir(track: str) -> Path:
    from .tracks import _track_dir as td

    return td(track)


def _load_track_arrays(track: str, names: list[str], threads: int, cache_dir: str | None) -> Any:
    d = _track_dir(track)

    def key():
        files = [d / "track.idx", d / "track.dat"] if (d / "track.idx").exists() else \
            [p for p in (_chrom_file(d, n) for n in names) if p is not None]
        return _cache_key("track", files, track)

    def build():
        blobs, _ = _chrom_blobs(d, names, "track.dat", "track.idx", b"MISHATDX", threads)
        sigs = {struct.unpack_from("<i", b)[0] for b in blobs if b is not None and len(b) >= 4}
        if not sigs:
            raise ValueError(f"track {track}: no data")
        if sigs == {-1}:
            recs = [np.frombuffer(b, _SPARSE_REC, offset=4) if b is not None else np.empty(0, _SPARSE_REC)
                    for b in blobs]
            v = np.concatenate([r["v"] for r in recs]).astype(np.float32)
            v[np.isinf(v)] = np.nan
            return {"kind": np.array([1]), "s": np.concatenate([r["s"] for r in recs]),
                    "e": np.concatenate([r["e"] for r in recs]), "v": v,
                    "n": np.array([len(r) for r in recs], dtype=np.int64)}
        if len(sigs) == 1 and min(sigs) > 0:
            parts = [np.frombuffer(b, np.float32, offset=4) if b is not None else np.empty(0, np.float32)
                     for b in blobs]
            v = np.concatenate(parts)
            v[np.isinf(v)] = np.nan  # a stored inf reads as missing (read_bins_bulk)
            return {"kind": np.array([0]), "binsize": np.array([sigs.pop()]), "v": v,
                    "n": np.array([len(p) for p in parts], dtype=np.int64)}
        raise NotImplementedError(f"track {track}: only Dense and Sparse tracks are supported (signatures {sigs})")

    return _cached(cache_dir, key, build)


def _load_seq(names: list[str], threads: int, cache_dir: str | None) -> Any:
    from . import _shared

    d = Path(str(_shared._GROOT)) / "seq"
    indexed = (d / "genome.idx").exists()
    files = [d / "genome.idx", d / "genome.seq"] if indexed else [d / f"{n}.seq" for n in names]

    def build():
        if (d / "genome.idx").exists():
            blobs, _ = _chrom_blobs(d, names, "genome.seq", "genome.idx", b"MISHAIDX", threads)
        else:
            with ThreadPoolExecutor(max(1, threads)) as ex:
                blobs = list(ex.map(lambda f: f.read_bytes(), files))
        parts = [_CODE_LUT[np.frombuffer(b, np.uint8)] for b in blobs]
        return {"codes": np.concatenate(parts), "n": np.array([len(p) for p in parts], dtype=np.int64)}

    return _cached(cache_dir, lambda: _cache_key("seq", files), build)


# --------------------------------------------------------------------------- expressions

class _TorchNP:
    """Stands in for ``np`` in a track expression evaluated on tensors."""

    nan = float("nan")
    inf = float("inf")
    pi = float(np.pi)
    e = float(np.e)
    _NAMES = ("abs", "log", "log2", "log10", "log1p", "exp", "expm1", "sqrt", "sign", "floor", "ceil",
              "round", "isnan", "isfinite", "isinf", "maximum", "minimum", "fmax", "fmin", "where", "tanh",
              "sin", "cos", "nan_to_num", "logical_and", "logical_or", "logical_not")

    _BINARY = ("maximum", "minimum", "fmax", "fmin", "logical_and", "logical_or")

    def __getattr__(self, name):
        torch = _torch()
        if name in self._BINARY:
            f = getattr(torch, name)

            def binary(a, b):
                # numpy takes a number for either argument; torch wants tensors
                ref = a if isinstance(a, torch.Tensor) else b
                if not isinstance(a, torch.Tensor):
                    a = torch.as_tensor(a, dtype=ref.dtype, device=ref.device)
                if not isinstance(b, torch.Tensor):
                    b = torch.as_tensor(b, dtype=ref.dtype, device=ref.device)
                return f(a, b)
            return binary
        if name == "round":
            return lambda x, decimals=0: torch.round(x, decimals=decimals)   # torch's is keyword-only
        if name in self._NAMES:
            return getattr(torch, name)
        alias = {"clip": torch.clamp, "power": torch.pow}
        if name in alias:
            return alias[name]
        raise AttributeError(f"np.{name} is not supported on torch")


_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*")


def _expr_names(expr: str) -> tuple[set[str], set[str]]:
    """Tracks and vtracks named in an expression (longest known dotted prefix, as expr.py)."""
    from . import _shared
    from .tracks import gtrack_exists

    tracks, vtracks = set(), set()
    for tok in set(_IDENT.findall(expr)):
        parts = tok.split(".")
        for i in range(len(parts), 0, -1):
            cand = ".".join(parts[:i])
            if cand in _shared._VTRACKS:
                vtracks.add(cand)
                break
            if cand not in ("np", "numpy") and gtrack_exists(cand):
                tracks.add(cand)
                break
    return tracks, vtracks


# --------------------------------------------------------------------------- resident data

class Resident:
    """Tracks and sequence of the current database held on one device.

    device: a torch device (default cuda when available). dtype: storage dtype of track values,
    "float32" (values exact) or "float16"/"bfloat16" (half the memory, rounded). threads: parallel
    reads per track (one per chromosome). cache_dir: a node-local directory where decoded arrays are
    kept, keyed by the source files' path, size and mtime. chunk: the most (interval, item) cells
    gathered at once.
    """

    def __init__(self, device: Any = None, dtype: str = "float32", threads: int = 16,
                 cache_dir: str | None = None, chunk: int = 1 << 25, seed: int = 60427):
        torch = _torch()
        self.torch = torch
        self.device = _device(device)
        self.dtype = getattr(torch, dtype)
        self.threads, self.cache_dir, self.chunk = threads, cache_dir, chunk
        self.names, sizes = _genome()
        self.cid = {n: i for i, n in enumerate(self.names)}
        for i, n in enumerate(list(self.names)):
            s = n[3:] if n.startswith("chr") else n
            self.cid.setdefault(s, i)
            self.cid.setdefault("chr" + s, i)
        self.sizes = torch.as_tensor(sizes.copy(), device=self.device)
        self.base = torch.as_tensor(np.concatenate([[0], np.cumsum(sizes)[:-1]]), device=self.device)
        self.tracks: dict[str, dict] = {}   # by track directory
        self._checked: set[str] = set()     # directories stat'ed in the current call
        self._seq: dict | None = None
        self._masks: dict = {}
        self.gen = torch.Generator(device=self.device).manual_seed(seed)

    # ---------------------------------------------------------------- loading
    def new_call(self) -> None:
        """Start a call: each loaded track's files are stat'ed again, once, at its next use."""
        self._checked.clear()

    def track(self, name: str) -> dict:
        d = str(_track_dir(name))
        old = self.tracks.get(d)
        if old is not None:
            if d in self._checked:
                return old
            self._checked.add(d)
            if _dir_state(d) == old["state"]:
                return old
            del self.tracks[d]          # the track was rewritten: read it again
        from .tracks import gtrack_info

        if int(gtrack_info(name).get("dimensions", 1) or 1) != 1:
            raise NotImplementedError(f"2D track {name} is not supported on torch")
        torch, dev = self.torch, self.device
        state = _dir_state(d)
        a = _load_track_arrays(name, self.names, self.threads, self.cache_dir)
        if self.dtype == torch.float16:
            v = np.asarray(a["v"])
            top = float(np.nanmax(np.abs(v))) if v.size and not np.isnan(v).all() else 0.0
            if top > float(torch.finfo(torch.float16).max):
                raise ValueError(f"track {name} holds values up to {top:g}, past float16's 65504; "
                                 'use dtype="float32" or "bfloat16"')
        n = torch.as_tensor(np.asarray(a["n"]), device=dev)
        off = torch.cat([torch.zeros(1, dtype=torch.int64, device=dev), n.cumsum(0)])
        t: dict[str, Any] = {"off": off, "n": n}
        if int(a["kind"][0]) == 0:
            t["kind"], t["binsize"] = "dense", int(a["binsize"][0])
            t["v"] = torch.from_numpy(np.ascontiguousarray(a["v"])).to(dev, self.dtype)
        else:
            t["kind"] = "sparse"
            cidx = torch.repeat_interleave(torch.arange(len(n), device=dev), n)
            t["gs"] = torch.from_numpy(np.ascontiguousarray(a["s"])).to(dev) + self.base[cidx]
            t["ge"] = torch.from_numpy(np.ascontiguousarray(a["e"])).to(dev) + self.base[cidx]
            t["v"] = torch.from_numpy(np.ascontiguousarray(a["v"])).to(dev, self.dtype)
        t["state"] = state
        self.tracks[d] = t
        self._checked.add(d)
        return t

    def seq(self):
        if self._seq is None:
            a = _load_seq(self.names, self.threads, self.cache_dir)
            n = self.torch.as_tensor(np.asarray(a["n"]), device=self.device)
            self._seq = {"codes": self.torch.from_numpy(np.ascontiguousarray(a["codes"])).to(self.device),
                         "off": self.torch.cat([n.new_zeros(1), n.cumsum(0)])}
        return self._seq

    # ---------------------------------------------------------------- queries
    def intervals(self, df: pd.DataFrame):
        """(chrom index, start, end) tensors of an intervals DataFrame."""
        c = df["chrom"].astype(str).map(self.cid).to_numpy(np.int64)
        t = self.torch
        return tuple(t.as_tensor(np.array(x, dtype=np.int64), device=self.device)
                     for x in (c, df["start"], df["end"]))

    def bins(self, c, s, e, binsize: int):
        """misha's fixed-bin iterator over intervals: bins on the binsize grid of the chromosome,
        cut by the interval ends. Returns (chrom, start, end, interval index)."""
        t = self.torch
        k0 = t.div(s, binsize, rounding_mode="floor")
        k1 = t.div(e + binsize - 1, binsize, rounding_mode="floor")
        cnt = (k1 - k0).clamp(min=0)
        row = t.repeat_interleave(t.arange(len(s), device=s.device), cnt)
        first = t.cumsum(cnt, 0) - cnt
        k = k0[row] + t.arange(len(row), device=s.device) - first[row]
        bs = t.maximum(k * binsize, s[row])
        be = t.minimum((k + 1) * binsize, e[row])
        return c[row], bs, be, row

    # ---------------------------------------------------------------- items
    def _chunks(self, nq: int, width: int):
        step = max(1, self.chunk // max(1, width))
        for a in range(0, nq, step):
            yield slice(a, min(nq, a + step))

    def _count_chunks(self, cnt):
        """(rows, width) blocks covering every row with cnt > 0: all rows at once when they fit
        self.chunk cells, otherwise rows sorted by cnt, so each block pads only to its own largest
        count."""
        K = int(cnt.max().item()) if len(cnt) else 0
        if K == 0:
            return
        if len(cnt) * K <= self.chunk:
            yield slice(None), K
            return
        order = self.torch.argsort(cnt)
        cs = cnt[order].cpu().numpy()
        a = int(np.searchsorted(cs, 1))
        while a < len(cs):
            # grow the block while its padded size fits (cs is sorted, so cs[b - 1] is its width)
            step = max(1, self.chunk // max(1, int(cs[min(len(cs) - 1, a + 1023)])))
            b = min(len(cs), a + step)
            while b > a + 1 and (b - a) * int(cs[b - 1]) > self.chunk:
                b = a + max(1, (b - a) // 2)
            yield order[a:b], int(cs[b - 1])
            a = b

    def _dense_items(self, t, c, s, e):
        """First track bin and number of bins that each interval touches."""
        torch = self.torch
        tb = t["binsize"]
        sb = torch.div(s, tb, rounding_mode="floor")
        eb = torch.minimum(torch.div(e + tb - 1, tb, rounding_mode="floor"), t["n"][c])
        return sb, (eb - sb).clamp(min=0)

    def _sparse_items(self, t, c, s, e):
        torch = self.torch
        gs, ge = self.base[c] + s, self.base[c] + e
        lo = torch.searchsorted(t["ge"], gs, right=True)
        hi = torch.searchsorted(t["gs"], ge, right=False)
        return lo, (hi - lo).clamp(min=0)

    def reduce(self, track: str, c, s, e, func: str = "avg", param: Any = None, mask=None,
               vtrack: bool = False):
        """The value of func over each interval [s, e) of chromosome c (no shifts: the caller
        applies and clips them). Intervals with s >= e are NaN. mask: merged filter intervals as
        (global start, global end) tensors; items wholly inside them are left out, and an
        interval wholly inside them is NaN. vtrack: the value of a vtrack (pymisha gives the avg
        and sum of a Sparse source in double, not rounded to float)."""
        torch = self.torch
        t = self.track(track)
        func = {"mean": "avg", "std": "stddev"}.get(func, func)
        if func not in _ITEM_FUNCS:
            raise NotImplementedError(f"vtrack function {func} is not supported on torch")
        s, e = self._clip(c, s, e)
        empty = s >= e
        items = self._dense_items if t["kind"] == "dense" else self._sparse_items
        first, cnt = items(t, c, s, e)
        cnt = torch.where(empty, 0, cnt)
        out = torch.full((len(s),), float("nan"), dtype=torch.float64, device=self.device)
        for sl, Kc in self._count_chunks(cnt):
            k = torch.arange(Kc, device=self.device)
            csl, ssl, esl = c[sl], s[sl], e[sl]
            fsl = first[sl]
            cnt_sl = cnt[sl]
            if t["kind"] == "dense":
                tb = t["binsize"]
                flat = t["off"][csl][:, None] + fsl[:, None] + k
                a = (fsl[:, None] + k) * tb
                b = a + tb
            else:
                flat = (fsl[:, None] + k).clamp(max=len(t["v"]) - 1)
                a = t["gs"][flat] - self.base[csl][:, None]
                b = t["ge"][flat] - self.base[csl][:, None]
            inb = k < cnt_sl[:, None]
            v = t["v"][flat.clamp(max=len(t["v"]) - 1)].float()
            ok = inb & ~torch.isnan(v)
            if mask is not None:
                a, b = torch.maximum(a, ssl[:, None]), torch.minimum(b, esl[:, None])
                ok &= ~self._masked(csl, a, b, mask)
                if func in ("avg", "sum"):
                    out[sl] = self._finish_parts(func, v, ok, self._part(csl, a, mask))
                    continue
            rnd = not (vtrack and t["kind"] == "sparse" and func in ("avg", "sum"))
            out[sl] = self._finish(func, param, v, ok, rnd)
        if func == "nearest" and t["kind"] == "sparse":
            out = self._sparse_nearest(t, c, s, e, cnt, first, out)
        elif func in ("exists", "size"):
            out = torch.where(empty, float("nan"), torch.nan_to_num(out, nan=0.0))
        if mask is not None:
            out = torch.where(self._masked(c, s[:, None], e[:, None], mask)[:, 0], float("nan"), out)
        return out

    def _clip(self, c, s, e):
        """Intervals cut to their chromosome [0, size): what lies outside has no values."""
        L = self.sizes[c]
        return s.clamp(min=0).minimum(L), e.clamp(min=0).minimum(L)

    def _part(self, c, a, mask):
        """A label of the unmasked part of the query that holds the first unmasked base of each
        item segment starting at a: the number of filter intervals ending at or before it."""
        torch = self.torch
        ms, me = mask
        ga = a + self.base[c][:, None]
        j = torch.searchsorted(ms, ga.contiguous(), right=True) - 1
        jc = j.clamp(min=0)
        u = torch.where((j >= 0) & (me[jc] > ga), me[jc], ga)
        return torch.searchsorted(me, u.contiguous(), right=True)

    def _finish_parts(self, func, v, ok, part):
        """sum and avg of a filtered vtrack as pymisha (R misha 5.15): each unmasked part's sum, or
        mean, rounded to float, then the parts' sums, or means weighted by their counts, in double."""
        torch = self.torch
        Q, K = v.shape
        # parts in order along K: a new group where the label differs from the previous read item's
        lab = torch.where(ok, part, -1)
        pos = torch.where(ok, torch.arange(K, device=v.device), -1)
        prev_pos = torch.cat([torch.full((Q, 1), -1, device=v.device, dtype=pos.dtype),
                              torch.cummax(pos, 1).values[:, :-1]], 1)
        prev_ok_lab = torch.where(prev_pos >= 0, lab.gather(1, prev_pos.clamp(min=0)), -1)
        start = ok & (lab != prev_ok_lab)
        g = torch.cumsum(start.long(), 1) - 1
        g = torch.where(ok, g, K)  # unread items go to a spare slot
        psum = torch.zeros(Q, K + 1, dtype=torch.float64, device=v.device)
        pcnt = torch.zeros(Q, K + 1, dtype=torch.float64, device=v.device)
        psum.scatter_add_(1, g, torch.where(ok, v.double(), 0.0))
        pcnt.scatter_add_(1, g, ok.double())
        psum, pcnt = psum[:, :K], pcnt[:, :K]
        has = pcnt > 0
        mean = (psum / pcnt.clamp(min=1)).float().double() * pcnt
        terms = psum.float().double() if func == "sum" else mean
        tot = torch.where(has, terms, 0.0).sum(1)
        n = pcnt.sum(1)
        r = tot if func == "sum" else tot / n
        return torch.where(n > 0, r, float("nan"))

    def _masked(self, c, a, b, mask):
        torch = self.torch
        ms, me = mask
        if len(ms) == 0:
            return torch.zeros_like(a, dtype=torch.bool)
        ga, gb = a + self.base[c][:, None], b + self.base[c][:, None]
        j = torch.searchsorted(ms, ga.contiguous(), right=True) - 1
        return (j >= 0) & (me[j.clamp(min=0)] >= gb)

    def _finish(self, func, param, v, ok, rnd=True):
        torch = self.torch
        n = ok.sum(1)
        vd = torch.where(ok, v.double(), 0.0)
        nan = float("nan")
        if func in ("avg", "sum", "nearest"):
            sm = vd.sum(1)
            r = sm if func == "sum" else sm / n
            return torch.where(n > 0, r.float().double() if rnd else r, nan)
        if func in ("min", "max"):
            fill = float("inf") if func == "min" else -float("inf")
            w = torch.where(ok, v, fill)
            r = w.amin(1) if func == "min" else w.amax(1)
            return torch.where(n > 0, r.double(), nan)
        if func == "stddev":
            mean = vd.sum(1) / n.clamp(min=1)
            m2 = torch.where(ok, (v.double() - mean[:, None]) ** 2, 0.0).sum(1)
            return torch.where(n > 1, torch.sqrt(m2 / (n - 1).clamp(min=1)).float().double(), nan)
        if func in ("exists", "size"):
            return (n > 0).double() if func == "exists" else n.double()
        if func in ("first", "last"):
            idx = torch.arange(v.shape[1], device=v.device).expand_as(v)
            pick = torch.where(ok, idx, v.shape[1] if func == "first" else -1)
            j = pick.amin(1) if func == "first" else pick.amax(1)
            r = v.gather(1, j.clamp(0, v.shape[1] - 1)[:, None])[:, 0].double()
            return torch.where(n > 0, r, nan)
        if func == "quantile":
            p = min(max(float(param), 0.0), 1.0)
            srt = torch.where(ok, v, float("inf")).sort(1).values
            idx = (n - 1).clamp(min=0).double() * p
            i1, i2 = idx.floor().long(), idx.ceil().long()
            w = idx - i1
            r = srt.gather(1, i1[:, None])[:, 0].double() * (1 - w) + srt.gather(1, i2[:, None])[:, 0].double() * w
            return torch.where(n > 0, r.float().double(), nan)
        if func == "sample":
            u = torch.rand(len(n), generator=self.gen, device=v.device, dtype=torch.float64)
            j = (u * n).long().clamp(max=(n - 1).clamp(min=0))
            pos = (ok.cumsum(1) <= j[:, None]).sum(1)  # the position of the j-th valid item
            r = v.gather(1, pos.clamp(max=v.shape[1] - 1)[:, None])[:, 0].double()
            return torch.where(n > 0, r, nan)
        if func == "lse":
            w = torch.where(ok, v.double(), -float("inf"))
            return torch.where(n > 0, torch.logsumexp(w, 1).float().double(), nan)
        raise NotImplementedError(func)

    def _sparse_nearest(self, t, c, s, e, cnt, lo, out):
        """Intervals without an overlapping item take the value of the closest item of the
        chromosome (the earlier one on a tie), as GenomeTrackSparse::read_interval."""
        torch = self.torch
        none = (cnt == 0) & (s < e)
        if not bool(none.any()) or len(t["gs"]) == 0:
            return out
        q = none.nonzero()[:, 0]
        cq = c[q]
        gs, ge = self.base[cq] + s[q], self.base[cq] + e[q]
        b = lo[q]                     # first item ending after the start: starts at or after the end
        a = b - 1
        n_all = len(t["gs"])
        a_ok = (a >= t["off"][cq]) & (a >= 0)
        b_ok = b < t["off"][cq + 1]
        ac, bc = a.clamp(0, n_all - 1), b.clamp(0, n_all - 1)
        da = (gs - t["ge"][ac]).abs().minimum((t["gs"][ac] - ge).abs())
        db = (t["gs"][bc] - ge).abs().minimum((t["ge"][bc] - gs).abs())
        use_a = a_ok & (~b_ok | (da <= db))
        pick = torch.where(use_a, ac, bc)
        val = torch.where(a_ok | b_ok, t["v"][pick].double(), float("nan"))
        out = out.clone()
        out[q] = val
        return out

    # ---------------------------------------------------------------- PWM
    def pwm(self, cfg: dict, c, s, e, func: str):
        """pwm (log-sum-exp over positions) and pwm.max of a PSSM over each interval: positions
        that start in [s, e), the motif running past e with extend, never past the chromosome."""
        torch = self.torch
        pssm = cfg["pssm"]
        p = np.asarray(pssm.to_numpy(float) if isinstance(pssm, pd.DataFrame) else pssm, dtype=np.float64)
        if p.shape[1] != 4:
            p = p.T
        prior = float(cfg.get("prior", 0.01) if cfg.get("prior") is not None else 0.01)
        if prior > 0:
            p = p + prior
        p = p / p.sum(1, keepdims=True)
        W = p.shape[0]
        bidirect = bool(cfg.get("bidirect", True) if cfg.get("bidirect") is not None else True)
        strand = int(cfg.get("strand", 1) if cfg.get("strand") is not None else 1)
        extend = cfg.get("extend", True)
        extend = True if extend is None else bool(extend)
        if not bidirect and strand not in (1, -1):
            raise NotImplementedError("pwm strand other than 1/-1")
        cdtype = getattr(torch, cfg.get("_gpu_dtype", "float32"))
        logp = torch.as_tensor(np.log(p).T.copy(), device=self.device, dtype=cdtype)  # (4, W)
        sq = self.seq()
        L = self.sizes[c]
        s, e = self._clip(c, s, e)
        pend = torch.minimum(e if extend else e - W + 1, L - W + 1)  # positions [s, pend)
        npos = (pend - s).clamp(min=0)
        out = torch.full((len(s),), float("nan"), dtype=torch.float64, device=self.device)
        P = int(npos.max().item()) if len(npos) else 0
        if P == 0:
            return out
        lut = torch.eye(5, 4, dtype=cdtype, device=self.device)
        wf = logp[None]
        wr = logp.flip(0).flip(1)[None]
        ones = torch.ones(1, 1, W, dtype=cdtype, device=self.device)
        for sl in self._chunks(len(s), P + W):
            Pc = int(npos[sl].max().item())
            if Pc == 0:
                continue
            idx = s[sl][:, None] + torch.arange(Pc + W - 1, device=self.device)
            inside = idx < L[sl][:, None]
            g = sq["off"][c[sl]][:, None] + idx
            codes = torch.where(inside, sq["codes"][g.clamp(max=len(sq["codes"]) - 1)], 4)
            x = lut[codes.long()].transpose(1, 2)
            fwd = torch.nn.functional.conv1d(x, wf)[:, 0]
            rev = torch.nn.functional.conv1d(x, wr)[:, 0]
            one = (fwd if strand == 1 else rev).double()
            sc = torch.logaddexp(fwd.double(), rev.double()) if bidirect else one
            hasn = torch.nn.functional.conv1d((x.sum(1, keepdim=True) == 0).to(cdtype), ones)[:, 0] > 0
            sc = torch.where(hasn, -float("inf"), sc)
            valid = torch.arange(Pc, device=self.device) < npos[sl][:, None]
            sc = torch.where(valid, sc, -float("inf"))
            r = sc.amax(1) if func == "pwm.max" else torch.logsumexp(sc, 1)
            out[sl] = torch.where(npos[sl] > 0, r.float().double(), float("nan"))
        return torch.where(s < e, out, float("nan"))

    # ---------------------------------------------------------------- vtracks and expressions
    def vtrack(self, name: str, c, s, e):
        from . import _shared

        cfg = _shared._VTRACKS[name]
        func = str(cfg.get("func") or "avg").lower()
        src = cfg.get("src")
        if func not in _PWM_FUNCS and {"mean": "avg", "std": "stddev"}.get(func, func) not in _ITEM_FUNCS:
            raise NotImplementedError(f"vtrack {name}: function {func} is not supported on torch")
        known = _VT_KEYS | (_PWM_KEYS if func in _PWM_FUNCS else set())
        for k, v in cfg.items():
            if k not in known and v is not None and not k.startswith("_gpu"):
                raise NotImplementedError(f"vtrack {name}: {k} is not supported on torch")
        ss, es = int(cfg.get("sshift") or 0), int(cfg.get("eshift") or 0)
        s2 = (s + ss).clamp(min=0)
        e2 = self.torch.minimum(e + es, self.sizes[c])
        flt = cfg.get("filter")
        mask = None
        if flt is not None and len(flt):
            if func not in _FILTER_FUNCS:
                raise NotImplementedError(f"vtrack {name}: a filter with {func} is not supported on torch")
            key = cfg.get("filter_key") or id(flt)
            if key not in self._masks:
                self._masks[key] = self._mask(flt)
            mask = self._masks[key]
        if func in _PWM_FUNCS:
            if mask is not None:
                raise NotImplementedError(f"vtrack {name}: a filter with {func} is not supported on torch")
            return self.torch.where(s2 < e2, self.pwm(cfg, c, s2, e2, func), float("nan"))
        if not isinstance(src, str):
            raise NotImplementedError(f"vtrack {name}: a source that is not a track is not supported on torch")
        return self.reduce(src, c, s2, e2, func, cfg.get("params"), mask, vtrack=True)

    def _mask(self, flt: pd.DataFrame):
        df = flt.sort_values(["chrom", "start"])
        c = df["chrom"].astype(str).map(self.cid).to_numpy(np.int64)
        base = self.base.cpu().numpy()
        gs = df["start"].to_numpy(np.int64) + base[c]
        ge = df["end"].to_numpy(np.int64) + base[c]
        o = np.argsort(gs, kind="stable")
        gs, ge = gs[o], ge[o]
        # gvtrack_filter stores the filter canonical: sorted, merged, touching ones joined
        t = self.torch
        return t.as_tensor(gs, device=self.device), t.as_tensor(ge, device=self.device)

    def eval(self, expr: str, c, s, e, float64: bool = True):
        """The value of a track expression over each interval (c, s, e): float64 tensor (Q,)."""
        from ._safe_eval import compile_safe_expression
        from .expr import _parse_expr_vars

        tracks, vtracks = _expr_names(expr)
        new, _, _, var_map = _parse_expr_vars(expr, tracks, vtracks)
        vals = {}
        for safe, nm in var_map.items():
            v = self.vtrack(nm, c, s, e) if nm in vtracks else self.reduce(nm, c, s, e, "avg")
            vals[safe] = v if float64 else v.float()
        if len(var_map) == 1 and new.strip() == next(iter(var_map)):
            return next(iter(vals.values())).double()
        code = compile_safe_expression(new, set(var_map))
        ns = dict(vals)
        ns["np"] = ns["numpy"] = _TorchNP()
        ns["abs"] = self.torch.abs
        r = eval(code, {"__builtins__": {}}, ns)  # noqa: S307 - validated by compile_safe_expression
        if not isinstance(r, self.torch.Tensor):
            r = self.torch.full((len(s),), float(r), device=self.device)
        return r.double()


_DEFAULT: dict[tuple, Resident] = {}


def _device(device: Any):
    """torch.device of device (default cuda if available), with the index of a bare "cuda"."""
    torch = _torch()
    d = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if d.type == "cuda" and d.index is None:
        d = torch.device("cuda", torch.cuda.current_device())
    return d


def resident(device: Any = None, **kw) -> Resident:
    """A Resident per (database, device, options), reused across calls. Tracks are keyed by their
    directory and checked against their files on each call, so a rewritten track or another
    loaded dataset is read again. Residents of another database are freed. Each distinct
    dtype, cache_dir or threads keeps its own copy of the tracks; clear() frees them all."""
    from . import _shared

    dev = _device(device)
    root = str(_shared._GROOT)
    for k in [k for k in _DEFAULT if k[0] != root]:
        del _DEFAULT[k]
    key = (root, str(dev), tuple(sorted(kw.items())))
    if key not in _DEFAULT:
        _DEFAULT[key] = Resident(device=dev, **kw)
    return _DEFAULT[key]


def clear() -> None:
    """Drop the data that gextract_torch and gextract(device=) keep between calls."""
    _DEFAULT.clear()


# --------------------------------------------------------------------------- iterators

_MAX_BINS = 1 << 24   # iterator intervals evaluated at once by gextract_torch


def _scope(r: Resident, intervals) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The scope intervals in genome order (chrom, start; ties in input order), checked as
    gextract checks them, and the input row of each."""
    from .intervals import gintervals_all, gintervals_load

    if intervals is None:
        intervals = gintervals_all()
    elif isinstance(intervals, str):
        intervals = gintervals_load(intervals)
    if not isinstance(intervals, pd.DataFrame) or "chrom1" in intervals.columns:
        raise NotImplementedError("only 1D intervals are supported on torch")
    names = intervals["chrom"].astype(str)
    c = names.map(r.cid)
    if c.isna().any():
        raise ValueError(f'Chromosome "{names[c.isna()].iloc[0]}" does not exist')
    c = c.to_numpy(np.int64)
    s = intervals["start"].to_numpy(np.int64)
    e = intervals["end"].to_numpy(np.int64)
    size = r.sizes.cpu().numpy()[c]
    for bad, msg in ((s < 0, "start coordinate must be greater or equal than zero"),
                     (s >= e, "start coordinate must be lesser than end coordinate"),
                     (e > size, "end coordinate exceeds chromosome boundaries")):
        if bad.any():
            j = int(np.flatnonzero(bad)[0])
            raise ValueError(f"Interval ({names.iloc[j]}, {s[j]}, {e[j]}): {msg}")
    order = np.lexsort((s, c))
    return c[order], s[order], e[order], order


def _intersect(r: Resident, scope, ic, is_, ie):
    """Iterator intervals (ic, is_, ie: sorted, not overlapping) cut by each scope interval, in
    scope order: (chrom, start, end, scope row)."""
    c, s, e, _ = scope
    base = r.base.cpu().numpy()
    igs, ige = base[ic] + is_, base[ic] + ie
    gs, ge = base[c] + s, base[c] + e
    lo = np.searchsorted(ige, gs, side="right")
    hi = np.searchsorted(igs, ge, side="left")
    cnt = np.maximum(hi - lo, 0)
    row = np.repeat(np.arange(len(c)), cnt)
    k = lo[row] + np.arange(len(row)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    return c[row], np.maximum(igs[k], gs[row]) - base[c[row]], np.minimum(ige[k], ge[row]) - base[c[row]], row


def _iterator_spec(r: Resident, exprs: list[str], iterator):
    """An integer bin size, iterator intervals (chrom index, start, end; sorted, overlaps merged),
    or "scope" (each scope interval is a row)."""
    from .extract import _implicit_iterator
    from .intervals import gintervals_canonic, gintervals_load
    from .tracks import gtrack_exists, gtrack_info

    if isinstance(iterator, (int, np.integer)) and not isinstance(iterator, bool):
        if iterator <= 0:
            raise ValueError("iterator bin size must be positive")
        return int(iterator)
    if iterator is None:
        iterator = _implicit_iterator(exprs)     # gextract's rules and errors
        if iterator is None:
            return "scope"
        if isinstance(iterator, (int, np.integer)):
            return int(iterator)
    if isinstance(iterator, str) and gtrack_exists(iterator):
        if int(gtrack_info(iterator).get("dimensions", 1) or 1) != 1:
            raise NotImplementedError(f"2D track {iterator} is not supported on torch")
        t = r.track(iterator)
        if t["kind"] == "dense":
            return t["binsize"]
        base = r.base.cpu().numpy()
        gs, ge = t["gs"].cpu().numpy(), t["ge"].cpu().numpy()
        ic = np.repeat(np.arange(len(r.names)), t["n"].cpu().numpy())
        return ic, gs - base[ic], ge - base[ic]
    if isinstance(iterator, str):
        iterator = gintervals_load(iterator)
    if isinstance(iterator, pd.DataFrame):
        # overlapping intervals are merged, touching ones kept apart, as gextract does
        it = gintervals_canonic(iterator[["chrom", "start", "end"]], unify_touching_intervals=False)
        c, s, e, _ = _scope(r, it)
        return c, s, e
    raise NotImplementedError(f"iterator {iterator!r} is not supported on torch")


def _rows(r: Resident, exprs: list[str], intervals, iterator):
    """Iterator intervals in gextract's order, in pieces of at most _MAX_BINS: yields numpy
    (chrom, start, end, intervalID) per piece."""
    scope = _scope(r, intervals)
    spec = _iterator_spec(r, exprs, iterator)
    c, s, e, order = scope
    if isinstance(spec, str):     # "scope"
        t = r.torch
        for a in range(0, max(len(c), 1), _MAX_BINS):
            sl = slice(a, a + _MAX_BINS)
            yield tuple(t.as_tensor(x[sl], device=r.device) for x in (c, s, e, order[sl] + 1))
        return
    if isinstance(spec, int):
        b = spec
        # long intervals cut on the bin grid, so a piece never holds more than _MAX_BINS bins
        span = _MAX_BINS * b
        n_piece = np.maximum(1, -(-(e - s // span * span) // span))
        row = np.repeat(np.arange(len(c)), n_piece)
        j = np.arange(len(row)) - np.repeat(np.cumsum(n_piece) - n_piece, n_piece)
        ps = np.where(j == 0, s[row], (s[row] // span + j) * span)
        pe = np.minimum((s[row] // span + j + 1) * span, e[row])
        nb = -(-pe // b) - ps // b
        group = np.cumsum(nb) // _MAX_BINS
        cut = np.flatnonzero(np.r_[True, group[1:] != group[:-1], True])
        t = r.torch
        for a, z in zip(cut[:-1], cut[1:], strict=True):
            tc, ts, te = (t.as_tensor(x[a:z], device=r.device) for x in (c[row], ps, pe))
            bc, bs, be, brow = r.bins(tc, ts, te, b)
            yield bc, bs, be, t.as_tensor(order[row[a:z]], device=r.device)[brow] + 1
        return
    ic, is_, ie = spec
    xc, xs, xe, xrow = _intersect(r, scope, ic, is_, ie)
    t = r.torch
    for a in range(0, max(len(xc), 1), _MAX_BINS):
        sl = slice(a, a + _MAX_BINS)
        yield tuple(t.as_tensor(x[sl], device=r.device) for x in (xc, xs, xe, order[xrow][sl] + 1))


def gextract_torch(expr: str | list[str], intervals: pd.DataFrame | str | None = None, iterator: Any = None,
                   colnames: list[str] | None = None, *, device: Any = None, dtype: str = "float32",
                   cache_dir: str | None = None, threads: int = 16) -> dict[str, Any]:
    """Return track expression values as torch tensors, computed on a GPU or on the CPU.

    The same values as :func:`gextract`, evaluated by torch. Tracks are read from the database
    into the memory of ``device`` once and kept between calls, so a later call over any
    intervals costs a gather. Supported: Dense and Sparse tracks (per-chromosome and indexed),
    virtual tracks with the functions avg, sum, min, max, nearest, stddev, quantile, exists,
    size, first, last, lse, sample, pwm and pwm.max, with ``sshift``/``eshift`` and filters (for
    avg, sum, min, max, stddev, quantile, exists, size, first and last), and expressions with the
    numpy functions of misha expressions. Anything else raises ``NotImplementedError``.

    Values equal :func:`gextract`'s with ``dtype="float32"``, except: lse and pwm agree within
    float rounding (about 1e-6 relative); sample draws from torch's generator, not misha's; and
    quantile is exact where :func:`gextract` estimates it from a sample of 10000 values (a
    window holding more values than that).

    Parameters
    ----------
    expr : str or list of str
        Track expressions.
    intervals : DataFrame or str, optional
        Scope: 1D intervals or the name of an intervals set. Default: the whole genome.
    iterator : int, str or DataFrame, optional
        A bin size, a track name, intervals, or None for the expression's own iterator, as in
        :func:`gextract`.
    colnames : list of str, optional
        Keys of the values in the result. Default: the expressions.
    device : str or torch.device, optional
        Default ``"cuda"`` when a GPU is available, otherwise ``"cpu"``.
    dtype : {"float32", "float16", "bfloat16"}
        Storage of track values on the device. float32 keeps the values; float16 and bfloat16
        take half the memory and keep about 3 and 2 significant digits. float16 raises for a
        track with values past 65504.
    cache_dir : str, optional
        A node-local directory for the decoded tracks, keyed by the track files' path, size and
        modification time; later sessions read it instead of the database. Old entries are not
        removed.
    threads : int
        Chromosomes read in parallel when a track is loaded.

    Returns
    -------
    dict
        ``chrom`` (int64 index into ``gintervals_all()``), ``start``, ``end``, ``intervalID``
        (1-based row of ``intervals``) and one float64 tensor per expression, in the row order of
        :func:`gextract`.

    See Also
    --------
    gextract : The CPU version; ``gextract(..., device="cuda")`` returns its DataFrame.
    GpuWindows : Training batches gathered on the device.

    Examples
    --------
    >>> import pymisha as pm
    >>> import pytest
    >>> torch = pytest.importorskip("torch")
    >>> _ = pm.gdb_init_examples()
    >>> v = pm.gextract_torch("dense_track", pm.gintervals(1, 0, 200), iterator=50, device="cpu")
    >>> v["dense_track"]
    tensor([0.1778, 0.1600, 0.1800, 0.1600], dtype=torch.float64)
    """
    r = resident(device, dtype=dtype, cache_dir=cache_dir, threads=threads)
    return _extract(r, expr, intervals, iterator, colnames)


def _extract(r: Resident, expr, intervals, iterator, colnames) -> dict[str, Any]:
    t = r.torch
    exprs = [expr] if isinstance(expr, str) else list(expr)
    names = list(colnames) if colnames is not None else exprs
    if len(names) != len(exprs):
        raise ValueError("colnames must have one name per expression")
    r.new_call()
    parts: dict[str, list] = {k: [] for k in ("chrom", "start", "end", "intervalID", *names)}
    for c, s, e, iid in _rows(r, exprs, intervals, iterator):
        for k, v in zip(("chrom", "start", "end", "intervalID"), (c, s, e, iid), strict=True):
            parts[k].append(v)
        for n, x in zip(names, exprs, strict=True):
            parts[n].append(r.eval(x, c, s, e))
    return {k: t.cat(v) if v else t.empty(0, device=r.device) for k, v in parts.items()}


def _gextract_frame(expr, intervals, iterator, colnames, device, res: Resident | None = None) -> pd.DataFrame | None:
    """gextract(..., device=...): the DataFrame of gextract, values computed by torch."""
    r = res or resident(device)
    exprs = [expr] if isinstance(expr, str) else list(expr)
    names = [colnames] if isinstance(colnames, str) else (list(colnames) if colnames is not None else exprs)
    v = _extract(r, exprs, intervals, iterator, names)
    if len(v["start"]) == 0:
        return None
    # chrom as gextract gives it: str on pandas 3, object on pandas 2
    out = pd.DataFrame({"chrom": np.asarray(r.names, dtype=object)[v["chrom"].cpu().numpy()],
                        "start": v["start"].cpu().numpy(), "end": v["end"].cpu().numpy()})
    for n in names:
        out[n] = v[n].cpu().numpy()
    out["intervalID"] = v["intervalID"].cpu().numpy()
    return out


# --------------------------------------------------------------------------- training batches

def _pack_2bit(codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Four bases per byte (N stored as A) and a bit mask of the N positions."""
    n = len(codes)
    c = np.zeros((n + 3) // 4 * 4, dtype=np.uint8)
    c[:n] = np.where(codes < 4, codes, 0)
    q = c.reshape(-1, 4)
    packed = (q[:, 0] | (q[:, 1] << 2) | (q[:, 2] << 4) | (q[:, 3] << 6)).astype(np.uint8)
    return packed, np.packbits(codes == 4, bitorder="little")


class GpuWindows:
    """Sequence and track signals held on a device, served as training batches.

    Each target is a track expression, evaluated once over the whole genome in bins of
    ``binsize`` (with the values of :func:`gextract` at ``iterator=binsize``) and kept on the
    device in ``dtype``; the genome is kept as one byte per base (``seq="uint8"``), or as two
    bits plus a mask of the N bases (``seq="2bit"``, a quarter of the memory). A batch is then
    a gather, with reverse complement and shift jitter applied on the device.

    Parameters
    ----------
    targets : dict or list of str, optional
        Names to track expressions (a list uses each expression as its name). None: sequence only.
    binsize : int
        Bin size of the targets, in bp.
    seq : {"uint8", "2bit", None}
        How the genome is held; None holds no sequence.
    dtype : {"float16", "bfloat16", "float32"}
        Storage and output dtype of the targets and of the one-hot sequence. float16 raises
        for values past 65504.
    device : str or torch.device, optional
        Default ``"cuda"`` when a GPU is available, otherwise ``"cpu"``.
    cache_dir : str, optional
        Node-local cache of the decoded tracks and sequence, as in :func:`gextract_torch`.
    threads : int
        Chromosomes read in parallel when a track is loaded.

    Examples
    --------
    >>> import pymisha as pm
    >>> import pytest
    >>> torch = pytest.importorskip("torch")
    >>> _ = pm.gdb_init_examples()
    >>> src = pm.GpuWindows({"d": "dense_track"}, binsize=50, device="cpu")
    >>> iv = pm.gintervals([1, 1, 2], [0, 1000, 5000], [1000, 2000, 6000])
    >>> x, y = next(src.batches(iv, batch_size=2, rc=True, shift=3, epoch=0))
    >>> tuple(x.shape), tuple(y.shape)
    ((2, 4, 1000), (2, 1, 20))
    """

    def __init__(self, targets: dict[str, str] | list[str] | None = None, binsize: int = 32, *,
                 seq: str | None = "uint8", dtype: str = "float16", device: Any = None,
                 cache_dir: str | None = None, threads: int = 16):
        if seq not in ("uint8", "2bit", None):
            raise ValueError('seq must be "uint8", "2bit" or None')
        if dtype not in ("float16", "bfloat16", "float32"):
            raise ValueError('dtype must be "float16", "bfloat16" or "float32"')
        self._r = Resident(device=device, dtype="float32", threads=threads, cache_dir=cache_dir)
        torch, r = self._r.torch, self._r
        self.device, self.dtype, self.binsize, self.seq = r.device, getattr(torch, dtype), int(binsize), seq
        if isinstance(targets, dict):
            self.names, exprs = list(targets), list(targets.values())
        else:
            self.names = exprs = list(targets or [])
        sizes = r.sizes.cpu().numpy()
        nb = -(-sizes // self.binsize)
        self._boff = torch.as_tensor(np.r_[0, np.cumsum(nb)], device=r.device)
        y = torch.empty((int(nb.sum()), len(exprs)), dtype=self.dtype, device=r.device)
        r.new_call()
        allc = torch.arange(len(sizes), device=r.device)
        for a in range(len(sizes)):
            c, s, e, _ = r.bins(allc[a:a + 1], torch.zeros(1, dtype=torch.int64, device=r.device),
                                r.sizes[a:a + 1], self.binsize)
            for p in range(0, len(c), _MAX_BINS):
                sl = slice(p, p + _MAX_BINS)
                for j, x in enumerate(exprs):
                    v = r.eval(x, c[sl], s[sl], e[sl])
                    if self.dtype == torch.float16 and bool((v[v.isfinite()].abs() > 65504).any()):
                        raise ValueError(f"target {self.names[j]} has values past float16's 65504; "
                                         'use dtype="float32" or "bfloat16"')
                    y[int(self._boff[a]) + p:int(self._boff[a]) + p + len(c[sl]), j] = v.to(self.dtype)
        self._y = y
        r.tracks.clear()            # the source tracks are not needed for batches
        if seq is not None:
            sq = r.seq()
            self._seq_off = sq["off"]
            if seq == "uint8":
                self._codes = sq["codes"]
            else:
                packed, nmask = _pack_2bit(sq["codes"].cpu().numpy())
                self._packed = torch.from_numpy(packed).to(r.device)
                self._nmask = torch.from_numpy(nmask).to(r.device)
                r._seq = None       # extract() of a pwm reads the sequence again

    def _gather_codes(self, c, start, length):
        torch, r = self._r.torch, self._r
        idx = start[:, None] + torch.arange(length, device=r.device)
        inside = (idx >= 0) & (idx < r.sizes[c][:, None])
        g = (self._seq_off[c][:, None] + idx).clamp(min=0)
        if self.seq == "uint8":
            codes = self._codes[g.clamp(max=len(self._codes) - 1)]
        else:
            g = g.clamp(max=len(self._packed) * 4 - 1)
            two = (self._packed[g >> 2] >> ((g & 3) * 2).to(torch.uint8)) & 3
            isn = (self._nmask[g >> 3] >> (g & 7).to(torch.uint8)) & 1
            codes = torch.where(isn.bool(), 4, two.to(torch.int64)).to(torch.uint8)
        return torch.where(inside, codes, 4)

    def batches(self, intervals: pd.DataFrame, batch_size: int, *, shift: int = 0, rc: bool = False,
                crop: int = 0, strand_pairs: list | None = None, seed: int = 60427, epoch: int = 0,
                shuffle: bool = True, drop_last: bool = False):
        """Yield batches ``(x, y)`` of windows, gathered on the device.

        Parameters
        ----------
        intervals : DataFrame
            Windows of one width, a multiple of ``binsize``, starting on the bin grid.
        batch_size : int
            Windows per batch.
        shift : int
            Shift jitter of the sequence: each window's sequence moves by a draw from
            ``[-shift, shift]`` bp. The targets do not move.
        rc : bool
            Reverse-complement half of the windows (drawn per window): the sequence, the order of
            the target bins, and the targets named in ``strand_pairs`` swapped.
        crop : int
            Target bins dropped at each end.
        strand_pairs : list of pairs, optional
            Targets (names or indices) that hold the two strands of one signal.
        seed, epoch : int
            The window order and the draws depend only on these, not on the device or process.
        shuffle : bool
            Shuffle the windows (False: their order in ``intervals``).
        drop_last : bool
            Drop a last batch smaller than ``batch_size``.

        Yields
        ------
        x : Tensor
            One-hot sequence ``(B, 4, width)`` (A, C, G, T; N all zero), or None with ``seq=None``.
        y : Tensor
            Targets ``(B, n_targets, width / binsize - 2 * crop)``. A bin without a value (most
            bins of a Sparse track, NaN in the track) is NaN: mask it out of the loss.
        """
        torch, r = self._r.torch, self._r
        sc = _scope(r, intervals)
        c, s, e = (torch.as_tensor(x, device=r.device) for x in sc[:3])
        width = e - s
        if len(s) == 0:
            return
        L = int(width[0])
        if bool((width != L).any()) or L % self.binsize or bool((s % self.binsize != 0).any()):
            raise ValueError("windows must have one width, a multiple of binsize, and start on the bin grid")
        nb = L // self.binsize
        if 2 * crop >= nb:
            raise ValueError("crop leaves no bins")
        # input order, so the windows (and so the batches) do not depend on how they were sorted
        inv = np.empty(len(s), dtype=np.int64)
        inv[sc[3]] = np.arange(len(s))
        c, s = c[torch.as_tensor(inv, device=r.device)], s[torch.as_tensor(inv, device=r.device)]
        n = len(s)
        g = torch.Generator().manual_seed(seed * 1_000_003 + epoch)
        order = torch.randperm(n, generator=g) if shuffle else torch.arange(n)
        perm = torch.arange(len(self.names))
        for a, b in strand_pairs or []:
            ia = self.names.index(a) if isinstance(a, str) else int(a)
            ib = self.names.index(b) if isinstance(b, str) else int(b)
            perm[ia], perm[ib] = ib, ia
        perm = perm.to(r.device)
        lut = torch.eye(5, 4, dtype=self.dtype, device=r.device)
        k = torch.arange(nb, device=r.device)
        for bi, a in enumerate(range(0, n, batch_size)):
            idx = order[a:a + batch_size]
            if drop_last and len(idx) < batch_size:
                break
            gb = torch.Generator().manual_seed(int(np.random.SeedSequence([seed, epoch, bi]).generate_state(1)[0]))
            flip = (torch.rand(len(idx), generator=gb) < 0.5) if rc else torch.zeros(len(idx), dtype=torch.bool)
            jit = (torch.randint(-shift, shift + 1, (len(idx),), generator=gb) if shift
                   else torch.zeros(len(idx), dtype=torch.int64))
            idx, flip, jit = idx.to(r.device), flip.to(r.device), jit.to(r.device)
            cb, sb = c[idx], s[idx]
            x = None
            if self.seq is not None:
                codes = self._gather_codes(cb, sb + jit, L)
                rcc = torch.where(codes < 4, 3 - codes, codes).flip(-1)
                codes = torch.where(flip[:, None], rcc, codes)
                x = lut[codes.long()].transpose(1, 2)
            yb = self._y[self._boff[cb][:, None] + sb[:, None] // self.binsize + k]   # (B, nb, T)
            yb = torch.where(flip[:, None, None], yb.flip(1)[..., perm], yb)
            if crop:
                yb = yb[:, crop:nb - crop]
            yield x, yb.transpose(1, 2)

    def extract(self, expr: str | list[str], intervals: pd.DataFrame | str | None = None, iterator: Any = None,
                colnames: list[str] | None = None) -> dict[str, Any]:
        """:func:`gextract_torch` on this object's device and cache (tracks are read again as needed)."""
        return _extract(self._r, expr, intervals, iterator, colnames)
