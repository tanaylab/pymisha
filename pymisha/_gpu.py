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
double, unrounded, as pymisha's C++ returns them). pwm and potts agree within float rounding.
lse of a Dense track matches; lse of a Sparse or Array track differs more the more values a
window holds, since the C++ adds them one at a time in float and this module in double. The
sequence vtracks (pwm*, kmer.*, masked.*, potts*) are computed in _gpu_seq.
quantile is exact; gextract samples the values of a window that holds more than
CONFIG['max_data_size'] of them.
sample draws from torch's generator.

Loaded tracks are kept per device and checked against their files (size, mtime, inode) as a call
reads them: track.idx once a call, the file of a chromosome when the call first reads it. A track
whose checked files changed is read again; clear() frees them.
"""
from __future__ import annotations

import ast
import functools
import hashlib
import math
import operator
import os
import re
import struct
import tempfile
import types
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import _logic
from ._logic import Logical

# functions computed here from the padded block of items
_ITEM_FUNCS = {"avg", "mean", "sum", "min", "max", "nearest", "stddev", "std", "quantile",
               "sample", "exists", "size", "first", "last", "lse"}
# functions whose value over a row combines exactly from the values over pieces of its items
_WIDE_FUNCS = {"avg", "sum", "nearest", "min", "max", "stddev", "exists", "size", "first", "last"}
_FILTER_FUNCS = {"avg", "mean", "sum", "min", "max", "stddev", "std", "quantile", "exists", "size",
                 "first", "last"}
# vtrack keys the evaluator reads; any other key with a value raises NotImplementedError, so a
# parameter it does not know is never silently ignored
_VT_KEYS = {"src", "func", "params", "sshift", "eshift", "filter", "filter_key", "filter_stats",
            "dim"}      # dim: refused, as under any 1D iterator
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


# (database open count, root) -> _db_layout() of that open
_LAYOUT: dict[tuple, tuple] = {}


def _db_layout() -> tuple:
    """The current database's root, chromosome names and sizes: what the flat layout of the
    data held on a device was built from. Kept per database open (the chromosomes change only
    when a database is opened), so a call costs no read of the chromosomes; the same object is
    returned until the next open."""
    from . import _shared

    key = (_shared._DB_GEN, str(_shared._GROOT))
    got = _LAYOUT.get(key)
    if got is None:
        names, sizes = _genome()
        got = (str(_shared._GROOT), tuple(names), tuple(int(x) for x in sizes))
        _LAYOUT.clear()
        _LAYOUT[key] = got
    return got


def _same_layout(a: tuple, b: tuple) -> bool:
    return a is b or a == b


def _chrom_file_names(name: str) -> tuple[str, ...]:
    """The file names tried for chromosome ``name`` in a track directory, in order: the name,
    then with "chr" removed or added."""
    stripped = name[3:] if name.startswith("chr") else name
    return tuple(dict.fromkeys((name, stripped, "chr" + stripped)))


def _chrom_file(d: Path, name: str) -> Path | None:
    for n in _chrom_file_names(name):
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
    from ._shared import _map_threads

    return _map_threads(one, range(len(names)), threads), files


def _cache_key(kind: str, files: list[Path], extra: str = "") -> str:
    h = hashlib.sha1(f"{kind}|{extra}".encode())
    for f in files:
        st = f.stat()
        h.update(os.fsencode(os.path.realpath(f)) + f"|{st.st_size}|{st.st_mtime_ns}".encode())
    return h.hexdigest()[:20]


def _remove_stale_tmp(cache_dir: Path) -> None:
    """Reclaim only private PyMisha staging directories from dead local processes."""
    import shutil

    for p in cache_dir.glob(".pymisha-cache-*"):
        match = re.fullmatch(r"\.pymisha-cache-([1-9][0-9]{0,8})-[a-z0-9_]{8}", p.name)
        if not match or p.is_symlink() or not (p / ".staging").is_file():
            continue
        try:
            os.kill(int(match[1]), 0)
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
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache_dir, prefix=f".pymisha-cache-{os.getpid()}-") as stage:
        (Path(stage) / ".staging").touch()
        tmp = Path(stage) / "data"
        tmp.mkdir()
        for k, v in arrs.items():
            np.save(tmp / f"{k}.npy", v)
        (tmp / "done").touch()
        try:
            os.rename(tmp, d)
        except OSError:
            if not done.exists():
                raise
    return arrs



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
        # a chromosome without data: no file, or an empty slice of an indexed track
        blobs = [b if b is not None and len(b) >= 4 else None for b in blobs]
        sigs = {struct.unpack_from("<i", b)[0] for b in blobs if b is not None}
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
        if sigs == {-8}:
            from ._gpu_vt import parse_array_blobs

            return parse_array_blobs(track, blobs)
        if len(sigs) == 1 and min(sigs) > 0:
            parts = [np.frombuffer(b, np.float32, offset=4) if b is not None else np.empty(0, np.float32)
                     for b in blobs]
            v = np.concatenate(parts)
            v[np.isinf(v)] = np.nan  # a stored inf reads as missing (read_bins_bulk)
            return {"kind": np.array([0]), "binsize": np.array([sigs.pop()]), "v": v,
                    "n": np.array([len(p) for p in parts], dtype=np.int64)}
        raise NotImplementedError(f"track {track}: only Dense, Sparse and Array tracks are supported "
                                  f"(signatures {sigs})")

    return _cached(cache_dir, key, build)


def _fasta_blobs(fa: Path, names: list[str], sizes: tuple | None = None,
                 bad: dict[int, str] | None = None) -> list[np.ndarray]:
    """The bases of each chromosome of an indexed FASTA, line ends dropped. The .fai is checked
    against the file as gsetroot checks it (db._read_fai), and the length of each chromosome in
    it against ``sizes`` (the session's chromosome sizes): another length means the FASTA was
    replaced since gsetroot read its index. Errors name the user's files. A chromosome whose
    bases hold a line end (the line width of its record is not the file's) is an error, or with
    ``bad`` given, N bases and its error in ``bad``: the CPU fails only the reads of it."""
    from ._shared import _pymisha
    from .db import _fasta_shown, _read_fai

    fasta, fai_shown = _fasta_shown(fa.parent.parent)    # the user's files, for messages

    def failed(ex):
        return _pymisha.error(f"Failed to open {fasta}: {getattr(ex, 'strerror', None) or ex}")

    try:
        size_ = os.path.getsize(fa)
    except OSError as ex:
        raise failed(ex) from None
    fai = {r[0]: [int(x) for x in r[1:5]] for r in _read_fai(Path(f"{fa}.fai"), size_, fai_shown)}
    try:
        raw = np.memmap(fa, np.uint8, mode="r") if size_ else np.empty(0, np.uint8)   # memmap refuses an empty file
    except (OSError, ValueError) as ex:
        raise failed(ex) from None
    out: list[np.ndarray] = []
    for i, n in enumerate(names):
        if n not in fai:
            if sizes is not None:
                raise _pymisha.error(f"Chromosome {n} is not in the FASTA index {fai_shown}: the FASTA {fasta} is not "
                                     "the one gsetroot opened; call gsetroot again to read the FASTA as it is now")
            raise _pymisha.error(f"Chromosome {n} is not in the FASTA index")
        size, off, lb, lby = fai[n]
        if sizes is not None and size != sizes[i]:
            raise _pymisha.error(f"The FASTA {fasta} is not the one gsetroot opened: its index {fai_shown} gives "
                                 f"chromosome {n} {size} bases, the genome has {sizes[i]}; call gsetroot "
                                 "again to read the FASTA as it is now")
        if size == 0:
            out.append(np.empty(0, np.uint8))
            continue
        if size <= lb:      # one line (the line width may be far larger than the file)
            blk = np.asarray(raw[off:off + size])
        else:               # rows * lby is at most about twice the record, which fits in the file
            rows = -(-size // lb)
            blk = np.asarray(raw[off:off + rows * lby])
            blk = np.pad(blk, (0, rows * lby - len(blk))).reshape(rows, lby)[:, :lb].reshape(-1)[:size]
        if (blk == 10).any() or (blk == 13).any():
            msg = (f"The FASTA index {fai_shown} does not match {fasta}: a read of {n} has a line end "
                   "among the bases; rebuild the index with samtools faidx")
            if bad is None:
                raise _pymisha.error(msg)
            bad[i] = msg
            blk = np.full(size, ord("N"), np.uint8)
        out.append(np.ascontiguousarray(blk))   # a strided view when a line holds one base
    return out


def _seq_file(d: Path, name: str) -> Path:
    """The sequence file of chromosome ``name`` in the per-chromosome directory ``d``
    (db._resolve_seq_file); when there is none, the last file the CPU reader tries
    (``chr<name>.seq`` for a name without the prefix), which its error names."""
    from .db import _resolve_seq_file

    try:
        return Path(_resolve_seq_file(d, name))
    except FileNotFoundError:
        return d / (f"{name}.seq" if name.startswith("chr") else f"chr{name}.seq")


def _seq_files(names: list[str]) -> tuple[Path, list[Path]]:
    """The sequence directory of the current database and the files the genome is read from
    (for a per-chromosome database one per chromosome, present or not)."""
    from . import _shared
    from .db import _is_fasta_root

    d = Path(str(_shared._GROOT)) / "seq"
    if _is_fasta_root(d.parent):
        return d, [d / "genome.fa", d / "genome.fa.fai"]
    if (d / "genome.idx").exists():
        return d, [d / "genome.idx", d / "genome.seq"]
    return d, [_seq_file(d, n) for n in names]


def _stat(p: Path) -> tuple[int, int, int, int] | None:
    """(size, mtime, inode, device) of a file, None when it cannot be stat'ed. The inode tells
    a file replaced by a rename (rsync -a, cp -p then mv) that kept the size and mtime."""
    try:
        st = os.stat(p)
    except OSError:
        return None
    return st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev


class _SeqState:
    """The genome's files as they were when it was read: ``d`` (the seq directory), ``files``,
    the ``_stat`` of each in ``stats``, the chromosome ``sizes`` the genome is laid out by, and
    ``key`` (a hash of all of it). ``per_chrom``: one file per chromosome (in the order of the
    names), whose set is then followed through the mtime of the directory (``dir_stat``);
    ``missing``: the chromosomes whose file is not there, which only reads of them refuse (as
    the CPU reader does)."""

    def __init__(self, names: list[str], sizes):
        self.d, self.files = _seq_files(names)
        self.sizes = tuple(int(x) for x in sizes)
        self.per_chrom = self.files[0].name not in ("genome.fa", "genome.idx")
        self.dir_stat = _stat(self.d) if self.per_chrom else None
        self.stats = [_stat(f) for f in self.files]
        self.missing = frozenset(i for i, st in enumerate(self.stats) if st is None) if self.per_chrom \
            else frozenset()
        h = hashlib.sha1(b"seq|")
        h.update(np.asarray(self.sizes, dtype=np.int64).tobytes())
        for f, st in zip(self.files, self.stats, strict=True):
            if st is None and not self.per_chrom:
                from ._shared import _pymisha
                from .db import _fasta_shown

                shown = _fasta_shown(self.d.parent)[f.name == "genome.fa.fai"] if f.name.startswith("genome.fa") else f
                raise _pymisha.error(f"Failed to open {shown}: No such file or directory")
            h.update(os.fsencode(os.path.realpath(f)) + f"|{st}".encode())
        self.key = h.hexdigest()[:20]

    def missing_error(self, i: int) -> Exception:
        """The CPU reader's error for chromosome ``i``, whose file is missing."""
        from ._shared import _pymisha

        err: Exception = _pymisha.error(f"Reading sequence file {self.files[i]} failed: No such file or directory")
        return err

    def check_missing(self, chroms: list[int] | None) -> None:
        """Raise the CPU reader's error if a file of the chromosomes ``chroms`` (None: all) is missing."""
        if self.missing:
            hit = self.missing if chroms is None else self.missing.intersection(chroms)
            if hit:
                raise self.missing_error(min(hit))

    def changed(self, names: list[str]) -> bool:
        """Whether the files the genome is read from are no longer these: a whole-genome file
        (FASTA, index, genome.seq) of another size, mtime or inode, or a per-chromosome
        directory whose entries changed (its mtime) into other files. The per-chromosome files
        themselves are compared by ``changed_chroms``."""
        if not self.per_chrom:
            return any(_stat(f) != st for f, st in zip(self.files, self.stats, strict=True))
        if _stat(self.d) == self.dir_stat:
            return False
        try:
            new = _SeqState(names, self.sizes)
        except Exception:  # noqa: BLE001 - the directory is no longer readable as it was
            return True
        if new.key != self.key:
            return True
        self.dir_stat = new.dir_stat
        return False

    def changed_chroms(self, chroms) -> bool:
        """Whether the per-chromosome file of any of the chromosome indices ``chroms`` was
        rewritten, replaced, removed or put back (another size, mtime or inode)."""
        return self.per_chrom and any(_stat(self.files[i]) != self.stats[i] for i in chroms)


class _TrackFiles:
    """The files a track held on a device was read from, as they were then (``_stat``):
    track.idx and track.dat, and for a per-chromosome track the file of each chromosome, with
    the names tried before it (``_chrom_file_names``), which were missing. ``unchanged`` checks
    them as the CPU reader stats the files of a track: track.idx and track.dat once a call, the
    file of a chromosome when a call first reads the chromosome."""

    def __init__(self, d: Path, names: list[str]):
        self.d, self.names = d, names
        self.idx = _stat(d / "track.idx")
        self.dat = _stat(d / "track.dat") if self.idx is not None else None
        self.chroms = None if self.idx is not None else [self._chrom(i) for i in range(len(names))]
        self.call = -1              # the call (Resident._call) that checked the files last
        self.seen: set[int] = set()     # the chromosomes whose file that call checked

    def _chrom(self, i: int) -> tuple:
        out = []
        for n in _chrom_file_names(self.names[i]):
            out.append(_stat(self.d / n))
            if out[-1] is not None:
                break
        return tuple(out)

    def checked(self, call: int) -> None:
        """Record that call ``call`` read the files as they are now (the track was just read)."""
        self.call, self.seen = call, set(range(len(self.names)))

    def unchanged(self, call: int, chroms: set[int] | None) -> bool:
        """Whether the files are those the track was read from: track.idx and track.dat at the
        first check of call ``call``, and the file of each chromosome of ``chroms`` (None: all)
        that the call has not checked yet (another size, mtime or inode, a file removed, or one
        put where there was none, is a change)."""
        if call != self.call:
            self.call, self.seen = call, set()
            if _stat(self.d / "track.idx") != self.idx or (
                    self.idx is not None and _stat(self.d / "track.dat") != self.dat):
                return False
        if self.chroms is None:
            return True
        todo = [i for i in (range(len(self.names)) if chroms is None else chroms) if i not in self.seen]
        if any(self._chrom(i) != self.chroms[i] for i in todo):
            return False
        self.seen.update(todo)
        return True


def _fit(blob, size: int) -> tuple[np.ndarray, int]:
    """A chromosome's bytes as the CPU reads them for a chromosome of ``size`` bases, and how
    many of them the file holds: the bytes past the size are never read, and positions past the
    end of a shorter file read nothing, which the device holds as N (a chromosome without its
    file is all N)."""
    a = np.empty(0, np.uint8) if blob is None else np.frombuffer(blob, np.uint8) if isinstance(blob, bytes) \
        else np.asarray(blob, np.uint8)
    if len(a) >= size:
        return a[:size], size
    return np.concatenate([a, np.full(size - len(a), ord("N"), np.uint8)]), len(a)


def _genome_blobs(st: _SeqState, names: list[str], threads: int, held: list | None = None,
                  bad: dict[int, str] | None = None) -> list[np.ndarray]:
    """The bytes of each chromosome, as many as its size (``_fit``), from the files of ``st``.
    ``held``, if given, receives the number of bases each file holds (its size or less); ``bad``
    the chromosomes of a FASTA that cannot be read, with their error (``_fasta_blobs``)."""
    from ._shared import _map_threads, _pymisha

    d, files = st.d, st.files
    if files[0].name == "genome.fa":
        out = _fasta_blobs(files[0], names, st.sizes, {} if bad is None else bad)
        if held is not None:
            held.extend(st.sizes)
        return out
    if files[0].name == "genome.idx":
        blobs, _ = _chrom_blobs(d, names, "genome.seq", "genome.idx", b"MISHAIDX", threads)
    else:
        def one(i):
            if i in st.missing:
                return None
            try:
                return files[i].read_bytes()
            except OSError as ex:
                raise _pymisha.error(f"Reading sequence file {files[i]} failed: {ex.strerror}") from None
        blobs = _map_threads(one, range(len(files)), threads)
    fits = [_fit(b, n) for b, n in zip(blobs, st.sizes, strict=True)]
    if held is not None:
        held.extend(x[1] for x in fits)
    return [x[0] for x in fits]


def _load_seq(names: list[str], threads: int, cache_dir: str | None, state: _SeqState) -> Any:
    def build():
        held: list[int] = []
        bad: dict[int, str] = {}
        from ._shared import _map_threads

        blobs = _genome_blobs(state, names, threads, held, bad)
        n = np.array([len(b) for b in blobs], dtype=np.int64)
        # NumPy releases the GIL for the lookup. Write disjoint slices in chromosome
        # order, limiting each worker's temporary codes to one block.
        block = 1 << 22
        if threads <= 1 or n.sum() <= block:
            codes = _CODE_LUT[np.concatenate(blobs)] if blobs else np.empty(0, np.uint8)
        else:
            codes = np.empty(int(n.sum()), np.uint8)
            offsets = n.cumsum() - n

            def encode(job):
                i, start = job
                pos = offsets[i] + start
                part = blobs[i][start:start + block]
                codes[pos:pos + len(part)] = _CODE_LUT[part]

            _map_threads(encode, ((i, j) for i, b in enumerate(blobs) for j in range(0, len(b), block)), threads)
        return {"codes": codes, "n": n,
                "held": np.array(held, dtype=np.int64),
                "bad_ids": np.array(sorted(bad), dtype=np.int64),
                "bad_msgs": np.array([bad[i] for i in sorted(bad)], dtype=str)}

    return _cached(cache_dir, lambda: state.key, build)


# the entry of Resident._checked for the genome's files
_SEQ_CHECK = "\0seq"


class _SeqArrays(dict):
    """The genome on one device in one form (a dict of tensors, with the offsets ``off``), and
    ``bad``: the chromosomes that cannot be read, with the error a read of them raises."""

    bad: dict[int, str]

    def check(self, chroms) -> None:
        """Raise the error of the first of the chromosomes ``chroms`` (None: all) in ``bad``."""
        if self.bad:
            hit = set(self.bad) if chroms is None else set(self.bad).intersection(chroms)
            if hit:
                from ._shared import _pymisha

                raise _pymisha.error(self.bad[min(hit)])


# The genome per (device, form, source files): one copy on a device for everything that holds
# it (Resident.seq, GpuWindows), freed when nothing holds it any more.
_SEQS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()


def _device_seq(device, names: list[str], threads: int, cache_dir: str | None, form: str,
                state: _SeqState) -> _SeqArrays:
    """The genome of the current database on ``device``: ``codes`` (one uint8 code per base) for
    form "uint8", or ``packed`` and ``nmask`` (``_pack_2bit``) for "2bit"; and ``off`` (the
    flat offset of each chromosome, and the total). Each chromosome holds its size in bases
    (``_fit``), so a read never crosses into the next one; ``held``: how many of them its file
    holds (less than the size for a sequence file shorter than chrom_sizes.txt says). Shared with every other holder of
    the same form on the device; the files' sizes, mtimes and inodes are part of the key, so a
    rewritten genome is read again."""
    torch = _torch()
    key = (str(device), form, state.key)
    s = _SEQS.get(key)
    if s is None:
        a = _load_seq(names, threads, cache_dir, state)
        n = torch.as_tensor(np.asarray(a["n"]), device=device)
        s = _SeqArrays(off=torch.cat([n.new_zeros(1), n.cumsum(0)]),
                       held=torch.as_tensor(np.asarray(a["held"]), device=device))
        s.bad = dict(zip(np.asarray(a["bad_ids"]).tolist(), np.asarray(a["bad_msgs"]).tolist(), strict=True))
        if form == "uint8":
            s["codes"] = torch.from_numpy(np.ascontiguousarray(a["codes"])).to(device)
        else:
            packed, nmask = _pack_2bit(np.asarray(a["codes"]))
            s["packed"], s["nmask"] = torch.from_numpy(packed).to(device), torch.from_numpy(nmask).to(device)
        _SEQS[key] = s
    return s


# --------------------------------------------------------------------------- expressions

class _TorchNP:
    """Stands in for ``np`` in a track expression evaluated on tensors. Each function returns what
    numpy returns for the same input: numpy picks the result dtype (it is called on empty arrays of
    the inputs' dtypes), and NaN, -0 and ties follow numpy's rules. A call without a tensor
    argument is numpy's own; a function not supported on torch raises NotImplementedError when
    an argument holds a tensor. A number (np.nan, np.newaxis) is numpy's; any other name is a
    _NumpyName and a submodule a _TorchNP."""

    nan = float("nan")
    inf = float("inf")
    pi = float(np.pi)
    e = float(np.e)
    _NAMES = ("abs", "log", "log2", "log10", "log1p", "exp", "expm1", "sqrt", "sign", "floor", "ceil",
              "round", "isnan", "isfinite", "isinf", "maximum", "minimum", "fmax", "fmin", "where", "tanh",
              "sin", "cos", "nan_to_num", "logical_and", "logical_or", "logical_not", "clip", "power",
              "absolute", "fabs", "square", "negative", "positive", "rint", "trunc", "exp2", "tan", "sinh",
              "cosh", "arcsin", "arccos", "arctan", "arcsinh", "arccosh", "arctanh", "signbit", "float32",
              "float64", "arctan2", "hypot", "logaddexp", "copysign", "float_power", "add",
              "subtract", "multiply", "divide", "true_divide", "floor_divide", "mod", "remainder", "fmod",
              "greater", "greater_equal", "less", "less_equal", "equal", "not_equal", "logical_xor",
              "bitwise_and", "bitwise_or", "bitwise_xor", "invert")
    # keyword arguments taken besides the positional ones of numpy's signature
    _KW = {"round": ("decimals",), "nan_to_num": ("copy", "nan", "posinf", "neginf"),
           "clip": ("a_min", "a_max", "min", "max")}

    def __init__(self, mod: Any = np, path: str = "np"):
        self._mod, self._path = mod, path

    def __getattr__(self, name):
        return _numpy_attr(getattr(self._mod, name), f"{self._path}.{name}",
                           name if self._mod is np and name in self._NAMES else None)


def _is_constant(v) -> bool:
    return v is None or isinstance(v, (bool, int, float, complex, str, bytes, np.generic))


def _numpy_attr(v: Any, path: str, name: str | None = None) -> Any:
    """A numpy attribute as a track expression sees it: a number or string as it is, a module as
    a _TorchNP, anything else (functions, types, ufunc methods, objects such as np.r_) as a
    _NumpyName."""
    if isinstance(v, types.ModuleType):
        return _TorchNP(v, path)
    if _is_constant(v):
        return v
    return _numpy_name(v, path, name)


# methods of a ufunc that reduce or combine the elements of an array (np.add.reduce)
_UFUNC_METHODS = frozenset(("reduce", "accumulate", "reduceat", "outer", "at"))


class _NumpyName:
    """A numpy callable or object as a track expression sees it: with an argument holding a
    tensor, computed by _np_call (a name of _TorchNP._NAMES) or refused with NotImplementedError;
    numpy's own otherwise. Its attributes are _numpy_attr's. As an operand, index or argument it
    is the numpy object (np.array(1, dtype=np.int8))."""

    def __init__(self, v: Any, path: str, name: str | None):
        self._v, self._path, self._name = v, path, name

    def __call__(self, *args, **kw):
        if self._name is not None:
            return _np_call(self._name, args, kw)
        args, kw = _unwrap(args), _unwrap(kw)
        if _holds_tensor((args, kw)):
            owner = getattr(self._v, "__self__", None)
            if isinstance(owner, np.ufunc) and self._path.rsplit(".", 1)[-1] in _UFUNC_METHODS:
                raise NotImplementedError(f"{self._path} of a track value is not supported on torch (on numpy "
                                          "arrays it computes over each chunk of iterator intervals)")
            raise NotImplementedError(f"{self._path} is not supported on torch")
        return self._v(*args, **kw)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return _numpy_attr(getattr(self._v, name), f"{self._path}.{name}")


_NUMPY_NAMES: dict[str, _NumpyName] = {}


def _numpy_name(v: Any, path: str, name: str | None) -> _NumpyName:
    """One _NumpyName per numpy name (np.int8 == np.int8 as in numpy)."""
    w = _NUMPY_NAMES.get(path)
    if w is None or w._v is not v:
        w = _NUMPY_NAMES[path] = _NumpyName(v, path, name)
    return w


def _unwrap(x):
    """x with each _NumpyName, also inside lists, tuples and dicts, replaced by its numpy object."""
    if isinstance(x, _NumpyName):
        return x._v
    if type(x) in (list, tuple):
        return type(x)(map(_unwrap, x))
    if type(x) is dict:
        return {k: _unwrap(v) for k, v in x.items()}
    return x


def _holds_tensor(x) -> bool:
    """Whether x is a tensor or a list, tuple, set, dict or slice holding one."""
    if isinstance(x, _torch().Tensor) or _is_tensor_logical(x):
        return True
    if isinstance(x, (list, tuple, set, frozenset)):
        return any(map(_holds_tensor, x))
    if isinstance(x, dict):
        return any(_holds_tensor(k) or _holds_tensor(v) for k, v in x.items())
    if isinstance(x, slice):
        return _holds_tensor((x.start, x.stop, x.step))
    return False


# --------------------------------------------------------------------------- the evaluator's checks
# _BinopCalls rewrites an expression so that each of its constructs that can meet a tensor is one
# of these calls (or of the builtins below).

def _truth(x) -> bool:
    """The truth value of x (if, and, or, not): of a tensor of more than one element numpy's error,
    of one NotImplementedError (numpy gives the value of a chunk of iterator intervals of one
    element, and the CPU's C++ scan raises for its buffer of several)."""
    x = _true(x)
    if isinstance(x, _torch().Tensor):
        if x.numel() != 1:
            raise ValueError("The truth value of an array with more than one element is ambiguous. "
                             "Use a.any() or a.all()")
        raise NotImplementedError("the truth value of a track value (if, and, or, not, chained or builtin "
                                  "comparisons) is not supported on torch")
    return bool(x)


def _not(x) -> bool:
    return not _truth(x)


def _contains(a, b) -> bool:
    """a in b. With a tensor in a or b: in a list or tuple Python's test of each element (is, then
    ==, through _binop and _truth); in a set or dict numpy's error (an array is unhashable); in
    a tensor or any other object NotImplementedError (in an array numpy reduces the comparison
    over each chunk of iterator intervals)."""
    if not (_holds_tensor(a) or _holds_tensor(b)):
        return _unwrap(a) in _unwrap(b)
    if type(b) in (list, tuple):
        return any(x is a or _truth(_binop("Eq", x, a)) for x in b)
    if isinstance(b, (set, frozenset, dict)):
        if _holds_tensor(a):
            raise TypeError("unhashable type: 'numpy.ndarray'")
        return _unwrap(a) in b      # its keys hold no tensor (_hashable)
    raise NotImplementedError("'in' with a track value is not supported on torch")


def _hashable(x):
    """x as an element of a set or a key of a dict, its numpy names as their numpy objects (as
    _contains and _getitem look them up): a tensor raises numpy's error."""
    if isinstance(x, (_torch().Tensor, tuple, frozenset)) and _holds_tensor(x):
        raise TypeError("unhashable type: 'numpy.ndarray'")
    return _unwrap(x)


def _getitem(v, i):
    """v[i]: of a tensor only v[...], v[:], v[::1] and v[()] (v itself; any other index selects
    within a chunk of iterator intervals), and a tensor as an index NotImplementedError."""
    v, i = _value(_unwrap(v)), _unwrap(i)
    if _holds_tensor(i):
        raise NotImplementedError("a track value as an index is not supported on torch")
    if isinstance(v, _torch().Tensor):
        whole = type(i) is slice and i.start is None and i.stop is None and \
            (i.step is None or (type(i.step) is int and i.step == 1))
        if i is Ellipsis or (type(i) is tuple and not i) or whole:
            return v
        raise NotImplementedError("indexing a track value is not supported on torch (on numpy arrays it "
                                  "indexes each chunk of iterator intervals)")
    return v[i]


def _attr(v, name: str):
    """v.name: an attribute of np (a _TorchNP or _NumpyName); of a number or string
    NotImplementedError (its methods would take tensors)."""
    if isinstance(v, (_TorchNP, _NumpyName)):
        return getattr(v, name)
    raise NotImplementedError(f"attribute {name} of a {type(v).__name__} is not supported on torch")


def _no_tensor(f: str, args: tuple, kw: dict) -> None:
    if _holds_tensor((args, kw)):
        raise NotImplementedError(f"builtin {f}() of a track value is not supported on torch")


def _abs(*args, **kw):
    if len(args) == 1 and not kw and isinstance(args[0], _torch().Tensor):
        return _np_call("abs", args, {})
    _no_tensor("abs", args, kw)
    return abs(*_unwrap(args), **_unwrap(kw))


def _round(*args, **kw):
    if args and isinstance(args[0], _torch().Tensor):
        raise TypeError("type numpy.ndarray doesn't define __round__ method")
    if _holds_tensor((args, kw)):
        raise TypeError("only integer scalar arrays can be converted to a scalar index")
    return round(*_unwrap(args), **_unwrap(kw))


def _scalar(f):
    """The builtin float or int: of a tensor numpy's error (only a 0-d array converts)."""
    def g(*args, **kw):
        if args and isinstance(args[0], _torch().Tensor):
            raise TypeError("only 0-dimensional arrays can be converted to Python scalars")
        _no_tensor(f.__name__, args, kw)
        return f(*_unwrap(args), **_unwrap(kw))
    g.__name__ = f.__name__
    return g


def _bool(*args, **kw):
    if len(args) == 1 and not kw:
        return _truth(_unwrap(args[0]))
    return bool(*args, **kw)


def _reduction(f):
    """The builtin f (min or max). Of a single tensor NotImplementedError (on numpy arrays it
    reduces each chunk of iterator intervals); of tensors among other values too (it takes the
    truth value of their comparison), and with a key; of a list or tuple of one tensor that
    tensor, of an empty one the default."""
    def g(*args, **kw):
        if not _holds_tensor((args, kw)):
            return f(*_unwrap(args), **_unwrap(kw))
        if "key" in kw:
            raise NotImplementedError(f"builtin {f.__name__}() with a key and a track value is not supported on torch")
        if len(args) == 1 and type(args[0]) in (list, tuple) and set(kw) <= {"default"}:
            if len(args[0]) == 1:
                return args[0][0]
            if not args[0] and kw:
                return kw["default"]
        if len(args) == 1 and isinstance(args[0], _torch().Tensor):
            raise NotImplementedError(f"builtin {f.__name__}() of a track value is not supported on torch "
                                      "(on numpy arrays it reduces each chunk of iterator intervals)")
        raise NotImplementedError(f"builtin {f.__name__}() comparing track values is not supported on torch "
                                  "(it takes the truth value of an array)")
    g.__name__ = f.__name__
    return g


def _of_values(f):
    """f of its arguments with a Logical of tensors as numbers (_value)."""
    def g(*args, **kw):
        if any(map(_is_tensor_logical, args)):
            args = tuple(_value(a) if _is_tensor_logical(a) else a for a in args)
        return f(*args, **kw)
    g.__name__ = f.__name__
    return g


# the builtins a track expression may call (_safe_eval), as they act on numpy arrays
_BUILTINS = {k: _of_values(f) for k, f in {
    "abs": _abs, "min": _reduction(min), "max": _reduction(max), "round": _round, "float": _scalar(float),
    "int": _scalar(int), "bool": _bool}.items()}


def _np_dtype(dt) -> Any:
    return _torch().empty(0, dtype=dt).numpy().dtype


# numpy dtypes a tensor computes in (numpy's unsigned integers past uint8 and long double are not)
_TORCH_DTYPES = frozenset(np.dtype(t) for t in (np.bool_, np.uint8, np.int8, np.int16, np.int32, np.int64,
                                                np.float16, np.float32, np.float64))
# numpy dtypes computed in int64 (which holds every value, and wraps as they do) and cast to at the end
_VIA_INT64 = frozenset(np.dtype(t) for t in (np.uint16, np.uint32))


def _torch_dtype(dt, name: str, vals: tuple) -> tuple[Any, Any]:
    """(the torch dtype np.<name> is computed in, the torch dtype its result is cast to or None) for
    numpy's result dtype dt; NotImplementedError (naming the numpy scalar type that brings it in)
    for one torch cannot compute exactly."""
    dt = np.dtype(dt)
    torch = _torch()
    if dt in _VIA_INT64:
        return torch.int64, torch.from_numpy(np.empty(0, dt)).dtype
    if dt not in _TORCH_DTYPES:
        src = sorted({type(a).__name__ for a in vals if isinstance(a, np.generic) and a.dtype not in _TORCH_DTYPES})
        frm = f" (from a numpy {src[0]} value)" if src else ""
        raise NotImplementedError(f"np.{name}: numpy computes this in {dt}{frm}, which is not supported on torch")
    return torch.from_numpy(np.empty(0, dt)).dtype, None


def _power_of_ten(n: int) -> float:
    """10**n as numpy's round computes it."""
    if n < 9:
        return float(10 ** n)
    r = 1e9
    for _ in range(n - 9):
        r *= 10.0
    return r


def _out_of_range_compare(name: str, args: tuple, dt) -> bool | None:
    """numpy's comparison of an integer array with a Python int its dtype dt cannot hold: the
    same answer for every element. None if no operand is such an int."""
    if dt.kind not in "iu":
        return None
    info = np.iinfo(dt)
    for i, v in enumerate(args):
        if type(v) is int and not info.min <= v <= info.max:
            # v on the right: x < v (or x <= v) when v is past the largest value; on the left, x > v
            true = ("less", "less_equal") if (v > info.max) == (i == 1) else ("greater", "greater_equal")
            return name in true or name == "not_equal"
    return None


_FLIP = {"less": "greater", "less_equal": "greater_equal", "greater": "less", "greater_equal": "less_equal",
         "equal": "equal", "not_equal": "not_equal"}
_I64 = np.iinfo(np.int64)


def _compare_exact(name: str, args: tuple, ref):
    """np.<name> (a comparison) where numpy compares in a type torch does not have (an unsigned
    integer past 8 bits, long double), in which every operand value is exact: the comparison of
    the values themselves. Two tensors are integers (in int64); a number against a tensor is
    compared as a fraction."""
    from fractions import Fraction

    torch = _torch()
    a, b = args
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        if a.is_floating_point() or b.is_floating_point():
            raise NotImplementedError(f"np.{name}: this comparison is not supported on torch")
        return getattr(torch, _COMPARE[name])(a.long(), b.long())
    if not isinstance(a, torch.Tensor):
        name, a, b = _FLIP[name], b, a
    x = a
    v: Any = b[()] if isinstance(b, np.ndarray) else b      # a 0-d array as its numpy scalar

    def full(val: bool):
        return torch.full(ref.shape, val, dtype=torch.bool, device=ref.device)
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return full(name == "not_equal")
        if np.isinf(v):
            return getattr(torch, _COMPARE[name])(x.double(), float(v))
        q = Fraction(*v.as_integer_ratio())
    else:
        q = Fraction(int(v))
    if not x.is_floating_point():
        lo, hi = q.numerator // q.denominator, -(-q.numerator // q.denominator)     # floor, ceil
        if name in ("equal", "not_equal"):
            eq = full(False) if q.denominator != 1 or not _I64.min <= lo <= _I64.max else x.long() == lo
            return eq if name == "equal" else ~eq
        # x < v: x < ceil(v); x <= v: x <= floor(v); x > v: x > floor(v); x >= v: x >= ceil(v)
        k = hi if name in ("less", "greater_equal") else lo
        if k > _I64.max:
            return full(name in ("less", "less_equal"))
        if k < _I64.min:
            return full(name in ("greater", "greater_equal"))
        return getattr(torch, _COMPARE[name])(x.long(), k)
    try:
        d = float(q)
    except OverflowError:
        d = float("inf") if q > 0 else float("-inf")
    if np.isfinite(d) and Fraction(d) == q:
        return getattr(torch, _COMPARE[name])(x.double(), d)
    # v lies strictly between the float64 values below and above it
    if np.isinf(d):
        below, above = (np.finfo(np.float64).max, d) if d > 0 else (d, -np.finfo(np.float64).max)
    elif Fraction(d) < q:
        below, above = d, float(np.nextafter(d, np.inf))
    else:
        below, above = float(np.nextafter(d, -np.inf)), d
    if name in ("equal", "not_equal"):
        return full(name == "not_equal")
    return x.double() <= below if name in ("less", "less_equal") else x.double() >= above


def _is_number(a) -> bool:
    if isinstance(a, (bool, int, float, complex, _torch().Tensor)):
        return True
    return isinstance(a, (np.generic, np.ndarray)) and a.dtype.kind in "biufc"


def _non_number(name: str, call, args: tuple, kw: dict, ref):
    """np.<name> (or the operator call) with an operand that is not a number (None, a string): what
    numpy gives for arrays of the tensors' dtypes: its error, or for == and != against None or a
    string the same answer for every element; NotImplementedError otherwise."""
    torch = _torch()

    def one(a):
        return np.zeros(1, _np_dtype(a.dtype)) if isinstance(a, torch.Tensor) else a
    with np.errstate(all="ignore"):
        r = call(*map(one, args), **{k: one(v) for k, v in kw.items()})
    if name in ("equal", "not_equal") and all(a is None or isinstance(a, (str, bytes)) for a in args
                                                if not _is_number(a)):
        return torch.full(ref.shape, bool(np.asarray(r).ravel()[0]), dtype=torch.bool, device=ref.device)
    bad = next(a for a in args if not _is_number(a))
    raise NotImplementedError(f"np.{name}: a {type(bad).__name__} operand is not supported on torch")


def _np_call(name: str, args: tuple, kw: dict, op=None):
    """np.<name>(*args, **kw) where an argument may be a tensor (see _TorchNP). op: the Python
    operator the call stands for, when it does not act as numpy's function on a non-number."""
    torch = _torch()
    fn = getattr(np, name)
    args, kw = _unwrap(args), _unwrap(kw)
    vals = (*args, *kw.values())
    if any(isinstance(a, Logical) for a in vals) and _holds_tensor(vals):
        return _logical_call(name, args, kw)
    if not any(isinstance(a, torch.Tensor) for a in vals):
        if _holds_tensor(vals):
            raise NotImplementedError(f"np.{name}: a list, tuple, set or dict holding a track value is not "
                                      "supported on torch")
        return fn(*args, **kw)
    if any(isinstance(a, (list, tuple)) or (isinstance(a, np.ndarray) and a.ndim != 0) or _holds_tensor(a)
           for a in vals if not isinstance(a, torch.Tensor)):
        raise NotImplementedError(f"np.{name}: an array or list argument besides tensors is not supported on torch")
    bad = set(kw) - set(_TorchNP._KW.get(name, ()))
    if bad:
        raise NotImplementedError(f"np.{name}: argument {sorted(bad)[0]} is not supported on torch")
    # positional arguments past these are numpy's out (an array it writes into)
    nmax = fn.nin if isinstance(fn, np.ufunc) else _NP_POSITIONAL.get(name)
    if nmax is not None and len(args) > nmax:
        raise NotImplementedError(f"np.{name}: argument out is not supported on torch")
    if name == "nan_to_num":
        copy = kw.get("copy", args[1] if len(args) > 1 else True)
        if not isinstance(copy, torch.Tensor) and not copy:
            raise NotImplementedError("np.nan_to_num: copy=False is not supported on torch")
    ref = next(a for a in vals if isinstance(a, torch.Tensor))
    if name == "clip" and not isinstance(args[0], torch.Tensor):
        args = (np.asarray(args[0]), *args[1:])     # numpy's clip makes its first argument an array
    # the operands (clip's None bounds, the options of nan_to_num and round, where's condition and
    # the operands of the logical functions, which numpy takes by their truth value, are not)
    ops = args[:1] if name in ("nan_to_num", "round") else args[1:] if name == "where" else \
        () if name.startswith("logical_") else \
        [a for a in (*args, *kw.values()) if a is not None] if name == "clip" else args
    if not all(map(_is_number, ops)):
        return _non_number(name, op or fn, args, kw, ref)

    def probe(a):
        return np.empty(0, _np_dtype(a.dtype)) if isinstance(a, torch.Tensor) else a
    # numpy's result dtype (and its error for an input it refuses)
    want = np.dtype(fn(*map(probe, args), **{k: probe(v) for k, v in kw.items()}).dtype)
    tdt, out = _torch_dtype(want, name, vals)
    via = (torch.uint16, torch.uint32)
    if name == "clip":
        args, kw = _clip_bounds(args, kw, probe(args[0]).dtype), {}
    if name == "round" and isinstance(args[0], torch.Tensor) and args[0].dtype in via and \
            int(kw.get("decimals", args[1] if len(args) > 1 else 0)) < 0:
        raise NotImplementedError(f"np.round of a {_np_dtype(args[0].dtype)} value to negative decimals is not "
                                  "supported on torch")
    # tensors of unsigned dtypes past uint8 computed in int64 (torch has few kernels for them)
    args = tuple(a.long() if isinstance(a, torch.Tensor) and a.dtype in via else a for a in args)
    kw = {k: v.long() if isinstance(v, torch.Tensor) and v.dtype in via else v for k, v in kw.items()}
    r = _np_eval(name, args, kw, want, tdt, ref, probe)
    return r if out is None else r.to(out)


@functools.cache
def _power_half_is_sqrt() -> bool:
    """Whether np.power(x, 0.5) is np.sqrt(x) in the installed numpy (since 2.3)."""
    with np.errstate(all="ignore"):
        return bool(np.isnan(np.power(np.array([-np.inf]), 0.5))[0])


def _is_power_shortcut(dt, b) -> bool:
    """Whether numpy computes x ** b, x an array of float dtype dt and b a numpy number of 2, 0.5 or
    -1, as np.square, np.sqrt or np.reciprocal in dt (before numpy 2.3), and not as np.power(x, b)."""
    if not _is_number(b) or float(b) not in (0.5, 2, -1):
        return False
    with np.errstate(all="ignore"):
        r = np.array([-np.inf], dtype=dt) ** b
    return r.dtype == dt and (float(b) != 0.5 or bool(np.isnan(r)[0]))


# the positional arguments of the numpy functions of _TorchNP._NAMES that are not ufuncs, without out
_NP_POSITIONAL = {"where": 3, "clip": 3, "round": 2, "nan_to_num": 5}


def _clip_bounds(args: tuple, kw: dict, dt) -> tuple:
    """(a, min, max) of np.clip(*args, **kw) as numpy's _clip takes them for a of dtype dt: a
    Python int bound at or past the limit of an integer dt on its side is no bound."""
    pos = list(args[1:3]) + [None] * (3 - len(args[:3]))
    lo = kw.get("a_min", kw.get("min", pos[0]))
    hi = kw.get("a_max", kw.get("max", pos[1]))
    if dt.kind in "iu":
        info = np.iinfo(dt)
        lo = None if type(lo) is int and lo <= info.min else lo
        hi = None if type(hi) is int and hi >= info.max else hi
    return args[0], lo, hi


def _np_eval(name: str, args: tuple, kw: dict, want, tdt, ref, probe):
    """The tensor of np.<name>(*args, **kw) (see _np_call): numpy's values in torch dtype tdt (for
    numpy's result dtype want)."""
    torch = _torch()
    dev = ref.device

    def t(a, dt=tdt):
        if isinstance(a, torch.Tensor):
            return a.to(dt)
        # a number as numpy converts it (a float past the dtype's range is inf, an integer wraps
        # as in np.where; numpy refuses an integer out of range elsewhere, before this)
        with np.errstate(all="ignore"):
            return torch.as_tensor(np.asarray(a).astype(_np_dtype(dt)), device=dev)
    if name in ("isnan", "isfinite", "isinf"):
        x = t(args[0], ref.dtype)
        return getattr(torch, name)(x if x.is_floating_point() else x.double())
    if name in ("logical_and", "logical_or", "logical_not", "logical_xor"):
        return getattr(torch, name)(*(a if isinstance(a, torch.Tensor) else
                                      torch.as_tensor(bool(np.asarray(a)), device=dev) for a in args))
    if name == "where":
        if len(args) != 3:
            raise NotImplementedError("np.where takes a condition and two values on torch")
        c0 = args[0]
        cond = c0 if isinstance(c0, torch.Tensor) else torch.as_tensor(bool(np.asarray(c0)), device=dev)
        return torch.where(cond if cond.dtype == torch.bool else cond != 0, t(args[1]), t(args[2]))
    if name in _COMPARE:
        # the operands in the type numpy compares them in
        cdt = np.result_type(*map(probe, args))
        same = _out_of_range_compare(name, args, cdt)
        if same is not None:
            return torch.full(ref.shape, same, dtype=torch.bool, device=dev)
        if cdt not in _TORCH_DTYPES:
            if cdt.kind not in "biuf":
                _torch_dtype(cdt, name, args)       # raises
            return _compare_exact(name, args, ref)
        if any(isinstance(a, (np.generic, np.ndarray)) and a.dtype == np.uint64 for a in args) and \
                not ref.is_floating_point():
            # a signed integer against a uint64: numpy compares the values, not their float64
            return _compare_exact(name, args, ref)
        dt = _torch_dtype(cdt, name, args)[0]
        return getattr(torch, _COMPARE[name])(t(args[0], dt), t(args[1], dt))
    if name in _BINARY:
        a, b = (t(x) for x in args)
        if name in ("floor_divide", "mod", "remainder", "fmod"):
            # numpy computes float16 in float32
            return _divmod(name, a.float(), b.float()).to(tdt) if tdt == torch.float16 else _divmod(name, a, b)
        f = getattr(torch, _BINARY[name])
        # numpy computes float16 (from bool operands) in float32
        return f(a.float(), b.float()).to(tdt) if tdt == torch.float16 else f(a, b)
    if name in ("maximum", "minimum", "fmax", "fmin", "power"):
        a, b = (t(x) for x in args)
        if name == "power":
            if not a.is_floating_point() and bool((b < 0).any()):
                raise ValueError("Integers to negative integer powers are not allowed.")
            # numpy's power of float32 or float64 to a number exponent of 0.5, 2 or -1 is sqrt,
            # square or reciprocal (before numpy 2.3 the C library's pow, which gives inf for
            # -inf ** 0.5 and 0 for -0.0 ** 0.5, and can differ from the others in the last bit)
            if tdt in (torch.float32, torch.float64) and not isinstance(args[1], torch.Tensor):
                e = float(b)
                if e == 1:      # exact in numpy; torch.pow on cuda is not
                    return a.to(tdt).clone()
                if e == 0.5:
                    r = torch.sqrt(a)
                    if _power_half_is_sqrt():
                        return r
                    return torch.where(a == -math.inf, math.inf, r + 0.0)       # -0.0 + 0.0 is 0.0
                if e == 2:
                    return a * a
                if e == -1:
                    return 1 / a
            return torch.pow(a, b)
        if not a.is_floating_point():
            return getattr(torch, name)(a, b)
        # numpy: maximum and minimum propagate NaN, fmax and fmin take the number over NaN; all
        # four give b on a tie (-0 against 0; numpy's fmax and fmin give a in the few elements
        # of an array its vector loop leaves to the scalar one)
        if name == "maximum":
            return torch.where((a > b) | a.isnan(), a, b)
        if name == "minimum":
            return torch.where((a < b) | a.isnan(), a, b)
        if name == "fmax":
            return torch.where((a > b) | b.isnan(), a, b)
        return torch.where((a < b) | b.isnan(), a, b)
    if name == "clip":
        lo, hi = args[1:]       # as _clip_bounds gives them
        x = t(args[0])
        if lo is None and hi is None:
            return x.expand(ref.shape)
        if lo is None or hi is None:    # numpy's clip is then maximum or minimum
            return _np_eval("maximum" if hi is None else "minimum", (x, t(lo if hi is None else hi)), {},
                            want, tdt, ref, probe).expand(ref.shape)
        if not x.is_floating_point():
            return torch.minimum(torch.maximum(x, t(lo)), t(hi))
        # numpy's clip: NaN stays and a NaN bound gives NaN; on a tie (-0 against 0) the bound
        # wins when either bound is an array, x when both are numbers
        arr = isinstance(lo, torch.Tensor) or isinstance(hi, torch.Tensor)
        for bound, inside in ((lo, torch.gt), (hi, torch.lt)):
            bt = t(bound)
            keep = x.isnan() | inside(x, bt) if arr else ~(inside(bt, x) | bt.isnan())
            x = torch.where(keep, x, bt)
        return x
    x = t(args[0])
    if name == "nan_to_num":
        o = dict(zip(("copy", "nan", "posinf", "neginf"), args[1:], strict=False))
        o.update(kw)
        if not x.is_floating_point():
            return x
        return torch.nan_to_num(x, nan=float(o.get("nan", 0.0)), posinf=o.get("posinf"), neginf=o.get("neginf"))
    if name == "round":
        d = int(kw.get("decimals", args[1] if len(args) > 1 else 0))
        if not x.is_floating_point():
            return x if d >= 0 else torch.round(x.double(), decimals=d).to(tdt)
        if d == 0:
            return torch.round(x)
        # numpy: rint(x * 10**d) / 10**d (x / 10**-d, then times, for d < 0), each operation in
        # x's dtype; float16 operations computed in float32
        f = torch.as_tensor(_power_of_ten(abs(d)), dtype=x.dtype, device=dev)
        up, down = (torch.mul, torch.div) if d > 0 else (torch.div, torch.mul)
        if x.dtype == torch.float16:
            return down(torch.round(up(x.float(), f.float()).half()).float(), f.float()).half()
        return down(torch.round(up(x, f)), f)
    if name in ("abs", "absolute", "fabs"):
        return x if x.dtype == torch.bool else torch.abs(x)
    if name in ("floor", "ceil", "trunc") and not x.is_floating_point():
        return x
    if name in ("positive", "float32", "float64"):
        return x
    if name == "square":
        return x * x
    if name == "signbit":
        a0 = args[0]
        if a0.dtype == torch.bool:
            return torch.zeros_like(a0)
        return torch.signbit(a0) if a0.is_floating_point() else a0 < 0
    name = _UNARY.get(name, name)
    half = tdt == torch.float16 and name not in ("sqrt", "floor", "ceil", "trunc", "round", "negative")
    if half:
        x = x.float()       # numpy computes float16 in float32
    if name == "sign" and x.is_floating_point():
        r = torch.where(x.isnan(), x, torch.sign(x))
    else:
        r = getattr(torch, name)(x)
    return r.to(tdt) if half else r


# numpy names whose torch function has another name
_UNARY = {"rint": "round", "invert": "bitwise_not"}
_COMPARE = {"greater": "gt", "greater_equal": "ge", "less": "lt", "less_equal": "le", "equal": "eq",
            "not_equal": "ne"}
_BINARY = {"arctan2": "atan2", "hypot": "hypot", "logaddexp": "logaddexp",
           "copysign": "copysign", "float_power": "pow", "add": "add", "subtract": "sub", "multiply": "mul",
           "divide": "div", "true_divide": "div", "floor_divide": "", "mod": "", "remainder": "", "fmod": "",
           "bitwise_and": "bitwise_and", "bitwise_or": "bitwise_or", "bitwise_xor": "bitwise_xor"}


def _divmod(name: str, a, b):
    """np.floor_divide, np.mod (np.remainder) or np.fmod of two tensors of one dtype, as numpy
    computes them: an integer division by zero gives 0, and by -1 -a (wrapping: the smallest
    value stays) and a remainder of 0; the float ones follow numpy's npy_divmod (the sign of a
    zero result, a quotient rounded to the nearest integer)."""
    torch = _torch()
    if not a.is_floating_point():
        f = {"floor_divide": torch.floor_divide, "fmod": torch.fmod}.get(name, torch.remainder)

        def by_minus_one(x):
            return torch.neg(x) if name == "floor_divide" else torch.zeros_like(x)
        # torch raises on an integer division by zero, and its CPU kernels trap (SIGFPE) on the
        # smallest integer divided by -1: a number divisor is looked at here, a tensor one masked
        if b.dim() == 0:
            v = int(b)
            if v == 0:
                return torch.zeros_like(a)
            return by_minus_one(a) if v == -1 and a.dtype.is_signed else f(a, b)
        zero = b == 0
        b1 = torch.where(zero, torch.ones_like(b), b)
        if a.dtype.is_signed and bool((b == -1).any()):
            minus = b == -1
            r = torch.where(minus, by_minus_one(a), f(a, torch.where(minus, torch.ones_like(b), b1)))
        else:
            r = f(a, b1)
        return torch.where(zero, torch.zeros_like(r), r)
    mod = torch.fmod(a, b)
    if name == "fmod":
        return mod
    fix = (mod != 0) & ((b < 0) != (mod < 0))
    if name != "floor_divide":
        r = torch.where(fix, mod + b, torch.where(mod == 0, torch.copysign(torch.zeros_like(b), b), mod))
        return torch.where(b == 0, mod, r)
    div = (a - mod) / b - fix.to(a.dtype)
    fl = torch.floor(div)
    fl = torch.where(div - fl > 0.5, fl + 1, fl)
    q = a / b
    fl = torch.where(div != 0, fl, torch.copysign(torch.zeros_like(a), q))
    # a / b: by zero, and where the quotient overflows (numpy's floor of it is then +-inf)
    return torch.where((b == 0) | (q.isinf() & a.isfinite()), q, fl)


_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*")


def _expr_names(expr: str) -> tuple[set[str], set[str]]:
    """Tracks and vtracks named in an expression (longest known dotted prefix, as expr.py)."""
    from . import _shared

    _shared._checkroot()
    names = _shared._track_names_set()
    tracks, vtracks = set(), set()
    for tok in set(_IDENT.findall(expr)):
        parts = tok.split(".")
        for i in range(len(parts), 0, -1):
            cand = ".".join(parts[:i])
            if cand in _shared._VTRACKS:
                vtracks.add(cand)
                break
            if cand not in ("np", "numpy") and cand in names:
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
        if dtype not in ("float16", "bfloat16", "float32", "float64"):
            raise ValueError(f"dtype must be float16, bfloat16, float32 or float64, not {dtype!r}")
        self.dtype = getattr(torch, dtype)
        self.threads, self.cache_dir, self.chunk = threads, cache_dir, chunk
        from . import _shared

        self.layout = _db_layout()
        self._db_shown = _shared._FASTA or str(_shared._GROOT)    # the user's FASTA, for messages
        self.names = list(self.layout[1])
        sizes = np.array(self.layout[2], dtype=np.int64)
        self.np_sizes = sizes
        from .windows import _chrom_index
        self.cid = _chrom_index(list(self.names))   # names and aliases, as the database resolves them
        self.sizes = torch.as_tensor(sizes.copy(), device=self.device)
        self.base = torch.as_tensor(np.concatenate([[0], np.cumsum(sizes)[:-1]]), device=self.device)
        self.tracks: dict[str, dict] = {}   # by track directory
        self._call = 0                      # counts the calls (new_call)
        self._checked: set[str] = set()     # _SEQ_CHECK once the current call stat'ed the genome's files
        self._chroms_of: tuple[Any, set[int] | None] = (None, None)   # the last chroms of _chrom_set, its set
        self._seq: _SeqArrays | None = None
        self._seq_state: _SeqState | None = None   # the genome's files when _seq was read
        self._seq_seen: set[int] | None = None     # chromosomes whose file this call stat'ed (None: all)
        self._masks: dict = {}
        self._potts_runs: dict = {}
        self._model_runs: dict = {}     # model runs of the current query (_gpu_vt._model_run)
        self._model_grid: bool | None = None    # whether its iterator is a bin size
        self.gen = torch.Generator(device=self.device).manual_seed(seed)

    # ---------------------------------------------------------------- loading
    def new_call(self) -> None:
        """Start a call: the files of a loaded track are stat'ed again, those of a chromosome
        when the call first reads the chromosome (_TrackFiles.unchanged)."""
        self.check_db()
        self._call += 1
        self._checked.clear()
        self._chroms_of = (None, None)
        self._potts_runs.clear()
        self._model_runs.clear()
        self._model_grid = None

    def check_db(self) -> None:
        """Raise if the current database is not the one this object was made on (another root,
        or chromosomes of other names or sizes): its offsets would read the other database's
        files at the wrong places."""
        cur = _db_layout()
        if cur is self.layout:
            return
        if cur == self.layout:
            self.layout = cur       # the database opened again: compared by identity from now on
            return
        from . import _shared

        raise RuntimeError(f"this torch data was made on the database {self._db_shown}; the current "
                           f"database ({_shared._FASTA or _shared._GROOT}) is another one or its genome changed. "
                           "Make a new GpuWindows (or Resident) after gdb_init or gsetroot")

    def _chrom_set(self, chroms: Any) -> set[int] | None:
        """The chromosome indices of ``chroms`` (a tensor, an array or an iterable; None: all) as
        a set. The set of the last tensor or array given is kept for the call: the expressions
        of a call read their tracks over the same intervals."""
        if chroms is None:
            return None
        if chroms is self._chroms_of[0]:
            return self._chroms_of[1]
        if hasattr(chroms, "tolist"):
            out = set((chroms.unique() if hasattr(chroms, "unique") else np.unique(chroms)).tolist())
            self._chroms_of = (chroms, out)
            return out
        return {int(i) for i in chroms}

    def track(self, name: str, chroms: Any = None) -> dict:
        """The arrays of track ``name`` on the device. ``chroms``: the chromosome indices the
        caller reads (None: all); a track held from an earlier call whose files of these
        chromosomes changed since it was read is read again, whole (_TrackFiles)."""
        dpath = _track_dir(name)
        d = str(dpath)
        old = self.tracks.get(d)
        if old is not None:
            if old["files"].unchanged(self._call, self._chrom_set(chroms)):
                return old
            del self.tracks[d]          # the track was rewritten: read it again
        self.check_db()
        from .tracks import _track_core_info

        if int(_track_core_info(name, brief=True).get("dimensions", 1) or 1) != 1:
            raise NotImplementedError(f"2D track {name} is not supported on torch")
        torch, dev = self.torch, self.device
        files = _TrackFiles(dpath, self.names)     # before the read: a write during it is a change
        a = _load_track_arrays(name, self.names, self.threads, self.cache_dir)
        if self.dtype == torch.float16:
            v = np.asarray(a["v"])
            top = float(np.nanmax(np.abs(v))) if v.size and not np.isnan(v).all() else 0.0
            if top > float(torch.finfo(torch.float16).max):
                raise ValueError(f"track {name} holds values up to {top:g}, past float16's 65504; "
                                 'use dtype="float32" or "bfloat16"')
        try:
            t = self._to_device(a)
        except torch.OutOfMemoryError:
            # make room: drop the tracks kept from earlier calls on this device (every dtype)
            for r in _DEFAULT.values():
                if r.device == dev:
                    r.tracks.clear()
            self.tracks.clear()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            try:
                t = self._to_device(a)
            except torch.OutOfMemoryError as ex:
                raise torch.OutOfMemoryError(f"track {name} does not fit in the memory of {dev} next to what "
                                             f"this call holds: {ex}") from None
        files.checked(self._call)
        t["files"] = files
        self.tracks[d] = t
        return t

    def _to_device(self, a) -> dict:
        """The arrays of a track (_load_track_arrays) as tensors on the device."""
        torch, dev = self.torch, self.device
        n = torch.as_tensor(np.asarray(a["n"]), device=dev)
        off = torch.cat([torch.zeros(1, dtype=torch.int64, device=dev), n.cumsum(0)])
        t: dict[str, Any] = {"off": off, "n": n}
        if int(a["kind"][0]) == 0:
            t["kind"], t["binsize"] = "dense", int(a["binsize"][0])
            t["v"] = torch.from_numpy(np.ascontiguousarray(a["v"])).to(dev, self.dtype)
        elif int(a["kind"][0]) == 2:
            from ._gpu_vt import array_tensors

            t.update(array_tensors(self, a))
        else:
            t["kind"] = "sparse"
            cidx = torch.repeat_interleave(torch.arange(len(n), device=dev), n)
            t["gs"] = torch.from_numpy(np.ascontiguousarray(a["s"])).to(dev) + self.base[cidx]
            t["ge"] = torch.from_numpy(np.ascontiguousarray(a["e"])).to(dev) + self.base[cidx]
            t["v"] = torch.from_numpy(np.ascontiguousarray(a["v"])).to(dev, self.dtype)
        return t

    def seq(self, chroms: Any = None):
        """The genome as uint8 codes on the device: one copy per device, shared with the other
        Residents and GpuWindows that hold it. A genome rewritten since it was read is read
        again: once a call, the whole-genome files (FASTA and its index, genome.idx and
        genome.seq) or the per-chromosome directory are stat'ed, and the per-chromosome file of
        each chromosome in ``chroms`` (indices; None: all) the first time the call names it.
        Raises the CPU reader's error when the file of one of ``chroms`` is missing."""
        chroms = self._chrom_set(chroms)
        if self._seq is not None and self._seq_changed(chroms):
            self._seq = None
            self.__dict__.pop("_gpu_seq_lower", None)
        if self._seq is None:
            self.check_db()
            self._seq_state = _SeqState(self.names, self.np_sizes)
            self._seq = _device_seq(self.device, self.names, self.threads, self.cache_dir, "uint8",
                                    self._seq_state)
            self._checked.add(_SEQ_CHECK)
            self._seq_seen = None
        assert self._seq_state is not None
        self._seq_state.check_missing(chroms)
        self._seq.check(chroms)
        return self._seq

    def _seq_changed(self, chroms: set[int] | None) -> bool:
        st = self._seq_state
        assert st is not None
        if _SEQ_CHECK not in self._checked:
            self._checked.add(_SEQ_CHECK)
            self._seq_seen = set()
            if st.changed(self.names):
                return True
        if self._seq_seen is None or not st.per_chrom:
            return False
        if chroms is None:
            todo = [i for i in range(len(self.names)) if i not in self._seq_seen]
        else:
            todo = [i for i in chroms if i not in self._seq_seen]
        if st.changed_chroms(todo):
            return True
        self._seq_seen.update(todo)
        return False

    # ---------------------------------------------------------------- queries
    def chrom_ids(self, chroms) -> np.ndarray:
        """The chromosome index of each name (or alias) in ``chroms``, -1 for a name the database
        does not have. Each distinct name is looked up once, so the cost follows the rows, not
        the number of chromosomes."""
        codes, uniq = pd.factorize(pd.Series(chroms).astype(str))
        ids = np.array([self.cid.get(x, -1) for x in uniq], dtype=np.int64)
        unknown = np.flatnonzero(ids < 0)
        if len(unknown):
            # a name of the database's chrom_aliases.tsv, which the database resolves
            from ._shared import _pymisha
            names = [str(uniq[i]) for i in unknown]
            found = [k for k, i in enumerate(_pymisha.pm_chrom_ids(names)) if i >= 0]
            if found:
                canonical = _pymisha.pm_normalize_chroms([names[k] for k in found])
                ids[unknown[found]] = [self.cid.get(str(c), -1) for c in canonical]
        return ids[codes] if len(codes) else np.empty(0, np.int64)

    def intervals(self, df: pd.DataFrame):
        """(chrom index, start, end) tensors of an intervals DataFrame."""
        c = self.chrom_ids(df["chrom"])
        if (c < 0).any():
            raise ValueError(f"unknown chromosome {df['chrom'].iloc[int(np.flatnonzero(c < 0)[0])]}")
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

    def reduce(self, track: str, c, s, e, func: str = "avg", param: Any = None, mask=None):
        """The value of func over each interval [s, e) of chromosome c (no shifts: the caller
        applies and clips them). Intervals with s >= e are NaN. mask: merged filter intervals as
        (global start, global end) tensors; items wholly inside them are left out, and an
        interval wholly inside them is NaN."""
        from . import _gpu_vt

        torch = self.torch
        t = self.track(track, c) if isinstance(track, str) else track
        if t["kind"] == "array":
            t = _gpu_vt.array_view(self, t, None)
        func = {"mean": "avg", "std": "stddev"}.get(func, func)
        if func not in _ITEM_FUNCS and func not in _gpu_vt.BLOCK_FUNCS:
            raise NotImplementedError(f"vtrack function {func} is not supported on torch")
        s, e = self._clip(c, s, e)
        empty = s >= e
        items = self._dense_items if t["kind"] == "dense" else self._sparse_items
        first, cnt = items(t, c, s, e)
        cnt = torch.where(empty, 0, cnt)
        out = torch.full((len(s),), float("nan"), dtype=torch.float64, device=self.device)
        # a row with more items than chunk is reduced in pieces where the pieces combine exactly
        wide = None
        if func in _WIDE_FUNCS and not (mask is not None and func in ("avg", "sum", "nearest")):
            wide = cnt > self.chunk
            if bool(wide.any()):
                cnt_rows = torch.where(wide, 0, cnt)
            else:
                wide, cnt_rows = None, cnt
        else:
            cnt_rows = cnt
        for sl, Kc in self._count_chunks(cnt_rows):
            k = torch.arange(Kc, device=self.device)
            csl, ssl, esl = c[sl], s[sl], e[sl]
            v, ok, inb, a, b = self._gather(t, csl, ssl, esl, first[sl], cnt[sl], k, mask)
            if mask is not None and func in ("avg", "sum"):
                out[sl] = self._finish_parts(func, v, ok, self._part(csl, a, mask))
                continue
            if func in _gpu_vt.BLOCK_FUNCS or (mask is not None and func in ("lse", "nearest")):
                out[sl] = _gpu_vt.block(self, func, t, v, ok, inb, a, b, csl, ssl, esl, mask)
                continue
            out[sl] = self._finish(func, param, v, ok)
        if wide is not None:
            q = wide.nonzero()[:, 0]
            out[q] = self._finish_wide(func, t, c[q], s[q], e[q], first[q], cnt[q], mask)
        if func == "nearest" and t["kind"] == "sparse" and mask is None:
            out = self._sparse_nearest(t, c, s, e, cnt, first, out)
        elif func in ("exists", "size"):
            out = torch.where(empty, float("nan"), torch.nan_to_num(out, nan=0.0))
        if mask is not None:
            out = torch.where(self._masked(c, s[:, None], e[:, None], mask)[:, 0], float("nan"), out)
        return out

    def _gather(self, t, c, s, e, first, cnt, k, mask):
        """Items first + k of each row (chrom c, interval [s, e)): values v (float32), ok (an item
        of the row with a value, not masked), inb (an item of the row), and the item bounds a, b
        (cut to the interval under a mask)."""
        torch = self.torch
        if t["kind"] == "dense":
            tb = t["binsize"]
            flat = t["off"][c][:, None] + first[:, None] + k
            a = (first[:, None] + k) * tb
            b = a + tb
        else:
            flat = (first[:, None] + k).clamp(max=len(t["v"]) - 1)
            a = t["gs"][flat] - self.base[c][:, None]
            b = t["ge"][flat] - self.base[c][:, None]
        inb = k < cnt[:, None]
        v = t["v"][flat.clamp(max=len(t["v"]) - 1)].float()
        ok = inb & ~torch.isnan(v)
        if mask is not None:
            a, b = torch.maximum(a, s[:, None]), torch.minimum(b, e[:, None])
            ok &= ~self._masked(c, a, b, mask)
        return v, ok, inb, a, b

    def _finish_wide(self, func, t, c, s, e, first, cnt, mask):
        """_finish of rows with more items than chunk, one row at a time in pieces of at most
        chunk items: counts, sums (in double), min, max, first and last combine across pieces,
        and stddev takes a second pass with the mean of the first."""
        torch = self.torch
        nan = float("nan")
        out = []
        for i in range(len(c)):
            ci, si, ei, fi, ni = c[i:i + 1], s[i:i + 1], e[i:i + 1], first[i:i + 1], int(cnt[i])
            pieces = [torch.arange(p, min(ni, p + self.chunk), device=self.device)
                      for p in range(0, ni, self.chunk)]

            def blocks(pieces=pieces, ci=ci, si=si, ei=ei, fi=fi, ni=ni):
                for k in pieces:
                    v, ok, _, _, _ = self._gather(t, ci, si, ei, fi, cnt.new_full((1,), ni), k, mask)
                    yield k, v[0], ok[0]
            n = 0
            sm = torch.zeros((), dtype=torch.float64, device=self.device)
            lo = torch.full((), float("inf"), device=self.device)
            hi = torch.full((), -float("inf"), device=self.device)
            fv = lv = None
            for _, v, ok in blocks():
                n += int(ok.sum())
                sm = sm + torch.where(ok, v.double(), 0.0).sum()
                lo = torch.minimum(lo, torch.where(ok, v, float("inf")).amin())
                hi = torch.maximum(hi, torch.where(ok, v, -float("inf")).amax())
                if bool(ok.any()):
                    j = ok.nonzero()[:, 0]
                    fv = v[j[0]] if fv is None else fv
                    lv = v[j[-1]]
            if func in ("avg", "sum", "nearest"):
                r = sm if func == "sum" else sm / n if n else sm
                r = r.float().double()
            elif func in ("min", "max"):
                r = (lo if func == "min" else hi).double()
            elif func == "stddev":
                mean = sm / max(n, 1)
                m2 = torch.zeros((), dtype=torch.float64, device=self.device)
                for _, v, ok in blocks():
                    m2 = m2 + torch.where(ok, (v.double() - mean) ** 2, 0.0).sum()
                r = torch.sqrt(m2 / max(n - 1, 1)).float().double()
            elif func in ("exists", "size"):
                r = torch.tensor(float(n > 0) if func == "exists" else float(n), dtype=torch.float64,
                                 device=self.device)
            else:   # first, last
                r = (fv if func == "first" else lv) if n else lo
                r = r.double()
            ok_n = n > 1 if func == "stddev" else n > 0 or func in ("exists", "size")
            out.append(r if ok_n else torch.tensor(nan, dtype=torch.float64, device=self.device))
        return torch.stack(out) if out else torch.empty(0, dtype=torch.float64, device=self.device)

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

    def _finish(self, func, param, v, ok):
        torch = self.torch
        n = ok.sum(1)
        vd = torch.where(ok, v.double(), 0.0)
        nan = float("nan")
        if func in ("avg", "sum", "nearest"):
            sm = vd.sum(1)
            r = sm if func == "sum" else sm / n
            return torch.where(n > 0, r.float().double(), nan)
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
            r = _quantile_interpolate(srt.gather(1, i1[:, None])[:, 0].double(),
                                      srt.gather(1, i2[:, None])[:, 0].double(), w)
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

    # ---------------------------------------------------------------- vtracks and expressions
    def vtrack(self, name: str, c, s, e, sub=None, run=None):
        from . import _gpu_seq, _gpu_vt, _shared

        cfg = _shared._VTRACKS[name]
        if cfg.get("dim"):
            from .extract import _dim_vtrack_1d_message

            raise ValueError(_dim_vtrack_1d_message(name))
        func = str(cfg.get("func") or "avg").lower()
        src = cfg.get("src")
        seqf = func in _gpu_seq.FUNCS   # sequence vtracks: _gpu_seq
        if (not seqf and {"mean": "avg", "std": "stddev"}.get(func, func) not in _ITEM_FUNCS
                and func not in _gpu_vt.FUNCS):
            raise NotImplementedError(f"vtrack {name}: function {func} is not supported on torch")
        if seqf and cfg.get("edits") is not None:
            raise NotImplementedError(f"vtrack {name}: edits of a sequence virtual track are not supported on torch")
        computed = cfg.get("kind") in ("model", "function")
        known = _VT_KEYS | (_gpu_seq.KEYS[_gpu_seq.family(func)] if seqf else _gpu_vt.ARRAY_KEYS)
        if computed:
            known = known | _gpu_vt.MODEL_KEYS
        for k, v in cfg.items():
            if k not in known and v is not None and not k.startswith("_gpu"):
                raise NotImplementedError(f"vtrack {name}: {k} is not supported on torch")
        ss, es = int(cfg.get("sshift") or 0), int(cfg.get("eshift") or 0)
        if (run is not None and func == "potts.max" and ss == es and cfg.get("filter") is None
                and (cfg.get("extend") is None or cfg.get("extend"))):
            return _gpu_seq.potts_run(self, cfg, run, ss, len(c))
        s2 = (s + ss).clamp(min=0)
        e2 = self.torch.minimum(e + es, self.sizes[c])
        flt = cfg.get("filter")
        mask = None
        if flt is not None and len(flt):
            if func not in _FILTER_FUNCS and func not in _gpu_vt.FILTER_FUNCS:
                raise NotImplementedError(f"vtrack {name}: a filter with {func} is not supported on torch")
            key = cfg.get("filter_key") or id(flt)
            if key not in self._masks:
                self._masks[key] = self._mask(flt)
            mask = self._masks[key]
        if computed:
            if sub is not None:
                raise NotImplementedError(
                    f"vtrack {name}: substitutions in a model or function source are not supported on torch")
            return _gpu_vt.model_vtrack(self, name, cfg, func, c, s, e, s2, e2, mask)
        if seqf:
            if mask is not None:
                raise NotImplementedError(f"vtrack {name}: a filter with {func} is not supported on torch")
            # a window shifted off the chromosome is scored as an empty one at its end
            return self.torch.where(s2 < e2, _gpu_seq.vtrack(self, cfg, func, c, self.torch.minimum(s2, e2), e2, sub),
                                    float("nan"))
        if _gpu_vt.is_intervals_source(src):
            return _gpu_vt.interval_vtrack(self, name, cfg, func, c, s, e, s2, e2, mask)
        if not isinstance(src, str):
            raise NotImplementedError(f"vtrack {name}: a source that is not a track is not supported on torch")
        return _gpu_vt.track_vtrack(self, name, cfg, func, src, c, s, e, s2, e2, mask)

    def _mask(self, flt: pd.DataFrame):
        df = flt.sort_values(["chrom", "start"])
        c = self.chrom_ids(df["chrom"])
        if (c < 0).any():
            raise ValueError(f"unknown chromosome {df['chrom'].iloc[int(np.flatnonzero(c < 0)[0])]}")
        base = self.base.cpu().numpy()
        gs = df["start"].to_numpy(np.int64) + base[c]
        ge = df["end"].to_numpy(np.int64) + base[c]
        o = np.argsort(gs, kind="stable")
        gs, ge = gs[o], ge[o]
        # gvtrack_filter stores the filter canonical: sorted, merged, touching ones joined
        t = self.torch
        return t.as_tensor(gs, device=self.device), t.as_tensor(ge, device=self.device)

    def eval(self, expr: str, c, s, e, float64: bool = True, raw: bool = False,
             user_vars: dict | None = None, sub=None, logical: bool = False):
        """The value of a track expression over each interval (c, s, e): float64 tensor (Q,).
        raw: the tensor in the dtype the expression gives. logical: booleans for a logical
        expression, False where it is missing, and raw for another (gscreen). user_vars: numbers
        the expression may name, as gextract's vars. sub: (global position, base code) per row, a
        substitution the row's sequence virtual tracks read (see _gpu_seq.vtrack)."""
        from . import _shared
        from ._safe_eval import UnsafeExpressionError, compile_safe_expression
        from .expr import _parse_expr_vars

        tracks, vtracks = _expr_names(expr)
        new, _, _, var_map = _parse_expr_vars(expr, tracks, vtracks)
        vals = {}
        run = None
        if sub is None and len(c) >= 4096 and vtracks:
            from . import _gpu_seq, _shared

            if any(_shared._VTRACKS.get(nm, {}).get("func") == "potts.max" for nm in var_map.values()):
                run = _gpu_seq.unit_run(self, c, s, e)
        for safe, nm in var_map.items():
            v = self.vtrack(nm, c, s, e, sub, run) if nm in vtracks else self.reduce(nm, c, s, e, "avg")
            vals[safe] = v if float64 else v.float()
        if len(var_map) == 1 and new.strip() == next(iter(var_map)):
            return next(iter(vals.values())).double()
        try:
            # always: torch evaluates only what the validation allows
            compile_safe_expression(new, set(var_map) | set(user_vars or ()), always=True)
        except UnsafeExpressionError as ex:
            raise _shared._unsafe_expression_error(expr, ex) from ex
        code = _binop_calls(new, logical)
        if "CHROM" in code.co_names:
            raise NotImplementedError("CHROM is not supported on torch")
        ns = dict(user_vars or {})
        ns.update(vals)
        ns["START"], ns["END"] = s.long(), e.long()
        ns["np"] = ns["numpy"] = _TorchNP()
        ns.update(_BUILTINS)
        ns.update(_CHECKED)
        try:
            r = eval(code, {"__builtins__": {}}, ns)  # noqa: S307 - validated by compile_safe_expression
        except (NotImplementedError, MemoryError, self.torch.OutOfMemoryError):
            raise
        except (RuntimeError, TypeError, ValueError, AttributeError, OverflowError, ZeroDivisionError, IndexError,
                KeyError) as ex:
            from . import error

            raise error(f"Error while evaluating expression '{expr}': {ex}") from ex
        if not isinstance(r, self.torch.Tensor):
            r = self.torch.from_numpy(np.full(len(s), _result_number(expr, r))).to(self.device)
        return r if raw or logical else r.double()


def _quantile_interpolate(v1, v2, weight):
    """_shared._quantile_interpolate of tensors."""
    torch = _torch()
    q = torch.where(v2.isinf(), v2, v1 * (1 - weight) + v2 * weight)
    return torch.where((v1 == v2) | (weight <= 0) | v1.isinf(), v1, q)


def _is_tensor_logical(x) -> bool:
    """Whether x is a Logical (_logic) of tensors. One of a user variable (x > 3) is numpy's."""
    return isinstance(x, Logical) and isinstance(x.true, _torch().Tensor)


def _value(x):
    """x with a Logical, also in a list or a tuple, as numbers: 1, 0 and NaN (_logic.value)."""
    if _is_tensor_logical(x):
        v = x.true.double()
        return v if x.na is None else v.masked_fill(x.na, float("nan"))
    if type(x) in (list, tuple):
        return type(x)(map(_value, x))
    return _logic.value(x)


def _true(x):
    """x with a Logical as booleans, False where it is missing (_logic.true)."""
    return x.true if _is_tensor_logical(x) else _logic.true(x)


def _missing(x):
    """Where x, a side of a comparison, is NaN: a tensor of a floating dtype, or a number; None: nowhere."""
    if isinstance(x, _torch().Tensor):
        return x.isnan() if x.is_floating_point() else None
    return True if isinstance(x, (float, np.floating)) and x != x else None


def _compare(op: str, a, b):
    """_logic.compare of tensors."""
    a, b = _value(_unwrap(a)), _value(_unwrap(b))
    if not (_holds_tensor(a) or _holds_tensor(b)):
        return _logic.compare(op, a, b)
    r = _binop(op, a, b)    # refuses a list or another container of tensors
    x, y = _missing(a), _missing(b)
    na = x if y is None else y if x is None else x | y
    if na is True:      # a number
        na = _torch().ones_like(r)
    return Logical(r if na is None or op != "NotEq" else r & ~na, na)


def _power(a, b):
    """_logic.power of tensors."""
    T = _torch().Tensor
    a, b = _value(_unwrap(a)), _value(_unwrap(b))
    if not (isinstance(a, T) or isinstance(b, T)):
        return _logic.power(a, b)
    a, b = (x.double() if isinstance(x, T) and not x.is_floating_point() else
            float(x) if isinstance(x, (bool, int, np.integer, np.bool_)) else x for x in (a, b))
    r = _binop("Pow", a, b)
    torch = _torch()
    x, y = (v if isinstance(v, T) else torch.as_tensor(v, dtype=r.dtype, device=r.device) for v in (a, b))
    return torch.where((x < 0) & (torch.isinf(y) | (torch.isinf(x) & (y != torch.floor(y)))), torch.nan, r)


def _tensor_logical(x, name: str = "") -> Any:
    """An operand of a logical operator as a Logical (_logic._as_logical)."""
    if _is_tensor_logical(x):
        return x
    if not isinstance(x, _torch().Tensor):
        v = _logic._as_logical(x, name)
        n = object.__new__(Logical)     # of Python's bools: a tensor takes no numpy operand
        n.true, n.na = bool(v.true), None if v.na is None else bool(v.na)
        return n
    if x.dtype == _torch().bool:
        return Logical(x)
    if not x.is_floating_point():
        return Logical(x != 0)
    if name.startswith("logical_"):
        return Logical((x != 0) & ~x.isnan(), x.isnan())
    raise TypeError("&, | and ~ take logical values (comparisons), not numbers: compare the number, as (x != 0)")


def _logical_call(name: str, args: tuple, kw: dict):
    """np.<name>(*args, **kw) with a Logical of tensors among args, as Logical gives it on numpy
    arrays (_logic.Logical.__array_ufunc__ and __array_function__)."""
    if not kw and name in _logic._LOGICAL_UFUNCS:
        return _logic._LOGICAL_UFUNCS[name](*(_tensor_logical(x, name) for x in args))

    def logical(v):
        return isinstance(v, _torch().Tensor) and v.dtype == _torch().bool or _logic._is_logical(v)
    if name == "multiply" and not kw and all(map(logical, args)):
        return _logic.product(*map(_tensor_logical, args))
    if name == "where" and len(args) == 3 and not kw:
        cond, x, y = _true(args[0]), args[1], args[2]
        if logical(x) and logical(y):
            x, y = _tensor_logical(x), _tensor_logical(y)
            return Logical(_np_call("where", (cond, x.true, y.true), {}),
                           _logic._na_where(lambda *a: _np_call("where", a, {}), cond, x, y))
        return _np_call("where", (cond, _value(x), _value(y)), {})
    return _np_call(name, tuple(map(_value, args)), {k: _value(v) for k, v in kw.items()})


def _binop(op: str, a, b):
    """An arithmetic, bitwise or comparison operator (an ast name: Add, Lt, In, Is): numpy's function
    (its result type and values) when an operand is a tensor; NotImplementedError for a list,
    tuple, set or dict holding one."""
    T = _torch().Tensor
    if _is_tensor_logical(a) or _is_tensor_logical(b):
        if op in ("BitAnd", "BitOr", "Mult"):
            return _logical_call(_BINOP_NP[op], (_unwrap(a), _unwrap(b)), {})
        a, b = _value(a), _value(b)
    elif isinstance(a, T) or isinstance(b, T):
        if op in ("BitAnd", "BitOr", "Mult") and (isinstance(a, Logical) or isinstance(b, Logical)):
            return _logical_call(_BINOP_NP[op], (a, b), {})
        a, b = _value(a), _value(b)
    if op in ("In", "NotIn"):
        return _contains(a, b) == (op == "In")
    if op in ("Is", "IsNot"):
        a, b = (x._v if isinstance(x, _NumpyName) else x for x in (a, b))
        return (a is b) == (op == "Is")
    if isinstance(a, T):
        if op == "Pow" and type(b) in (int, float):
            # ndarray ** number: numpy's shortcuts, x ** 2 is np.square for every dtype (int8 for
            # bool), x ** 0.5 np.sqrt and x ** -1 np.reciprocal for a float x
            if type(b) is int and b == 2:
                return _np_call("square", (a,), {})
            if a.is_floating_point() and b in (0.5, -1) and type(b) is (float if b == 0.5 else int):
                return _np_call("sqrt", (a,), {}) if b == 0.5 else _np_call("divide", (1, a), {})
        elif op == "Pow" and not isinstance(b, T) and a.is_floating_point() and \
                _is_power_shortcut(_np_dtype(a.dtype), _unwrap(b)):
            e = float(_unwrap(b))
            return _np_call("square" if e == 2 else "sqrt", (a,), {}) if e > 0 else _np_call("divide", (1, a), {})
        return _np_call(_BINOP_NP[op], (a, b), {}, _BINOPS[op])
    if isinstance(b, T):
        return _np_call(_BINOP_NP[op], (a, b), {}, _BINOPS[op])
    if _holds_tensor(a) or _holds_tensor(b):
        raise NotImplementedError(f"operator {op} on a list, tuple, set or dict holding a track value is not "
                                  "supported on torch")
    return _BINOPS[op](_unwrap(a), _unwrap(b))


def _unop(op: str, a):
    """A unary operator (but not): numpy's function when the operand is a tensor."""
    if _is_tensor_logical(a):
        if op == "Invert":
            return _logic.not_(a)
        a = _value(a)
    if isinstance(a, _torch().Tensor):
        return _np_call(_UNOP_NP[op], (a,), {})
    if _holds_tensor(a):
        raise NotImplementedError(f"operator {op} on a list, tuple, set or dict holding a track value is not "
                                  "supported on torch")
    return _UNOPS[op](_unwrap(a))


def _result_number(expr: str, r) -> np.ndarray:
    """The value of an expression that gives no tensor, as the CPU takes it: a 0-d array of
    numpy's dtype (float64 for long double and for a Python int numpy holds in no integer dtype).
    A value the CPU refuses raises its error; a number that is not real NotImplementedError."""
    from . import error

    if isinstance(r, (np.ndarray, np.generic)):
        a = np.asarray(r)
        if a.ndim != 0:
            raise NotImplementedError(f"expression '{expr}' gives an array without tracks; not supported on torch")
    elif isinstance(r, (bool, int, float)):
        try:
            a = np.asarray(r)
            if a.dtype.kind == "O":
                a = np.asarray(float(r))
        except OverflowError:
            a = np.asarray(None)
    else:
        a = np.asarray(None)
    if a.dtype.kind in "iu":
        return a.astype(a.dtype.str)    # numpy's own dtype of that size (2**63 is a ulonglong, which torch refuses)
    if a.dtype.kind in "bf":
        return a if a.dtype in _TORCH_DTYPES else a.astype(np.float64)
    if a.dtype.kind in "cm" and not isinstance(r, complex):
        raise NotImplementedError(f"expression '{expr}' gives a {a.dtype} value, which is not supported on torch")
    raise error(f"Evaluation of expression '{expr}' does not produce a numpy array")


class _BinopCalls(ast.NodeTransformer):
    """An expression with each construct that can meet a tensor as a call of a checked function
    (_CHECKED): operators and comparisons (``a < b < c`` as ``a < b and b < c``, b evaluated
    once) _binop and _unop, the truth value in if, and, or and not _truth, subscripts
    _getitem, attributes _attr, set elements and dict keys _hashable. Calls are of the builtins
    of _BUILTINS and of numpy names (_TorchNP), which check their arguments; names, constants,
    lists and tuples cannot act on a tensor. compile_safe_expression allows no other construct."""

    def __init__(self):
        self.n = 0

    def _call(self, fn: str, *args) -> ast.Call:
        return ast.Call(ast.Name(fn, ast.Load()), list(args), [])

    def _temp(self) -> tuple[ast.Name, ast.Name]:
        name = f"__t{self.n}"
        self.n += 1
        return ast.Name(name, ast.Store()), ast.Name(name, ast.Load())

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        op = type(node.op).__name__
        return ast.copy_location(self._call("__binop", ast.Constant(op), node.left, node.right), node)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.Not):
            return ast.copy_location(self._call("__not", node.operand), node)
        op = type(node.op).__name__
        return ast.copy_location(self._call("__unop", ast.Constant(op), node.operand), node)

    def _bool(self, op: ast.boolop, values: list[ast.expr]) -> ast.expr:
        """``a and b`` as ``b if __truth(t := a) else t``, ``a or b`` as ``t if __truth(t := a) else b``."""
        if len(values) == 1:
            return values[0]
        store, load = self._temp()
        rest = self._bool(op, values[1:])
        test = self._call("__truth", ast.NamedExpr(store, values[0]))
        return ast.IfExp(test, rest, load) if isinstance(op, ast.And) else ast.IfExp(test, load, rest)

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        self.generic_visit(node)
        return ast.copy_location(self._bool(node.op, node.values), node)

    def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
        self.generic_visit(node)
        node.test = self._call("__truth", node.test)
        return node

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        ops = [type(o).__name__ for o in node.ops]
        calls: list[ast.expr] = []
        left = node.left
        for i, (op, right) in enumerate(zip(ops, node.comparators, strict=True)):
            nxt = right
            if i < len(ops) - 1:
                store, nxt = self._temp()
                right = ast.NamedExpr(store, right)
            calls.append(self._call("__binop", ast.Constant(op), left, right))
            left = nxt
        return ast.copy_location(self._bool(ast.And(), calls), node)

    def _index(self, node: ast.expr) -> ast.expr:
        if isinstance(node, ast.Slice):
            return self._call("__slice", *(x if x is not None else ast.Constant(None)
                                           for x in (node.lower, node.upper, node.step)))
        if isinstance(node, ast.Tuple):
            return ast.Tuple([self._index(x) for x in node.elts], ast.Load())
        return node

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        self.generic_visit(node)
        return ast.copy_location(self._call("__getitem", node.value, self._index(node.slice)), node)

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        self.generic_visit(node)
        return ast.copy_location(self._call("__attr", node.value, ast.Constant(node.attr)), node)

    def visit_Set(self, node: ast.Set) -> ast.AST:
        self.generic_visit(node)
        node.elts = [self._call("__hashable", x) for x in node.elts]
        return node

    def visit_Dict(self, node: ast.Dict) -> ast.AST:
        self.generic_visit(node)
        node.keys = [k if k is None else self._call("__hashable", k) for k in node.keys]
        return node


_BINOP_NP = {"Add": "add", "Sub": "subtract", "Mult": "multiply", "Div": "divide", "FloorDiv": "floor_divide",
             "Mod": "mod", "Pow": "power", "BitAnd": "bitwise_and", "BitOr": "bitwise_or", "BitXor": "bitwise_xor",
             "Lt": "less", "LtE": "less_equal", "Gt": "greater", "GtE": "greater_equal", "Eq": "equal",
             "NotEq": "not_equal"}
_BINOPS = {"Add": operator.add, "Sub": operator.sub, "Mult": operator.mul, "Div": operator.truediv,
           "FloorDiv": operator.floordiv, "Mod": operator.mod, "Pow": operator.pow, "BitAnd": operator.and_,
           "BitOr": operator.or_, "BitXor": operator.xor, "Lt": operator.lt, "LtE": operator.le,
           "Gt": operator.gt, "GtE": operator.ge, "Eq": operator.eq, "NotEq": operator.ne}
_UNOP_NP = {"USub": "negative", "UAdd": "positive", "Invert": "invert"}
_UNOPS: dict[str, Any] = {"USub": operator.neg, "UAdd": operator.pos, "Invert": operator.invert}


# the functions _BinopCalls and _logic.rewrite call
_CHECKED = {"__pm_compare": _compare, "__pm_power": _power, "__pm_value": _value, "__pm_true": _true,
            "__binop": _binop, "__unop": _unop, "__not": _not, "__truth": _truth, "__getitem": _getitem,
            "__slice": slice, "__attr": _attr, "__hashable": _hashable}


# By expression and logical: _binop_calls's code, a function of the two (expr._memo_put bounds it)
_BINOP_CODE: dict[tuple[str, bool], types.CodeType] = {}


def _binop_calls(expr: str, logical: bool = False):
    """The code of a validated expression as compile_safe_expression compiles it, with its operators
    as calls (_BinopCalls)."""
    from ._logic import rewrite
    from ._safe_eval import _normalize_logical_precedence
    from .expr import _memo_put

    code = _BINOP_CODE.get((expr, logical))
    if code is None:
        tree = _BinopCalls().visit(rewrite(ast.parse(_normalize_logical_precedence(expr), mode="eval"), logical))
        code = compile(ast.fix_missing_locations(tree), "<string>", "eval")
        _memo_put(_BINOP_CODE, (expr, logical), code)
    return code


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
    loaded dataset is read again. Residents of another database (or of a genome that changed)
    are freed. Options are keyed by their values, defaults filled in: each distinct dtype,
    cache_dir, threads, chunk or seed keeps its own copy of the tracks; clear() frees them all."""
    import inspect

    dev = _device(device)
    bound = inspect.signature(Resident.__init__).bind(None, dev, **kw)
    bound.apply_defaults()
    opts = tuple((k, v) for k, v in bound.arguments.items() if k not in ("self", "device"))
    layout = _db_layout()
    for k in [k for k, r in _DEFAULT.items() if not _same_layout(r.layout, layout)]:
        del _DEFAULT[k]
    for r in _DEFAULT.values():
        r.layout = layout           # equal: compared by identity from now on
    key = (layout[0], str(dev), opts)
    if key not in _DEFAULT:
        _DEFAULT[key] = Resident(device=dev, **kw)
    return _DEFAULT[key]


def clear() -> None:
    """Drop the data that gextract_torch and gextract(device=) keep between calls."""
    _DEFAULT.clear()


def gpu_clear() -> None:
    """Free the tracks and the genome that calls with ``device=`` keep in device memory.

    :func:`gextract_torch` and the functions that take ``device=`` keep each track they read on
    the device, so that the next call does not load it again. This drops them and returns the
    memory to the device. A :class:`GpuWindows` keeps its own data until it is deleted.

    Examples
    --------
    >>> import pymisha as pm
    >>> pm.gpu_clear()
    """
    import sys

    clear()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- iterators

_MAX_BINS = 1 << 24   # iterator intervals evaluated at once by gextract_torch


def _scope(r: Resident, intervals, *, canonic: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The scope intervals in genome order (chrom, start; ties in input order), checked as
    gextract checks them (with its error), and the input row of each."""
    from ._shared import _pymisha
    from .intervals import gintervals_all, gintervals_load

    if intervals is None:
        intervals = gintervals_all()
    elif isinstance(intervals, str):
        intervals = gintervals_load(intervals)
    if not isinstance(intervals, pd.DataFrame) or "chrom1" in intervals.columns:
        raise NotImplementedError("only 1D intervals are supported on torch")
    names = intervals["chrom"].astype(str)
    c = r.chrom_ids(names)
    if (c < 0).any():
        raise _pymisha.error(f'Chromosome "{names.iloc[int(np.flatnonzero(c < 0)[0])]}" does not exist')
    s = intervals["start"].to_numpy(np.int64)
    e = intervals["end"].to_numpy(np.int64)
    size = r.np_sizes[c]
    for bad, msg in ((s < 0, "start coordinate must be greater or equal than zero"),
                     (s >= e, "start coordinate must be lesser than end coordinate"),
                     (e > size, "end coordinate exceeds chromosome boundaries")):
        if bad.any():
            j = int(np.flatnonzero(bad)[0])
            raise _pymisha.error(f"Interval ({names.iloc[j]}, {s[j]}, {e[j]}): {msg}")
    if canonic and len(intervals) > 1:
        from ._shared import _canonic_scope

        # Validate the original rows before merging can discard invalid coordinates.
        return _scope(r, _canonic_scope(intervals))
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


def _iterator_spec(r: Resident, exprs: list[str], iterator, chroms: Any = None):
    """An integer bin size, iterator intervals (chrom index, start, end; sorted, overlaps merged),
    or "scope" (each scope interval is a row)."""
    from ._shared import _check_bin_size, _check_iterator_intervals, _pymisha, _with_canonical_chroms
    from .extract import _implicit_iterator
    from .intervals import gintervals_canonic, gintervals_load
    from .tracks import _track_core_info, gtrack_exists

    if isinstance(iterator, (bool, np.bool_)):
        raise _pymisha.error("Invalid format of intervals argument")   # as the CPU, as R
    if isinstance(iterator, (int, np.integer)):
        _check_bin_size(iterator)
        if iterator <= 0:      # _SCOPE_ITERATOR: the scope intervals as they are, which the CPU takes unmerged
            raise NotImplementedError("the scope intervals as the iterator are not supported on torch")
        return int(iterator)
    if iterator is None:
        iterator = _implicit_iterator(exprs)     # gextract's rules and errors
        if iterator is None:
            return "scope"
        if isinstance(iterator, (int, np.integer)):
            return int(iterator)
    if isinstance(iterator, str) and gtrack_exists(iterator):
        if int(_track_core_info(iterator, brief=True).get("dimensions", 1) or 1) != 1:
            raise NotImplementedError(f"2D track {iterator} is not supported on torch")
        t = r.track(iterator, chroms)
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
        if iterator.empty:      # gintervals_canonic gives None, which _scope reads as the genome
            none = np.empty(0, np.int64)
            return none, none, none
        it = _with_canonical_chroms(iterator[["chrom", "start", "end"]])
        _check_iterator_intervals(it)     # the CPU's errors
        it = gintervals_canonic(it, unify_touching_intervals=False)
        c, s, e, _ = _scope(r, it)
        return c, s, e
    raise NotImplementedError(f"iterator {iterator!r} is not supported on torch")


def _iterator_arg(iterator: Any) -> Any:
    """A float bin size as the CPU takes it: truncated to an integer."""
    if isinstance(iterator, (float, np.floating)):
        from ._shared import _check_bin_size

        _check_bin_size(iterator)
        return int(iterator)
    return iterator


def _rows(r: Resident, exprs: list[str], intervals, iterator, *, canonic: bool = False):
    """Iterator intervals in gextract's order, in pieces of at most _MAX_BINS: yields numpy
    (chrom, start, end, intervalID) per piece. The model runs of the query are released at
    the end."""
    try:
        yield from _row_pieces(r, exprs, intervals, iterator, canonic=canonic)
    finally:
        r._potts_runs.clear()
        r._model_runs.clear()


def _row_pieces(r: Resident, exprs: list[str], intervals, iterator, *, canonic: bool = False):
    from . import _gpu_vt

    scope = _scope(r, intervals, canonic=canonic)
    spec = _iterator_spec(r, exprs, iterator, scope[0])
    c, s, e, order = scope
    r._model_grid = isinstance(spec, int)
    if isinstance(spec, str):     # "scope"
        _gpu_vt.model_check(r, exprs, c, s, e, False)
        t = r.torch
        for a in range(0, max(len(c), 1), _MAX_BINS):
            sl = slice(a, a + _MAX_BINS)
            yield tuple(t.as_tensor(x[sl], device=r.device) for x in (c, s, e, order + 1))
        return
    if isinstance(spec, int):
        _gpu_vt.model_check(r, exprs, c, s, e, True)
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
            if b == 1 and z == a + 1 and pe[a] > ps[a]:
                # A single fixed run needs no repeat_interleave or row lookups.
                starts = t.arange(int(ps[a]), int(pe[a]), device=r.device)
                yield (t.full_like(starts, int(c[row[a]])), starts, starts + 1,
                       t.full_like(starts, int(order[row[a]]) + 1))
                continue
            tc, ts, te = (t.as_tensor(x[a:z], device=r.device) for x in (c[row], ps, pe))
            bc, bs, be, brow = r.bins(tc, ts, te, b)
            yield bc, bs, be, t.as_tensor(order[row[a:z]], device=r.device)[brow] + 1
        return
    ic, is_, ie = spec
    xc, xs, xe, xrow = _intersect(r, scope, ic, is_, ie)
    _gpu_vt.model_check(r, exprs, xc, xs, xe, False)
    t = r.torch
    for a in range(0, max(len(xc), 1), _MAX_BINS):
        sl = slice(a, a + _MAX_BINS)
        yield tuple(t.as_tensor(x[sl], device=r.device) for x in (xc, xs, xe, order[xrow] + 1))


def gextract_torch(expr: str | list[str], intervals: pd.DataFrame | str | None = None, iterator: Any = None,
                   colnames: list[str] | None = None, *, device: Any = None, dtype: str = "float32",
                   cache_dir: str | None = None, threads: int = 16) -> dict[str, Any]:
    """Return track expression values as torch tensors, computed on a GPU or on the CPU.

    The same values as :func:`gextract`, evaluated by torch. Tracks are read from the database
    into the memory of ``device`` once and kept between calls, so a later call over any
    intervals costs a gather. Supported: Dense, Sparse and Array tracks (per-chromosome and
    indexed); virtual tracks on a track with the functions avg, sum, min, max, nearest, stddev,
    quantile, exists, size, first, last, lse, sample, weighted.sum, the positions max.pos.*,
    min.pos.*, first.pos.*, last.pos.* and sample.pos.* (abs and relative), and on a Dense track
    global.percentile, global.percentile.min and global.percentile.max; the array slices of
    :func:`gvtrack_array_slice`; virtual tracks on an intervals source (a DataFrame or an
    intervals set) with distance, distance.center, distance.edge, coverage and neighbor.count;
    the sequence functions pwm, pwm.max, pwm.max.pos, pwm.count (with spatial weights
    ``spat_factor``/``spat_bin``/``spat_min``/``spat_max``), kmer.count, kmer.frac,
    masked.count, masked.frac, potts, potts.max, potts.max.pos and potts.count; virtual tracks
    on a model or a function (``src`` of :func:`gvtrack_create`), a model's output kept on the
    device when its ``score`` returns a tensor there;
    ``sshift``/``eshift`` and filters (for every function above but the sequence functions);
    and expressions with the numpy functions of misha expressions. Anything else (2D tracks, an
    intervals source with a value column, the pwm edit-distance functions, potts vtracks with
    ``max_edits`` other than ``potts.max`` with ``max_edits=1``, a filter on a sequence function)
    raises ``NotImplementedError``.

    Values equal :func:`gextract`'s with ``dtype="float32"``, except: pwm, pwm.max, potts and
    the two-strand potts.max and potts.count agree within float rounding (about 1e-6
    relative), as do, possibly in the last bit, sums in double (weighted.sum, coverage under a
    filter); lse is exact on a Dense track, but on a Sparse or Array track it differs more the
    more values a window holds (about 3e-6 relative at 3,000 values, 3e-5 at 12,800), because
    :func:`gextract` adds the values one at a time in single precision, as R misha does, and
    torch in double; stddev under a filter is computed in double, where :func:`gextract` merges
    the float mean and stddev of each unmasked part, so they differ more the larger the mean is
    against the spread (1e-3 relative for values near 10000 that spread over 0.1);
    sample and sample.pos.* draw from torch's
    generator, not misha's; and quantile is exact where :func:`gextract` samples the values (a
    window holding more than ``CONFIG['max_data_size']`` of them). Where two source
    intervals of a distance function are equally near and give different values (misha's answer
    then depends on its search tree), those rows are computed by :func:`gextract`'s code on the
    CPU, as are the rows of nearest under a filter on a Sparse or Array track that have no
    unmasked value.

    On CUDA, besides: numpy functions in expressions (``np.log2``, ``np.exp``, ...) and
    divisions can differ from the CPU in the last bit of a double; min and max over a window
    holding both 0 and -0 can return either zero; avg and sum over many values are added in
    another order and can differ from the CPU in the last bit; and under a filter that order
    is not fixed, so they can differ in the last bit between runs. On either device,
    the numpy functions that are not exactly rounded (``np.exp``, ``np.log``, ``np.sin``,
    ``np.tanh``, ``np.power``, ``**`` and the like) can differ from numpy's in the last bits of a
    double, and on torch's CPU device so can ``np.sqrt`` and ``** 0.5`` (torch does not round
    them exactly there).

    Parameters
    ----------
    expr : str or list of str
        Track expressions.
    intervals : DataFrame or str, optional
        Scope: 1D intervals or the name of an intervals set. Default: the whole genome.
    iterator : int, str or DataFrame, optional
        A bin size (a float is truncated to an integer), a track name, intervals, or None for
        the expression's own iterator, as in :func:`gextract`.
    colnames : list of str, optional
        Keys of the values in the result, refused as :func:`gextract` refuses them (a repeated
        name, or a name of a column gextract adds). Default: the expressions.
    device : str or torch.device, optional
        Default ``"cuda"`` when a GPU is available, otherwise ``"cpu"``.
    dtype : {"float32", "float16", "bfloat16"}
        Storage of track values on the device. float32 keeps the values; float16 and bfloat16
        take half the memory and keep about 3 and 2 significant digits. float16 also keeps
        values below about 6e-5 (2^-14) only as multiples of about 6e-8 (2^-24), so values below
        about 3e-8 become 0, and raises for a track with values past 65504.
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


def _value_names(exprs: list[str], colnames) -> list[str]:
    """The keys of the values: the colnames, refused as gextract refuses them, or the expressions,
    a name taken by a coordinate column or an earlier value given "_" until it is free (as
    gextract names the columns it computes in Python)."""
    from .extract import _check_colnames

    names = list(colnames) if colnames is not None else list(exprs)
    if len(names) != len(exprs):
        raise ValueError("colnames must have one name per expression")
    _check_colnames(colnames)
    used = {"chrom", "start", "end", "intervalID"}
    out = []
    for n in map(str, names):
        while n in used:
            n += "_"
        used.add(n)
        out.append(n)
    return out


def _extract(r: Resident, expr, intervals, iterator, colnames) -> dict[str, Any]:
    t = r.torch
    exprs = [expr] if isinstance(expr, str) else list(expr)
    from ._r_expr import translate

    names = _value_names(exprs, colnames)
    exprs = [translate(e) for e in exprs]
    iterator = _iterator_arg(iterator)
    r.new_call()
    parts: dict[str, list] = {k: [] for k in ("chrom", "start", "end", "intervalID", *names)}
    for c, s, e, iid in _rows(r, exprs, intervals, iterator):
        for k, v in zip(("chrom", "start", "end", "intervalID"), (c, s, e, iid), strict=True):
            parts[k].append(v)
        for n, x in zip(names, exprs, strict=True):
            parts[n].append(r.eval(x, c, s, e))
    return {k: t.cat(v) if v else t.empty(0, device=r.device) for k, v in parts.items()}


def variants_eval(device, expr: str, chroms, starts, ends, pos, base) -> np.ndarray:
    """gextract_variants' values of *expr* on rows (chroms, starts, ends), each read with base
    *base* (0..3 = A, C, G, T) at genomic position *pos*."""
    r = resident(device)
    t = r.torch
    r.new_call()
    c = t.as_tensor(r.chrom_ids(chroms), device=r.device)
    s, e, p, b = (t.as_tensor(np.asarray(x, dtype=np.int64), device=r.device) for x in (starts, ends, pos, base))
    sub = (r.seq(c)["off"][c] + p, b.to(t.uint8))
    return np.asarray(r.eval(expr, c, s, e, sub=sub).cpu().numpy())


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
    for n in _value_names(exprs, names):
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

    A device holds one copy of the genome in each form: with ``seq="uint8"`` it is the copy that
    :func:`gseq_extract_edited` and :func:`gextract_torch` read, and GpuWindows of one form share
    theirs. The 2-bit form is a copy of its own, since those functions read one byte per base.
    The genome and the targets are read once, at construction: files rewritten later are not
    read again (make a new GpuWindows for them).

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
        from . import _gpu_vt

        r._model_grid = True
        try:
            _gpu_vt.model_check(r, exprs, np.arange(len(sizes)), np.zeros(len(sizes), dtype=np.int64),
                                sizes.astype(np.int64), True)
            for a in range(len(sizes) if exprs else 0):
                # the bins of the chromosome, _MAX_BINS at a time
                for p in range(0, int(nb[a]), _MAX_BINS):
                    q = min(int(nb[a]), p + _MAX_BINS)
                    c, s, e, _ = r.bins(torch.full((1,), a, dtype=torch.int64, device=r.device),
                                        torch.full((1,), p * self.binsize, dtype=torch.int64, device=r.device),
                                        torch.full((1,), min(int(sizes[a]), q * self.binsize), dtype=torch.int64,
                                                   device=r.device), self.binsize)
                    for j, x in enumerate(exprs):
                        v = r.eval(x, c, s, e)
                        if self.dtype == torch.float16 and bool((v[v.isfinite()].abs() > 65504).any()):
                            raise ValueError(f"target {self.names[j]} has values past float16's 65504; "
                                             'use dtype="float32" or "bfloat16"')
                        y[int(self._boff[a]) + p:int(self._boff[a]) + q, j] = v.to(self.dtype)
        finally:
            r._potts_runs.clear()
            r._model_runs.clear()
        self._y = y
        # what the targets were computed from is not needed for batches: the source tracks, the
        # one-byte genome a sequence target read (kept below if seq="uint8"), filters, masks
        r.tracks.clear()
        r._seq = None
        r._masks.clear()
        r.__dict__.pop("_gpu_seq_lower", None)
        if seq is not None:
            # the device's one copy of the genome in this form, shared with gseq_extract_edited
            # and gextract_torch (uint8) or with other GpuWindows (2bit)
            state = _SeqState(r.names, r.np_sizes)
            state.check_missing(None)   # windows may read any chromosome
            sq = _device_seq(r.device, r.names, r.threads, r.cache_dir, seq, state)
            sq.check(None)
            self._sq, self._seq_off = sq, sq["off"]
            if seq == "uint8":
                r._seq, r._seq_state, self._codes = sq, state, sq["codes"]
            else:
                self._packed, self._nmask = sq["packed"], sq["nmask"]

    def _gather_codes(self, c, start, length, mask=None):
        from ._gpu_edit import _masked_at

        torch, r = self._r.torch, self._r
        idx = start[:, None] + torch.arange(length, device=r.device)
        inside = (idx >= 0) & (idx < r.sizes[c][:, None])
        g = (self._seq_off[c][:, None] + idx).clamp(min=0)
        if self.seq == "uint8":
            g = g.clamp(max=len(self._codes) - 1)
            codes = self._codes[g]
        else:
            g = g.clamp(max=len(self._packed) * 4 - 1)
            two = (self._packed[g >> 2] >> ((g & 3) * 2).to(torch.uint8)) & 3
            isn = (self._nmask[g >> 3] >> (g & 7).to(torch.uint8)) & 1
            codes = torch.where(isn.bool(), 4, two.to(torch.int64)).to(torch.uint8)
        return torch.where(inside, _masked_at(mask, g, codes), 4)

    def batches(self, intervals: pd.DataFrame, batch_size: int, *, shift: int = 0, rc: bool = False,
                crop: int = 0, strand_pairs: list | None = None, seed: int = 60427, epoch: int = 0,
                shuffle: bool = True, drop_last: bool = False, mask: pd.DataFrame | None = None):
        """Yield batches ``(x, y)`` of windows, gathered on the device.

        Parameters
        ----------
        intervals : DataFrame or str
            Windows of one width, a multiple of ``binsize``, starting on the bin grid, or the name
            of a saved intervals set. A window of strand -1 (a ``strand`` column) is read as
            :func:`gseq_extract` reads it, reverse complemented: its sequence reverse complemented,
            its target bins in reverse order and the targets named in ``strand_pairs`` swapped. A
            flip drawn by ``rc`` reverses that.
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
        mask : DataFrame, optional
            Intervals of the genome (``chrom``, ``start``, ``end``) whose bases read as N in
            every batch's sequence, for example held-out regions a model must not see. A masked
            base stays N after the shift and the reverse complement. The targets are not masked:
            mask them out of the loss, or leave the windows that hold them out of
            ``intervals``.

        Yields
        ------
        x : Tensor
            One-hot sequence ``(B, 4, width)`` (A, C, G, T; N all zero), or None with ``seq=None``.
        y : Tensor
            Targets ``(B, n_targets, width / binsize - 2 * crop)``. A bin without a value (most
            bins of a Sparse track, NaN in the track) is NaN: mask it out of the loss.
        """
        torch, r = self._r.torch, self._r
        if isinstance(intervals, str):      # a saved set, with its strand column
            from .intervals import gintervals_load

            intervals = gintervals_load(intervals)
        fm = None
        if mask is not None and self.seq is not None:
            from ._gpu_edit import _flat_mask, _genome_mask

            fm = _flat_mask(self._seq_off[:-1], r.sizes, *_genome_mask(r, mask))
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
        from .windows import _minus_strand

        minus = torch.as_tensor(_minus_strand(intervals) if isinstance(intervals, pd.DataFrame)
                                else np.zeros(len(s), dtype=bool), device=r.device)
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
            flip = flip ^ minus[idx]
            cb, sb = c[idx], s[idx]
            x = None
            if self.seq is not None:
                codes = self._gather_codes(cb, sb + jit, L, fm)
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
