"""Sequence edits applied to a batch of DNA windows with torch, on a GPU or on the CPU.

The public functions are at the end: ``gseq_extract_edited``, the ``gseq_edit_*`` functions that
make its edits, and ``gseq_pwm_sample``. The rest (``Seqs``, ``Edits``, ``perturb`` and the payload
makers) is the layer they run on, with tensors in and out; its names may change. torch is
imported on first use.

Sequences are uint8 codes (A=0 C=1 G=2 T=3, anything else 4) in one flat array on the device
with an offset per sequence (``Seqs``): the genome of the current database, or any set of
sequences. An edit replaces the span [start, end) of the sequence under one output row by a
payload of ``length`` bases:

- substitution, or a motif written over the sequence: length == end - start;
- insertion: start == end; deletion: length == 0;
- copy of another segment, of this genome or of another one: the payload points at it;
- reverse complement of a segment: the payload is the same segment, read on the minus strand;
- shuffle: the payload is the segment's own bases, permuted.

A payload is a pointer (buffer, flat offset, length, strand): buffer 0 is the sequence source,
buffer 1 the literal bases the table carries (``Edits.payload``), buffers 2.. are other sources
given to ``perturb``. Every kind of edit is one row of the same table, and a batch with any number
of edits per row is built without a Python loop over edits.

    sq = Seqs.genome(Resident("cuda"))
    ed = Edits.literal(row, pos, motif_codes)                 # write a motif at pos of each row
    x = perturb(sq, chrom, start, 524288, ed)                 # (B, L) uint8 codes
    x, ref_pos, edit_id = perturb(sq, chrom, start, L, ed, maps=True)

The output keeps the window length L. Where edits change the length, ``anchor`` says which
reference position keeps its place: "left" the window start (the right end takes in or drops
sequence), "right" the end, "center" the middle, or a (B,) tensor of reference positions. An edit
before the anchor shifts the sequence on its left; an insertion at the anchor goes to its right.
An edit that spans the anchor counts only for its part before the anchor: the replaced bases
there, less the payload bases that take their place. ``ref_pos`` (-1 for payload bases and
outside the sequence) and ``edit_id`` (-1 for reference bases) align model outputs to reference
coordinates after length changes.

Edits of one row must not overlap. An insertion at p together with an edit that replaces
[p, p + k) is allowed and comes first; insertions at the same position keep their row order in
the table.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, overload

import numpy as np
import pandas as pd

from ._gpu import _CODE_LUT, _torch
from ._shared import _checked_int64

_BASES = np.frombuffer(b"ACGTN", dtype=np.uint8)
_FIELDS = ("row", "start", "end", "buf", "src", "length", "rc")


def encode(seqs: str | Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Strings -> (flat uint8 codes, length of each)."""
    if isinstance(seqs, str):
        seqs = [seqs]
    lens = np.fromiter((len(s) for s in seqs), dtype=np.int64, count=len(seqs))
    try:
        raw = "".join(seqs).encode("ascii")
    except UnicodeEncodeError:
        raise ValueError("sequences must be ASCII") from None
    return _CODE_LUT[np.frombuffer(raw, dtype=np.uint8)], lens


def decode(codes) -> list[str]:
    """(B, L) codes -> strings."""
    return [r.tobytes().decode() for r in _BASES[codes.cpu().numpy()]]


def _codes(x):
    """A tensor of codes as uint8, every value other than 0 to 3 as 4."""
    torch = _torch()
    if x.dtype.is_floating_point or x.dtype == torch.bool:
        raise ValueError("sequences given as codes must be integers (A=0, C=1, G=2, T=3, other 4)")
    return torch.where((x >= 0) & (x <= 3), x, 4).to(torch.uint8)


def onehot_codes(codes, dtype: str = "float32", channels_last: bool = False):
    """(B, 4, L) one-hot of codes (rows A, C, G, T; N all zero), or (B, L, 4)."""
    torch = _torch()
    x = torch.eye(5, 4, dtype=getattr(torch, dtype), device=codes.device)[codes.long()]
    return x if channels_last else x.transpose(1, 2)


def from_onehot(x, channels_last: bool = False):
    """Codes of a one-hot (B, 4, L) or (B, L, 4); a position with no single 1 is N."""
    d = -1 if channels_last else 1
    return _torch().where(x.sum(d) == 1, x.argmax(d), 4).to(_torch().uint8)


class Seqs:
    """Sequences on a device: flat ``codes``, and per sequence its offset ``off`` and size."""

    def __init__(self, codes, off, sizes, mask=None):
        self.codes, self.off, self.sizes = codes, off, sizes
        self.device = codes.device
        self.mask = mask          # (starts, running max of ends) of masked flat ranges, sorted

    def at(self, idx):
        """Codes at flat ``idx`` (in range), N where masked."""
        return _masked_at(self.mask, idx, self.codes[idx])

    def masked(self, chrom, start, end) -> Seqs:
        """The same sequences with [start, end) of sequence ``chrom`` read as N."""
        if not len(_t(chrom, self.device)):
            return self
        return Seqs(self.codes, self.off, self.sizes, _flat_mask(self.off, self.sizes, chrom, start, end))

    @classmethod
    def genome(cls, resident, chroms=None) -> Seqs:
        """The genome held by a ``pymisha._gpu.Resident`` (chromosome index = sequence index);
        ``chroms``: the chromosome indices the caller reads (``Resident.seq``)."""
        s = resident.seq(chroms)
        return cls(s["codes"], s["off"][:-1], resident.sizes)

    @classmethod
    def of(cls, x, device: Any = None) -> Seqs:
        """Sequences given as strings, or as an (N, L) tensor of codes: row i is sequence i."""
        torch = _torch()
        if torch.is_tensor(x):
            n, ln = x.shape
            x = _codes(x)
            return cls(x.reshape(-1), torch.arange(n, device=x.device) * ln,
                       torch.full((n,), ln, device=x.device))
        flat, lens = encode(x)
        t = torch.as_tensor(lens, device=device)
        return cls(torch.as_tensor(flat, device=device), t.cumsum(0) - t, t)


def _flat_mask(off, sizes, chrom, start, end):
    """[start, end) of sequence ``chrom`` (offsets ``off``, sizes ``sizes``) as flat ranges:
    (sorted starts, running max of the ends), what ``_masked_at`` reads."""
    torch = _torch()
    d = off.device
    c = _t(chrom, d)
    lo = off[c] + _t(start, d).clamp(min=0).minimum(sizes[c])
    hi = off[c] + _t(end, d).clamp(min=0).minimum(sizes[c])
    lo, o = lo.sort()
    return lo, torch.cummax(hi[o], 0).values


def _masked_at(mask, idx, codes):
    """``codes`` (read at flat ``idx``) with 4 where idx is in a range of ``mask`` (None: none)."""
    if mask is None or not len(mask[0]):
        return codes
    torch = _torch()
    ms, me = mask
    j = torch.searchsorted(ms, idx, right=True) - 1
    return torch.where((j >= 0) & (idx < me[j.clamp(min=0)]), 4, codes)


def _genome_mask(r, mask: pd.DataFrame):
    """(chrom index, start, end) tensors of mask intervals on the genome of Resident ``r``."""
    from .windows import _mask_coords

    starts, ends = _mask_coords(mask)
    # (by the database's names and aliases, also those of its chrom_aliases.tsv)
    names = mask["chrom"].astype(str)
    bad = sorted(set(names[r.chrom_ids(names) < 0]))
    if bad:
        raise ValueError(f"mask intervals on chromosomes that are not in the genome: {', '.join(bad[:5])}")
    return r.intervals(mask.assign(start=starts, end=ends))


def _t(x, device, dtype=None):
    torch = _torch()
    if torch.is_tensor(x):
        return x.to(device=device, dtype=dtype or x.dtype)
    return torch.as_tensor(np.array(x), device=device, dtype=dtype or torch.int64)


class Edits:
    """A table of edits, one per element of its (E,) tensors.

    row: output row the edit applies to. start, end: the replaced span, in coordinates of that
    row's sequence. buf, src, length, rc: the payload, ``length`` bases from flat offset ``src`` of
    buffer ``buf``, reverse complemented where ``rc``. payload: the literal bases (buffer 1).
    """

    def __init__(self, row, start, end, buf, src, length, rc, payload=None):
        self.row, self.start, self.end, self.buf = row, start, end, buf
        self.src, self.length, self.rc = src, length, rc
        self.payload = payload if payload is not None else _torch().zeros(1, dtype=_torch().uint8, device=row.device)

    def __len__(self) -> int:
        return len(self.row)

    # ---------------------------------------------------------------- constructors
    @classmethod
    def literal(cls, row, start, seqs, end=None, device: Any = None) -> Edits:
        """Write literal sequences: over [start, start + len) by default (substitution, motif),
        or in place of [start, end) (``end=start`` inserts). ``seqs``: one string for all rows, a
        list of strings, an (E,) tensor of single bases or an (E, W) tensor of codes."""
        torch = _torch()
        if torch.is_tensor(seqs):
            device = seqs.device
            row = _t(row, device)
            pay = _codes(seqs[:, None] if seqs.ndim == 1 else seqs.expand(len(row), -1))
            w = pay.shape[1]
            ln = torch.full_like(row, w)
            src = torch.arange(len(row), device=device) * w
            pay = pay.reshape(-1)
        else:
            row = _t(row, device)
            if isinstance(seqs, str):
                flat, _ = encode(seqs)
                ln = torch.full_like(row, len(flat))
                src = torch.zeros_like(row)
            else:
                flat, lens = encode(seqs)
                ln = _t(lens, row.device)
                src = ln.cumsum(0) - ln
            pay = torch.as_tensor(flat, device=row.device)
        start = _t(start, row.device).expand_as(row)
        end = start + ln if end is None else _t(end, row.device).expand_as(row)
        return cls(row, start, end, torch.ones_like(row), src, ln, torch.zeros_like(row, dtype=torch.bool),
                   pay if len(pay) else None)

    @classmethod
    def delete(cls, row, start, end, device: Any = None) -> Edits:
        """Delete [start, end)."""
        row = _t(row, device)
        z = _torch().zeros_like(row)
        return cls(row, _t(start, row.device).expand_as(row), _t(end, row.device).expand_as(row), z, z, z, z.bool())

    @classmethod
    def copy(cls, row, start, end, src, length, rc=False, buf: int = 0, device: Any = None) -> Edits:
        """Replace [start, end) by ``length`` bases at flat offset ``src`` of buffer ``buf`` (0: the
        sequence source, so ``src = seqs.off[chrom] + pos``; 2..: the ``extra`` sources of perturb)."""
        torch = _torch()
        row = _t(row, device)
        d = row.device
        return cls(row, _t(start, d).expand_as(row), _t(end, d).expand_as(row), torch.full_like(row, buf),
                   _t(src, d).expand_as(row), _t(length, d).expand_as(row),
                   _t(rc, d, torch.bool).expand_as(row))

    @classmethod
    def revcomp(cls, seqs: Seqs, chrom, row, start, end) -> Edits:
        """Reverse complement [start, end) in place. ``chrom`` (E,) is the sequence of each edit."""
        row = _t(row, seqs.device)
        start, end = _t(start, seqs.device).expand_as(row), _t(end, seqs.device).expand_as(row)
        return cls.copy(row, start, end, seqs.off[_t(chrom, seqs.device)] + start, end - start, rc=True)

    @classmethod
    def shuffle(cls, seqs: Seqs, chrom, row, start, end, k: int = 1, generator=None) -> Edits:
        """Shuffle [start, end) in place keeping its k-mer counts (k = 1: base counts, k = 2:
        dinucleotide counts). N stays at its position. All segments must be inside their sequence."""
        torch = _torch()
        d = seqs.device
        row = _t(row, d)
        start, end = _t(start, d).expand_as(row), _t(end, d).expand_as(row)
        ln = end - start
        w = int(ln.max()) if len(row) else 0
        j = torch.arange(w, device=d)
        valid = j < ln[:, None]
        seg = seqs.at(((seqs.off[_t(chrom, d)] + start)[:, None] + j).clamp(max=len(seqs.codes) - 1))
        seg = torch.where(valid, seg, 4)
        out = shuffle_codes(seg, k, generator)
        return cls(row, start, end, torch.ones_like(row), ln.cumsum(0) - ln, ln,
                   torch.zeros_like(row, dtype=torch.bool), out[valid])

    @classmethod
    def snv_scan(cls, seqs: Seqs, chrom, start, n: int) -> tuple[Edits, Any, Any]:
        """Saturation mutagenesis: for window w of W, the 3 substitutions at each of the n positions
        from start[w], one per output row (row = w * 3n + 3 * position + i). Returns (edits,
        window of each row, alternative base of each row); the i-th alternative of a position is
        the i-th base of A, C, G, T that is not the reference (N gets A, C, G)."""
        torch = _torch()
        d = seqs.device
        chrom, start = _t(chrom, d), _t(start, d)
        x = (start[:, None] + torch.arange(n, device=d)).repeat_interleave(3, 1)       # (W, 3n)
        ref = seqs.at(seqs.off[chrom][:, None] + x).long()
        i = torch.arange(3, device=d).repeat(n)
        alt = (i + (i >= ref)).to(torch.uint8).reshape(-1)
        row = torch.arange(alt.numel(), device=d)
        win = torch.arange(len(start), device=d).repeat_interleave(3 * n)
        return cls.literal(row, x.reshape(-1), alt), win, alt

    @classmethod
    def cat(cls, parts: Sequence[Edits]) -> Edits:
        """One table from several (their literal payloads are joined)."""
        torch = _torch()
        base, src = 0, []
        for p in parts:
            src.append(torch.where(p.buf == 1, p.src + base, p.src))
            base += len(p.payload)
        f = {k: torch.cat([getattr(p, k) for p in parts]) for k in _FIELDS if k != "src"}
        return cls(f["row"], f["start"], f["end"], f["buf"], torch.cat(src), f["length"], f["rc"],
                   torch.cat([p.payload for p in parts]))

    # ---------------------------------------------------------------- reshaping
    def take(self, idx) -> Edits:
        """The edits at ``idx`` (an index or boolean tensor); the payload is shared."""
        f = [getattr(self, k)[idx] for k in _FIELDS]
        return Edits(f[0], f[1], f[2], f[3], f[4], f[5], f[6], self.payload)

    def rows(self, lo: int, hi: int) -> Edits:
        """The edits of output rows [lo, hi), renumbered from 0: one batch of a long table."""
        e = self.take((self.row >= lo) & (self.row < hi))
        e.row = e.row - lo
        return e

    def each(self) -> tuple[Edits, Any]:
        """Every edit on an output row of its own (a scan: one perturbation per output sequence).
        Returns (edits, the former row of each new row), to index the windows with."""
        e = self.take(slice(None))
        e.row = _torch().arange(len(self), device=self.row.device)
        return e, self.row


def _order(ed: Edits):
    """Edits sorted by (row, start, end), stable. Three sorts, so no key can overflow."""
    torch = _torch()
    o = torch.argsort(ed.end, stable=True)
    o = o[torch.argsort(ed.start[o], stable=True)]
    return o[torch.argsort(ed.row[o], stable=True)]


def check_edits(ed: Edits) -> None:
    """Raise if end < start somewhere or two edits of a row overlap."""
    o = _order(ed)
    r, s, e = ed.row[o], ed.start[o], ed.end[o]
    if bool((e < s).any()):
        raise ValueError("edit with end < start")
    if bool(((r[1:] == r[:-1]) & (s[1:] < e[:-1])).any()):
        raise ValueError("edits of a row overlap")


def _read(buffers, buf, idx):
    """Bases at flat ``idx`` of buffer ``buf``, per element; N where buf is -1."""
    torch = _torch()
    v = torch.full(idx.shape, 4, dtype=torch.uint8, device=idx.device)
    for b, data in enumerate(buffers):
        sel = buf == b
        get, n = (data.at, len(data.codes)) if isinstance(data, Seqs) else (data.__getitem__, len(data))
        v = torch.where(sel, get(torch.where(sel, idx, 0).clamp(0, n - 1)), v)
    return v


def _comp(codes, where=None):
    torch = _torch()
    c = torch.where(codes < 4, 3 - codes, codes)
    return c if where is None else torch.where(where, c, codes)


_ANCHORS = ("left", "right", "center")


def _anchor(anchor, start, L: int):
    """The anchor position of each row: a name, one position, or one position per row."""
    if isinstance(anchor, str):
        if anchor not in _ANCHORS:
            raise ValueError(f'anchor must be "left", "right", "center" or positions, not {anchor!r}')
        return start + {"left": 0, "right": L, "center": L // 2}[anchor]
    a = _t(anchor, start.device)
    if a.ndim == 0:
        return a.expand_as(start)
    if a.shape != start.shape:
        raise ValueError(f"anchor has {tuple(a.shape)} positions for {len(start)} rows")
    return a


def perturb(seqs: Seqs, chrom, start, L: int, edits: Edits | None = None, anchor: Any = "left",
            strand=None, extra: Sequence[Seqs] = (), maps: bool = False, check: bool = False,
            general: bool | None = None):
    """Edited windows, (B, L) uint8 codes.

    chrom, start: (B,) sequence index and start of each output row's window. edits: an ``Edits``
    table whose ``row`` indexes the output rows. anchor: see the module docstring. strand: (B,) bool,
    True reverse complements the row after editing. extra: more sequence sources, buffers 2...
    maps: also return ref_pos and edit_id, (B, L) int64. check: validate the table (one host
    sync). general: force (True) or forbid (False) the path that handles length changes; by
    default it is used only when some edit changes the length.
    Positions outside the sequence are N.
    """
    torch = _torch()
    dev = seqs.device
    chrom, start = _t(chrom, dev), _t(start, dev)
    B = len(start)
    _anchor(anchor, start, L)                                 # a bad anchor raises with or without edits
    p = torch.arange(L, device=dev)
    coff, clen = seqs.off[chrom][:, None], seqs.sizes[chrom][:, None]
    ed = edits if edits is not None and len(edits) else None
    buffers: list = []
    if ed is not None:
        if check:
            check_edits(ed)
        buffers = [seqs, ed.payload, *(s.codes for s in extra)]
        if general is None:
            general = bool((ed.length != ed.end - ed.start).any())
    ref_pos: Any = None
    eid: Any = None
    if ed is None or not general:
        x = start[:, None] + p
        inchr = (x >= 0) & (x < clen)
        codes = torch.where(inchr, seqs.at((coff + x).clamp(0, len(seqs.codes) - 1)), 4)
        if maps:
            ref_pos = torch.where(inchr, x, -1)
            eid = torch.full((B, L), -1, dtype=torch.int64, device=dev)
        if ed is not None:
            # equal-length edits: write each payload base at its place
            e = torch.repeat_interleave(torch.arange(len(ed), device=dev), ed.length)
            k = torch.arange(len(e), device=dev) - (ed.length.cumsum(0) - ed.length)[e]
            col = ed.start[e] - start[ed.row[e]] + k
            ok = (col >= 0) & (col < L)
            e, k, col = e[ok], k[ok], col[ok]
            rc = ed.rc[e]
            v = _read(buffers, ed.buf[e], ed.src[e] + torch.where(rc, ed.length[e] - 1 - k, k))
            at = ed.row[e] * L + col
            codes.view(-1)[at] = _comp(v, rc)
            if maps:
                ref_pos.view(-1)[at] = -1
                eid.view(-1)[at] = e
    else:
        o = _order(ed)
        row = ed.row[o]
        counts = torch.bincount(row, minlength=B)
        K = max(int(counts.max()), 1)
        slot = row * K + torch.arange(len(ed), device=dev) - (counts.cumsum(0) - counts)[row]

        def pad(v, fill):
            out = torch.full((B * K,), fill, dtype=v.dtype, device=dev)
            out[slot] = v[o]
            return out.view(B, K)

        big = torch.iinfo(torch.int64).max
        s, e, m = pad(ed.start, big), pad(ed.end, big), pad(ed.length, 0)
        valid = pad(torch.ones_like(ed.rc), False)
        dl = torch.where(valid, m - (e - s), 0)
        after = torch.cumsum(dl, 1)                                  # length change up to and with edit i
        E = torch.where(valid, s + after - dl, big)                  # edited coordinate of edit i
        a = _anchor(anchor, start, L)[:, None]
        # an edit across the anchor counts for its part before it
        part = torch.where(e <= a, dl, -(a - s - m).clamp(min=0))
        shift = torch.where(valid & (s < a), part, 0).sum(1)
        q = (start + shift)[:, None] + p                             # edited coordinate per output
        i = torch.searchsorted(E, q, right=True) - 1                 # last edit starting at or before q
        has = i >= 0
        ic = i.clamp(min=0)
        Ei, mi = E.gather(1, ic), m.gather(1, ic)
        inpay = has & (q < Ei + mi)
        x = q - torch.where(has, after.gather(1, ic), 0)             # reference coordinate
        k = q - Ei
        rci = pad(ed.rc, False).gather(1, ic) & inpay
        pidx = pad(ed.src, 0).gather(1, ic) + torch.where(rci, mi - 1 - k, k)
        inchr = (x >= 0) & (x < clen)
        bufi = torch.where(inpay, pad(ed.buf, 0).gather(1, ic), torch.where(inchr, 0, -1))
        codes = _comp(_read(buffers, bufi, torch.where(inpay, pidx, coff + x)), rci)
        if maps:
            ref_pos = torch.where(inpay | ~inchr, -1, x)
            eid = torch.where(inpay, pad(torch.arange(len(ed), device=dev), -1).gather(1, ic), -1)
    if strand is not None:
        f = _t(strand, dev, torch.bool)[:, None]
        codes = torch.where(f, _comp(codes).flip(-1), codes)
        if maps:
            ref_pos = torch.where(f, ref_pos.flip(-1), ref_pos)
            eid = torch.where(f, eid.flip(-1), eid)
    return (codes, ref_pos, eid) if maps else codes


# --------------------------------------------------------------------------- payload makers

def pwm_sample(prob, n: int, generator=None):
    """n sequences drawn from a (W, 4) probability matrix (columns A C G T): (n, W) uint8."""
    torch = _torch()
    cdf = torch.cumsum(prob / prob.sum(1, keepdim=True), 1)
    u = torch.rand(n, prob.shape[0], 1, device=prob.device, generator=generator)
    return (u > cdf[None, :, :3]).sum(-1).to(torch.uint8)


def markov_sample(cdf, ctx, n: int, generator=None):
    """n bases per row from a Markov chain of order k. cdf: (E, 4**k, 4) or (4**k, 4) cumulative
    probabilities of the next base given the k bases before it (context index: first base most
    significant, as gsynth's tables). ctx: (E,) context index the chain starts from. Returns
    (E, n) uint8. A loop over the n bases, each step over all rows."""
    torch = _torch()
    E, nctx = len(ctx), cdf.shape[-2]
    cdf = cdf.expand(E, -1, -1)
    rows = torch.arange(E, device=ctx.device)
    u = torch.rand(E, n, device=ctx.device, generator=generator)
    out = torch.empty(E, n, dtype=torch.uint8, device=ctx.device)
    for i in range(n):
        b = (u[:, i, None] > cdf[rows, ctx, :3]).sum(1)
        out[:, i] = b
        ctx = (ctx * 4 + b) % nctx
    return out


def pwm_consensus(prob):
    """The most likely base of each position of a (W, 4) matrix: (W,) uint8."""
    return prob.argmax(1).to(_torch().uint8)


def shuffle_codes(codes, k: int = 1, generator=None):
    """Shuffle each row of (B, W) codes keeping its k-mer counts. Codes of 4 (N, or padding) stay
    at their position; for k >= 2 they also split the row into runs shuffled apart, as in
    ``pymisha.gseq_shuffle``, which does the work for k >= 2 (on the CPU)."""
    torch = _torch()
    B, W = codes.shape
    dev = codes.device
    j = torch.arange(W, device=dev)
    if k == 1:
        isb = codes < 4
        src = torch.argsort(torch.where(isb, torch.rand(B, W, device=dev, generator=generator), 2.0 + j), 1)
        dst = torch.argsort(torch.where(isb, 0, W) + j, 1)
        return torch.zeros_like(codes).scatter_(1, dst, codes.gather(1, src))
    # ponytail: k >= 2 runs pymisha.gseq_shuffle (C++) on the CPU and copies the rows back. A walk
    # batched over rows on the GPU was written and measured 30 to 60 times slower on an L40S
    # (2,000 x 20 bp: 58 ms against 2 ms); its steps are sequential along the sequence.
    from .sequence import gseq_shuffle

    seed = int(torch.randint(0, 2**31 - 1, (1,), device=dev, generator=generator))
    out: Any = gseq_shuffle(decode(codes), k=k, seed=seed)
    return torch.as_tensor(encode(out)[0], device=dev).view(B, W)


# --------------------------------------------------------------------------- public functions

_EDIT_COLUMNS = frozenset(("row", "op", "seq", "k", "seed", "chrom_src", "start_src", "end_src", "strand_src"))


def _edit_frame(row, start, end, **cols) -> pd.DataFrame:
    row, start, end = np.broadcast_arrays(np.asarray(row, dtype=np.int64), np.asarray(start, dtype=np.int64),
                                          np.asarray(end, dtype=np.int64))
    return pd.DataFrame({"row": row.ravel(), "start": start.ravel(), "end": end.ravel(), **cols})


def _edit_spans(fn: str, intervals, row, start, end, need_end: bool = True):
    """The arguments of an edit builder in either form: (intervals, row, start, end).

    With an intervals DataFrame first, the spans are its ``start`` and ``end`` and ``row`` is
    the given one or the position of each interval; the returned intervals are the DataFrame.
    Otherwise the first argument is ``row`` and the returned intervals are None.
    """
    if isinstance(intervals, pd.DataFrame):
        if start is not None or end is not None:
            raise TypeError(f"{fn}: with intervals, the spans are read from them (no start or end); "
                            "give the other arguments (k, seed, row) by keyword")
        missing = [c for c in ("chrom", "start", "end") if c not in intervals.columns]
        if missing:
            raise ValueError(f"{fn}: intervals need the columns chrom, start and end (missing: {', '.join(missing)})")
        clash = [str(c) for c in intervals.columns if c in _EDIT_COLUMNS]
        if clash:
            raise ValueError(f"{fn}: intervals have columns named like columns of an edits table "
                             f"({', '.join(clash)}); rename them")
        n = len(intervals)
        r: np.ndarray
        if row is None:
            r = np.arange(n, dtype=np.int64)
        else:
            r = _checked_int64(row, "row")
            if r.ndim > 1 or (r.ndim == 1 and len(r) != n):
                raise ValueError(f"{fn}: {r.size} rows for {n} intervals")
            r = np.broadcast_to(r, (n,))
        return intervals, r, _checked_int64(intervals["start"], "start"), _checked_int64(intervals["end"], "end")
    if intervals is not None and row is not None:
        raise TypeError(f"{fn}: row was given twice")
    row = intervals if row is None else row
    if row is None or start is None or (need_end and end is None):
        raise TypeError(f"{fn} needs intervals, or row with the positions of the edits")
    return None, _checked_int64(row, "row"), _checked_int64(start, "start"), (
        None if end is None else _checked_int64(end, "end")
    )


def _edit_table(f: pd.DataFrame, intervals: pd.DataFrame | None, by_row: bool) -> pd.DataFrame:
    """The table a builder returns: ``f`` as it is in the row form; for edits made from
    intervals, ``chrom`` in place of ``row`` unless rows were given, and the other columns of
    the intervals after the edit columns."""
    if intervals is None:
        return f
    if not by_row:
        f = f.drop(columns="row")
        f.insert(0, "chrom", intervals["chrom"].astype(str).to_numpy())
    carried = [c for c in intervals.columns if c not in ("chrom", "start", "end")]
    if carried:
        f = pd.concat([f, intervals[carried].reset_index(drop=True)], axis=1)
    return f


def _seq_list(seqs, n: int) -> list[str]:
    out: list[str] = [seqs] * n if isinstance(seqs, str) else list(seqs)
    if len(out) != n:
        raise ValueError(f"{len(out)} sequences for {n} edits")
    return out


def _as_seqs(x):
    """Sequence windows as a list of strings (a bare string is one sequence), or as given when
    they are an array or tensor of codes."""
    if isinstance(x, str):
        return [x]
    if isinstance(x, np.ndarray) and x.dtype.kind in "USO":
        return [str(v) for v in x.tolist()]
    if isinstance(x, np.ndarray) or hasattr(x, "device"):
        if x.ndim != 2:
            raise ValueError("sequence windows given as codes must have shape (n, L)")
        return x
    return list(x)


# The overloads name the arguments as each form documents them. The implementation takes the
# second positional argument of the intervals form (seqs, source) in the place of the row
# form's start, which mypy reports as an implementation that does not match its overloads.

@overload
def gseq_edit_implant(intervals: pd.DataFrame, seqs: Any, *, row: Any = None) -> pd.DataFrame: ...
@overload
def gseq_edit_implant(row: Any, start: Any, seqs: Any) -> pd.DataFrame: ...
def gseq_edit_implant(  # type: ignore[misc]
        intervals: Any = None, start: Any = None, seqs: Any = None, *, row: Any = None) -> pd.DataFrame:
    """Edits that write given sequences over the bases they cover.

    Two forms:

    - ``gseq_edit_implant(intervals, seqs)``: each interval is overwritten by its sequence,
      which must have the interval's length (as in :func:`ggenome_implant`). The result
      addresses the edits by ``chrom``, for ``edits=`` of :func:`gvtrack_create`; with
      ``row=`` it addresses them by output row instead.
    - ``gseq_edit_implant(row, start, seqs)``: each sequence replaces the bases from ``start``
      to ``start + len(sequence)`` of an output row: a substitution for one base, a motif for
      more.

    The window length does not change. Sequences are written on the plus strand: a ``strand``
    column of ``intervals`` is carried to the result and not interpreted. To write a motif in
    the orientation of each site, give ``seqs`` so
    (``np.where(sites.strand == -1, pm.gseq_revcomp(motif), motif)``).

    Parameters
    ----------
    intervals : DataFrame
        The overwritten intervals (``chrom``, ``start``, ``end``), one edit per interval. Their
        other columns are copied to the result; one named like a column of an edits table
        (``row``, ``op``, ``seq``, ``k``, ``seed``, ``chrom_src``, ``start_src``, ``end_src``,
        ``strand_src``) is an error.
    start : int or array-like of int
        Without ``intervals``: the first replaced position, a chromosome coordinate for genome
        windows, an offset for sequences given as strings.
    seqs : str or list of str
        The sequences; one string is used for every edit.
    row : int or array-like of int
        Output row of each edit: the 0-based row of the windows given to
        :func:`gseq_extract_edited`, or of the iterator intervals of a query. In the form
        without ``intervals`` it is the first positional argument; together with ``intervals``
        it can only be given by keyword.

    Returns
    -------
    DataFrame
        One edit per row. From ``intervals``: ``chrom``, ``start``, ``end``, ``op``, ``seq`` and
        the other columns of the intervals; with ``row=``, ``row`` in place of ``chrom``.
        Without ``intervals``: ``row``, ``start``, ``end``, ``op`` and ``seq``. Join edits of
        different kinds with ``pandas.concat``.

    See Also
    --------
    gseq_extract_edited : Applies edits to windows.
    gseq_edit_insert : Inserts sequences instead of overwriting.
    gintervals_repeat : Repeats intervals, for several edited copies of each.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gseq_edit_implant(pm.gintervals(1, [100, 250], [107, 257]), "TGACTCA")
      chrom  start  end   op      seq
    0  chr1    100  107  seq  TGACTCA
    1  chr1    250  257  seq  TGACTCA
    >>> pm.gseq_edit_implant([0, 1], [100, 250], "TGACTCA")
       row  start  end   op      seq
    0    0    100  107  seq  TGACTCA
    1    1    250  257  seq  TGACTCA
    """
    if isinstance(intervals, pd.DataFrame) and seqs is None:
        start, seqs = None, start
    if seqs is None:
        raise TypeError("gseq_edit_implant needs seqs")
    iv, r, start, end = _edit_spans("gseq_edit_implant", intervals, row, start, None, need_end=False)
    r, start = np.broadcast_arrays(np.asarray(r, dtype=np.int64), np.asarray(start, dtype=np.int64))
    seqs = _seq_list(seqs, r.size)
    size = np.fromiter(map(len, seqs), np.int64, len(seqs))
    if iv is not None and (size != end - start).any():
        raise ValueError("gseq_edit_implant: every sequence must have the length of its interval")
    return _edit_table(_edit_frame(r, start, start.ravel() + size, op="seq", seq=seqs), iv, row is not None)


@overload
def gseq_edit_insert(intervals: pd.DataFrame, seqs: Any, *, row: Any = None) -> pd.DataFrame: ...
@overload
def gseq_edit_insert(row: Any, pos: Any, seqs: Any) -> pd.DataFrame: ...
def gseq_edit_insert(  # type: ignore[misc]
        intervals: Any = None, pos: Any = None, seqs: Any = None, *, row: Any = None) -> pd.DataFrame:
    """Edits that insert sequences before a position.

    Two forms:

    - ``gseq_edit_insert(intervals, seqs)``: each sequence is inserted before the ``start`` of
      its interval (the interval's ``end`` is not used). The result addresses the edits by
      ``chrom``, for ``edits=`` of :func:`gvtrack_create`; with ``row=`` it addresses them by
      output row instead.
    - ``gseq_edit_insert(row, pos, seqs)``: each sequence is inserted before ``pos`` of an
      output row.

    The window keeps its length: the sequence on one side of the insertion moves out, which
    side is set by ``anchor`` of :func:`gseq_extract_edited`. Sequences are inserted on the
    plus strand: a ``strand`` column of ``intervals`` is carried and not interpreted.

    Parameters
    ----------
    intervals : DataFrame
        Intervals (``chrom``, ``start``, ``end``), one insertion before the start of each.
        Their other columns are copied to the result; one named like a column of an edits
        table (see :func:`gseq_edit_implant`) is an error.
    pos : int or array-like of int
        Without ``intervals``: the inserted sequence goes before this position.
    seqs : str or list of str
        The sequences; one string is used for every edit.
    row : int or array-like of int
        Output row of each edit. The first positional argument in the form without
        ``intervals``; together with ``intervals`` it can only be given by keyword.

    Returns
    -------
    DataFrame
        One edit per row. From ``intervals``: ``chrom``, ``start``, ``end`` (equal to
        ``start``), ``op``, ``seq`` and the other columns of the intervals; with ``row=``,
        ``row`` in place of ``chrom``. Without ``intervals``: ``row``, ``start``, ``end``,
        ``op`` and ``seq``.

    See Also
    --------
    gseq_extract_edited, gseq_edit_delete

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gseq_edit_insert(pm.gintervals(1, 120, 130), "ACGT")
      chrom  start  end   op   seq
    0  chr1    120  120  seq  ACGT
    >>> pm.gseq_edit_insert(0, 120, "ACGT")
       row  start  end   op   seq
    0    0    120  120  seq  ACGT
    """
    if isinstance(intervals, pd.DataFrame) and seqs is None:
        pos, seqs = None, pos
    if seqs is None:
        raise TypeError("gseq_edit_insert needs seqs")
    iv, r, pos, _ = _edit_spans("gseq_edit_insert", intervals, row, pos, None, need_end=False)
    f = _edit_frame(r, pos, pos, op="seq")
    f["seq"] = _seq_list(seqs, len(f))
    return _edit_table(f, iv, row is not None)


def gseq_edit_delete(intervals: Any = None, start: Any = None, end: Any = None, *, row: Any = None) -> pd.DataFrame:
    """Edits that delete spans of bases.

    Two forms:

    - ``gseq_edit_delete(intervals)``: each interval is deleted. The result addresses the edits
      by ``chrom``, for ``edits=`` of :func:`gvtrack_create`; with ``row=`` it addresses them
      by output row instead.
    - ``gseq_edit_delete(row, start, end)``: the bases from ``start`` to ``end`` of an output
      row are deleted.

    The window keeps its length by taking in sequence at the side that ``anchor`` of
    :func:`gseq_extract_edited` leaves free.

    Parameters
    ----------
    intervals : DataFrame
        The deleted intervals (``chrom``, ``start``, ``end``). Their other columns (``strand``
        included, which is not interpreted) are copied to the result; one named like a column
        of an edits table (see :func:`gseq_edit_implant`) is an error.
    start, end : int or array-like of int
        Without ``intervals``: the deleted span, ``end`` exclusive.
    row : int or array-like of int
        Output row of each edit. The first positional argument in the form without
        ``intervals``; together with ``intervals`` it can only be given by keyword.

    Returns
    -------
    DataFrame
        One edit per row. From ``intervals``: ``chrom``, ``start``, ``end``, ``op``, an empty
        ``seq`` and the other columns of the intervals; with ``row=``, ``row`` in place of
        ``chrom``. Without ``intervals``: ``row``, ``start``, ``end``, ``op`` and ``seq``.

    See Also
    --------
    gseq_extract_edited, gseq_edit_insert

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gseq_edit_delete(pm.gintervals(1, [100, 300], [110, 320]))[["chrom", "start", "end"]]
      chrom  start  end
    0  chr1    100  110
    1  chr1    300  320
    >>> pm.gseq_edit_delete([0, 1], 100, 110)[["row", "start", "end"]]
       row  start  end
    0    0    100  110
    1    1    100  110
    """
    iv, r, start, end = _edit_spans("gseq_edit_delete", intervals, row, start, end)
    return _edit_table(_edit_frame(r, start, end, op="seq", seq=""), iv, row is not None)


@overload
def gseq_edit_transplant(intervals: pd.DataFrame, source: pd.DataFrame, *, row: Any = None) -> pd.DataFrame: ...
@overload
def gseq_edit_transplant(row: Any, start: Any, end: Any, source: pd.DataFrame) -> pd.DataFrame: ...
def gseq_edit_transplant(  # type: ignore[misc]
        intervals: Any = None, start: Any = None, end: Any = None, source: pd.DataFrame | None = None, *,
        row: Any = None) -> pd.DataFrame:
    """Edits that replace a span by a copy of another interval of the genome.

    Two forms:

    - ``gseq_edit_transplant(intervals, source)``: each interval is replaced by its source. The
      result addresses the edits by ``chrom``, for ``edits=`` of :func:`gvtrack_create`; with
      ``row=`` it addresses them by output row instead.
    - ``gseq_edit_transplant(row, start, end, source)``: the bases from ``start`` to ``end`` of
      an output row are replaced.

    The copy comes from the current genome. (:func:`ggenome_transplant` copies the same intervals
    from another genome, into a FASTA.) A source of another length than the span changes the
    length (see ``anchor`` of :func:`gseq_extract_edited`).

    Parameters
    ----------
    intervals : DataFrame
        The replaced intervals (``chrom``, ``start``, ``end``). Their other columns are copied
        to the result (a ``strand`` column too: only the strand of ``source`` is interpreted);
        one named like a column of an edits table (see :func:`gseq_edit_implant`) is an error.
    start, end : int or array-like of int
        Without ``intervals``: the replaced span, ``end`` exclusive.
    source : DataFrame
        Intervals to copy (``chrom``, ``start``, ``end``), one per edit or one for all. With a
        ``strand`` column, -1 or "-" copies the reverse complement.
    row : int or array-like of int
        Output row of each edit. The first positional argument in the form without
        ``intervals``; together with ``intervals`` it can only be given by keyword.

    Returns
    -------
    DataFrame
        One edit per row. From ``intervals``: ``chrom``, ``start``, ``end``, ``op``,
        ``chrom_src``, ``start_src``, ``end_src``, ``strand_src`` and the other columns of the
        intervals; with ``row=``, ``row`` in place of ``chrom``. Without ``intervals``:
        ``row`` and the same edit columns.

    See Also
    --------
    gseq_extract_edited, gseq_edit_revcomp

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> ed = pm.gseq_edit_transplant(pm.gintervals(1, 100, 120), pm.gintervals(2, 5000, 5020))
    >>> ed[["chrom", "start", "end", "chrom_src", "start_src", "end_src"]]
      chrom  start  end chrom_src  start_src  end_src
    0  chr1    100  120      chr2       5000     5020
    >>> ed = pm.gseq_edit_transplant(0, 100, 120, pm.gintervals(2, 5000, 5020))
    >>> ed[["row", "start", "end", "chrom_src", "start_src", "end_src"]]
       row  start  end chrom_src  start_src  end_src
    0    0    100  120      chr2       5000     5020
    """
    from .windows import _minus_strand

    if isinstance(intervals, pd.DataFrame) and source is None:
        start, source = None, start
    if not isinstance(source, pd.DataFrame):
        raise TypeError("gseq_edit_transplant needs source, the intervals to copy")
    iv, r, start, end = _edit_spans("gseq_edit_transplant", intervals, row, start, end)
    f = _edit_frame(r, start, end, op="copy")
    if len(source) not in (1, len(f)):
        raise ValueError(f"{len(source)} source intervals for {len(f)} edits")
    pick = np.zeros(len(f), dtype=np.int64) if len(source) == 1 else np.arange(len(f))
    from ._vt_edits import _whole

    for col in ("start", "end"):
        if not _whole(source[col]).all():
            raise ValueError(f"Transplant source {col} must contain whole numbers in the int64 range")
    f["chrom_src"] = source["chrom"].astype(str).to_numpy()[pick]
    f["start_src"] = source["start"].to_numpy(np.int64)[pick]
    f["end_src"] = source["end"].to_numpy(np.int64)[pick]
    f["strand_src"] = np.where(_minus_strand(source), -1, 1)[pick]
    return _edit_table(f, iv, row is not None)


def gseq_edit_revcomp(intervals: Any = None, start: Any = None, end: Any = None, *, row: Any = None) -> pd.DataFrame:
    """Edits that reverse complement spans of bases in place.

    Two forms:

    - ``gseq_edit_revcomp(intervals)``: each interval is reverse complemented. The result
      addresses the edits by ``chrom``, for ``edits=`` of :func:`gvtrack_create`; with ``row=``
      it addresses them by output row instead.
    - ``gseq_edit_revcomp(row, start, end)``: the bases from ``start`` to ``end`` of an output
      row are reverse complemented.

    Parameters
    ----------
    intervals : DataFrame
        The intervals (``chrom``, ``start``, ``end``). Their other columns (``strand``
        included, which is not interpreted) are copied to the result; one named like a column
        of an edits table (see :func:`gseq_edit_implant`) is an error.
    start, end : int or array-like of int
        Without ``intervals``: the span, ``end`` exclusive.
    row : int or array-like of int
        Output row of each edit. The first positional argument in the form without
        ``intervals``; together with ``intervals`` it can only be given by keyword.

    Returns
    -------
    DataFrame
        One edit per row. From ``intervals``: ``chrom``, ``start``, ``end``, ``op`` and the
        other columns of the intervals; with ``row=``, ``row`` in place of ``chrom``. Without
        ``intervals``: ``row``, ``start``, ``end`` and ``op``.

    See Also
    --------
    gseq_extract_edited, gseq_edit_transplant

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gseq_edit_revcomp(pm.gintervals(1, 100, 120))
      chrom  start  end       op
    0  chr1    100  120  revcomp
    >>> pm.gseq_edit_revcomp(0, 100, 120)
       row  start  end       op
    0    0    100  120  revcomp
    """
    iv, r, start, end = _edit_spans("gseq_edit_revcomp", intervals, row, start, end)
    return _edit_table(_edit_frame(r, start, end, op="revcomp"), iv, row is not None)


def gseq_edit_shuffle(intervals: Any = None, start: Any = None, end: Any = None, k: int = 2,
                      seed: int | None = None, *, row: Any = None) -> pd.DataFrame:
    """Edits that shuffle spans of bases keeping their k-mer counts.

    Two forms:

    - ``gseq_edit_shuffle(intervals, k=2, seed=None)``: each interval is shuffled. The result
      addresses the edits by ``chrom``, for ``edits=`` of :func:`gvtrack_create`; with ``row=``
      it addresses them by output row instead.
    - ``gseq_edit_shuffle(row, start, end, k=2, seed=None)``: the bases from ``start`` to
      ``end`` of an output row are shuffled.

    ``k=1`` permutes the bases (base counts kept); ``k=2`` keeps the dinucleotide counts, as
    :func:`gseq_shuffle` does (which draws the ``k >= 2`` shuffles). N stays at its position.
    The shuffle is drawn when the edit is applied.

    Parameters
    ----------
    intervals : DataFrame
        The shuffled intervals (``chrom``, ``start``, ``end``), inside their chromosomes. Their
        other columns (``strand`` included, which is not interpreted) are copied to the result;
        one named like a column of an edits table (see :func:`gseq_edit_implant`) is an error.
    start, end : int or array-like of int
        Without ``intervals``: the span, ``end`` exclusive. It must lie inside the chromosome.
    k : int
        Length of the k-mers whose counts are kept. By keyword together with ``intervals``.
    seed : int, optional
        Seed of the draws. Edits made by one call share it; the same seed, edits and windows
        give the same sequences on one device type.
    row : int or array-like of int
        Output row of each edit. The first positional argument in the form without
        ``intervals``; together with ``intervals`` it can only be given by keyword.

    Returns
    -------
    DataFrame
        One edit per row. From ``intervals``: ``chrom``, ``start``, ``end``, ``op``, ``k``,
        ``seed`` and the other columns of the intervals; with ``row=``, ``row`` in place of
        ``chrom``. Without ``intervals``: ``row``, ``start``, ``end``, ``op``, ``k`` and
        ``seed``.

    See Also
    --------
    gseq_extract_edited, gseq_shuffle
    gintervals_repeat : Repeats intervals, for several shuffled copies of each.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gseq_edit_shuffle(pm.gintervals(1, [100, 300], [120, 320]), k=2, seed=60427)
      chrom  start  end       op  k   seed
    0  chr1    100  120  shuffle  2  60427
    1  chr1    300  320  shuffle  2  60427
    >>> pm.gseq_edit_shuffle([0, 1], 100, 120, k=2, seed=60427)
       row  start  end       op  k   seed
    0    0    100  120  shuffle  2  60427
    1    1    100  120  shuffle  2  60427
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    if seed is not None and int(seed) < 0:
        raise ValueError("seed must not be negative")
    iv, r, start, end = _edit_spans("gseq_edit_shuffle", intervals, row, start, end)
    f = _edit_frame(r, start, end, op="shuffle", k=int(k), seed=-1 if seed is None else int(seed))
    return _edit_table(f, iv, row is not None)


def gseq_edit_ism(intervals, start: Any = None, end: Any = None, *, mask: pd.DataFrame | None = None) -> pd.DataFrame:
    """Edits for saturation mutagenesis: every substitution of every base of a region.

    For each window, the three other bases at each position from ``start`` to ``end``, each on
    an output row of its own. A position holding N gets A, C and G.

    Parameters
    ----------
    intervals : DataFrame, str, list of str or ndarray
        The windows: intervals (``chrom``, ``start``, ``end``), or sequences as strings (one
        string is one sequence) or as ``(n, L)`` codes.
    start, end : int or array-like of int, optional
        The mutated region as offsets from each window's start, ``end`` exclusive, the same
        length for every window. Default: the whole window.
    mask : DataFrame, optional
        Intervals of the genome whose bases count as N, as for :func:`gseq_extract_edited`
        (positions there get A, C and G). Only for windows given as intervals.

    Returns
    -------
    DataFrame
        One substitution per row, as :func:`gseq_edit_implant` makes them (``row``, ``start``,
        ``end``, ``op``, ``seq``), plus ``window``: the 0-based row of ``intervals`` that the
        output row is a copy of. Give ``intervals.iloc[edits["window"]]`` to
        :func:`gseq_extract_edited`.

    See Also
    --------
    gseq_extract_edited, gseq_edit_implant

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> iv = pm.gintervals(1, [1000, 3000], [1100, 3100])
    >>> ed = pm.gseq_edit_ism(iv, 40, 60)
    >>> len(ed), ed["window"].value_counts().tolist()
    (120, [60, 60])
    >>> ed.head(3)[["row", "start", "seq", "window"]]
       row  start seq  window
    0    0   1040   A       0
    1    1   1040   C       0
    2    2   1040   G       0
    """
    from .sequence import gseq_extract
    from .windows import _in_mask

    is_df = isinstance(intervals, pd.DataFrame)
    if mask is not None and not is_df:
        raise ValueError("mask needs windows given as intervals of the genome")
    codes = None
    if not is_df:
        intervals = _as_seqs(intervals)
        if not isinstance(intervals, list):
            codes = np.asarray(intervals.cpu() if hasattr(intervals, "cpu") else intervals)
            if codes.dtype.kind not in "iu":
                raise ValueError("sequences given as codes must be integers (A=0, C=1, G=2, T=3, other 4)")
            intervals = [""] * len(codes)
    n = len(intervals)
    w0 = _checked_int64(intervals["start"], "start") if is_df else np.zeros(n, dtype=np.int64)
    if is_df:
        width = _checked_int64(intervals["end"], "end") - w0
    elif codes is not None:
        width = np.full(n, codes.shape[1], dtype=np.int64)
    else:
        width = np.fromiter(map(len, intervals), np.int64, n)
    a = np.broadcast_to(_checked_int64(0 if start is None else start, "start"), (n,))
    b = np.broadcast_to(_checked_int64(width if end is None else end, "end"), (n,))
    m = int((b - a)[0]) if n else 0
    if n and (((b - a) != m).any() or m <= 0 or (a < 0).any() or (b > width).any()):
        raise ValueError("start and end must give a region of one positive length inside every window")
    if codes is not None:
        ref = codes[np.arange(n)[:, None], a[:, None] + np.arange(m)].astype(np.int64)
        ref[(ref < 0) | (ref > 3)] = 4
    else:
        if is_df:
            sub = pd.DataFrame({"chrom": intervals["chrom"].to_numpy(), "start": w0 + a, "end": w0 + b})
            strs = gseq_extract(sub)
        else:
            strs = [s[i:j] for s, i, j in zip(intervals, a, b, strict=True)]
        ref = encode(strs)[0].reshape(n, m).astype(np.int64)
        if mask is not None and n:
            p = (w0 + a)[:, None] + np.arange(m)
            ref[_in_mask(mask, intervals["chrom"].to_numpy(), p)] = 4
    i = np.arange(3)
    alt = (i + (i >= ref[:, :, None])).reshape(-1)                    # (n, m, 3): the bases that are not ref
    pos = np.repeat((w0 + a)[:, None] + np.arange(m), 3, axis=1).reshape(-1)
    f = _edit_frame(np.arange(alt.size), pos, pos + 1, op="seq", seq=np.array(list("ACGT"))[alt])
    f["window"] = np.repeat(np.arange(n), 3 * m)
    return f


def gseq_pwm_sample(pssm, n: int = 1, seed: int | None = None) -> list[str]:
    """Draw sequences from a position weight matrix.

    Each base is drawn independently from its position's row of the matrix. The sequences can
    be given to :func:`gseq_edit_implant` or :func:`gseq_edit_insert`.

    Parameters
    ----------
    pssm : ndarray or DataFrame
        Shape ``(w, 4)``, columns A, C, G, T (a DataFrame needs those column names):
        probabilities or non-negative weights, each row is normalized.
    n : int
        Number of sequences.
    seed : int, optional
        Seed of the draws.

    Returns
    -------
    list of str
        ``n`` sequences of length ``w``.

    See Also
    --------
    gseq_edit_implant, gseq_pwm

    Examples
    --------
    >>> import numpy as np
    >>> import pymisha as pm
    >>> pssm = np.array([[0.97, 0.01, 0.01, 0.01], [0.01, 0.97, 0.01, 0.01], [0.25, 0.25, 0.25, 0.25]])
    >>> pm.gseq_pwm_sample(pssm, 3, seed=60427)
    ['ACG', 'ACG', 'ACA']
    """
    from .sequence import _pssm_wx4

    p = _pssm_wx4(pssm)
    if (p < 0).any() or (p.sum(1) <= 0).any():
        raise ValueError("pssm rows must be non-negative with a positive sum")
    cdf = np.cumsum(p / p.sum(1, keepdims=True), axis=1)
    u = np.random.default_rng(seed).random((int(n), len(p), 1))
    codes = (u > cdf[None, :, :3]).sum(-1)
    return [r.tobytes().decode() for r in _BASES[codes]]


def _edits_from_frame(ed: pd.DataFrame, sq: Seqs, chrom, cid: dict | None, B: int) -> Edits:
    """The Edits table of an edits DataFrame, in its row order."""
    torch = _torch()
    dev = sq.device
    if "row" not in ed.columns and "chrom" in ed.columns:
        raise ValueError("these edits address the genome by 'chrom' and have no 'row' column, but edits "
                         "of windows address each window by its row: give row= to the gseq_edit_* "
                         "functions, the 0-based row of the window of each edit")
    for c in ("row", "start", "end", "op"):
        if c not in ed.columns:
            raise ValueError(f"edits need a '{c}' column (make them with the gseq_edit_* functions)")
    row = _checked_int64(ed["row"], "row")
    if len(row) and (row.min() < 0 or row.max() >= B):
        raise ValueError(f"edit rows must be between 0 and {B - 1}, the rows of the windows")
    op = ed["op"].to_numpy()
    s, e = _checked_int64(ed["start"], "start"), _checked_int64(ed["end"], "end")
    parts, origin = [], []
    for name in pd.unique(op):
        at = np.flatnonzero(op == name)
        r, a, b = row[at], s[at], e[at]
        if name == "seq":
            parts.append(Edits.literal(r, a, ed["seq"].to_numpy()[at].tolist(), end=b, device=dev))
        elif name == "copy":
            if cid is None:
                raise ValueError("transplants need windows given as intervals of the genome")
            c = ed["chrom_src"].to_numpy()[at]
            ci = np.array([cid.get(str(x), -1) for x in c], dtype=np.int64)
            a2 = _checked_int64(ed["start_src"].to_numpy()[at], "start_src")
            b2 = _checked_int64(ed["end_src"].to_numpy()[at], "end_src")
            size = sq.sizes.cpu().numpy()[ci]
            if (ci < 0).any() or (a2 < 0).any() or (b2 > size).any() or (b2 < a2).any():
                raise ValueError("a transplant source is not an interval inside a chromosome of the genome")
            parts.append(Edits.copy(r, a, b, sq.off.cpu().numpy()[ci] + a2, b2 - a2,
                                    ed["strand_src"].to_numpy()[at] == -1, device=dev))
        elif name in ("revcomp", "shuffle"):
            c = chrom[_t(r, dev)]
            if bool(((_t(a, dev) < 0) | (_t(b, dev) > sq.sizes[c])).any()):
                raise ValueError(f"a {name} span is not inside its sequence")
            if name == "revcomp":
                parts.append(Edits.revcomp(sq, c, r, a, b))
                origin.append(at)
                continue
            kk, seed = ed["k"].to_numpy()[at].astype(np.int64), ed["seed"].to_numpy()[at].astype(np.int64)
            for k, sd in sorted(set(zip(kk.tolist(), seed.tolist(), strict=True))):
                g = None if sd < 0 else torch.Generator(device=dev).manual_seed(sd)
                sub = np.flatnonzero((kk == k) & (seed == sd))
                parts.append(Edits.shuffle(sq, c[_t(sub, dev)], r[sub], a[sub], b[sub], k=k, generator=g))
                origin.append(at[sub])
            continue
        else:
            raise ValueError(f"unknown edit op {name!r}")
        origin.append(at)
    # back to the order of the DataFrame: it decides between insertions at one position, and edit_id
    return Edits.cat(parts).take(torch.as_tensor(np.argsort(np.concatenate(origin), kind="stable"), device=dev))


def gseq_extract_edited(intervals, edits: pd.DataFrame | None = None, *, anchor: Any = "left",
                        maps: bool = False, onehot: bool = False, pad: bool = False,
                        mask: pd.DataFrame | None = None, device: Any = None):
    """Return the sequences of windows with edits applied, as a torch tensor on a GPU or the CPU.

    The genome is read into the memory of ``device`` once (the copy that :func:`gextract_torch`
    and ``GpuWindows(seq="uint8")`` keep there) and every call gathers its windows from it,
    applying all edits of the batch at once. Without edits the result is :func:`gseq_extract`
    of the windows, as codes. The first call on a device reads the genome (about half a minute
    for hg38 over NFS).

    Every output row is one window with its own edits; to score several variants of one window,
    repeat it (``intervals.iloc[[0, 0, 0]]``) and give each copy's edits its ``row``. Edits of a
    row must not overlap. An insertion at a position together with an edit that starts there is
    allowed and comes first; insertions at one position are applied in the order of ``edits``.

    All rows have the window's length. When insertions, deletions or transplants change the
    length, ``anchor`` says which position keeps its place: sequence on the other side moves,
    and bases leave or enter at the window's far edge.

    Parameters
    ----------
    intervals : DataFrame, str, list of str, ndarray or tensor
        The windows, one per output row: intervals (``chrom``, ``start``, ``end``) of one
        length inside their chromosomes (or past their ends, with ``pad``), as for
        :func:`gseq_extract`; or sequences that are
        not in the genome, as strings of one length (one string is one sequence) or as
        ``(n, L)`` codes (A=0, C=1, G=2, T=3, other 4). A ``strand`` of -1 or "-" reverse
        complements the row after editing: edit positions and implanted sequences are always
        on the plus strand, as for :func:`ggenome_implant`.
    edits : DataFrame, optional
        Edits made by :func:`gseq_edit_implant`, :func:`gseq_edit_insert`,
        :func:`gseq_edit_delete`, :func:`gseq_edit_transplant`, :func:`gseq_edit_revcomp`,
        :func:`gseq_edit_shuffle` and :func:`gseq_edit_ism`, joined with ``pandas.concat``.
        Positions are chromosome coordinates for interval windows and offsets for sequences.
    anchor : {"left", "right", "center"}, int or array-like of int
        The position that stays in place when the length changes: the window's start, end or
        middle, one position for all rows, or one per row (for example the variant's). The
        names are genomic: on a strand -1 row "left" is the window's ``start``, the right end
        of the output. An edit before the anchor moves the sequence on its left; an insertion
        at the anchor goes to its right. An edit across the anchor counts for its part before
        the anchor, so a deletion over the window's end with ``anchor="right"`` moves the
        sequence by the bases deleted inside the window.
    maps : bool
        Also return ``ref_pos`` and ``edit_id``.
    onehot : bool
        Return a float32 one-hot ``(n, 4, L)`` (channels A, C, G, T; N is all zero) as
        :func:`gseq_onehot`, instead of codes.
    pad : bool
        Allow windows that run past a chromosome end, as ``gseq_onehot(pad=True)``: positions
        outside the chromosome are N (code 4, all zero in the one-hot).
    mask : DataFrame, optional
        Intervals of the genome (``chrom``, ``start``, ``end``) whose bases read as N, for
        example held-out regions a model must not see. It holds for every base taken from the
        genome: the windows, transplant sources and the spans that :func:`gseq_edit_revcomp` and
        :func:`gseq_edit_shuffle` rearrange. Sequences you give (implants, insertions) are not
        masked. Make ISM edits with ``gseq_edit_ism(..., mask=)`` so that the substitutions do
        not reveal the masked bases. Only for windows given as intervals.
    device : str or torch.device, optional
        Default ``"cuda"`` when a GPU is available, otherwise ``"cpu"``.

    Returns
    -------
    tensor, or (tensor, ref_pos, edit_id) with ``maps=True``
        ``(n, L)`` uint8 codes (A=0, C=1, G=2, T=3, other and positions outside the chromosome
        4), or the one-hot. ``ref_pos`` is the reference position of each output base, -1 for
        bases that an edit wrote and outside the chromosome; ``edit_id`` is the edit that
        wrote the base, as its 0-based position in ``edits`` (as ``edits.iloc`` counts, not
        the ``row`` column nor the index), -1 for reference bases. Both are ``(n, L)`` int64.

    Raises
    ------
    ValueError
        Windows of different lengths, on an unknown chromosome or (without ``pad``) not inside
        their chromosome,
        edits of a row that overlap, an edit row outside the windows, an unknown ``anchor``,
        or a transplant source, reverse complement or shuffle span outside its chromosome.

    See Also
    --------
    gseq_extract : The unedited sequences as strings.
    ggenome_implant, ggenome_transplant : The same edits written to a whole-genome FASTA.
    gextract_torch : Track values on the device.

    Examples
    --------
    >>> import pandas as pd
    >>> import pymisha as pm
    >>> import pytest
    >>> torch = pytest.importorskip("torch")
    >>> _ = pm.gdb_init_examples()
    >>> iv = pm.gintervals(1, 1000, 1020)
    >>> pm.gseq_extract(iv)[0].upper()
    'CCTCAGTAATCCGAAAAGCC'
    >>> ed = pd.concat([pm.gseq_edit_implant(1, 1004, "ACGT"), pm.gseq_edit_insert(2, 1004, "ACGT")])
    >>> x = pm.gseq_extract_edited(iv.iloc[[0, 0, 0]], ed, device="cpu")
    >>> ["".join("ACGTN"[c] for c in r) for r in x.tolist()]
    ['CCTCAGTAATCCGAAAAGCC', 'CCTCACGTATCCGAAAAGCC', 'CCTCACGTAGTAATCCGAAA']
    >>> pm.gseq_extract_edited(iv, onehot=True, device="cpu").shape
    torch.Size([1, 4, 20])
    """
    from . import _gpu
    from .windows import _minus_strand

    torch = _torch()
    if isinstance(intervals, pd.DataFrame):
        r = _gpu.resident(device, dtype="float32", cache_dir=None, threads=16)
        r.new_call()
        wnames = list(pd.unique(intervals["chrom"].astype(str)))
        # the chromosomes read: the windows' and the transplant sources', by the database's names
        # and aliases (also those of its chrom_aliases.tsv)
        read = list(wnames)
        if edits is not None and "chrom_src" in edits.columns:
            seen = set(wnames)
            read += [x for x in pd.unique(edits["chrom_src"].dropna().astype(str)) if x not in seen]
        ids = dict(zip(read, r.chrom_ids(read).tolist(), strict=True))
        cid = {**r.cid, **{name: i for name, i in ids.items() if i >= 0}}
        sq = Seqs.genome(r, sorted({i for i in ids.values() if i >= 0}))
        unknown = sorted(x for x in wnames if ids[x] < 0)
        if unknown:
            raise ValueError(f"windows on chromosomes that are not in the genome: {', '.join(unknown[:5])}")
        for col in ("start", "end"):
            _checked_int64(intervals[col], col)
        chrom, start, end = r.intervals(intervals)
        if len(start) and bool(((end - start) != (end - start)[0]).any()):
            raise ValueError("the windows must have one length")
        if bool((end < start).any()):
            raise ValueError("a window has end < start")
        if not pad and bool(((start < 0) | (end > r.sizes[chrom])).any()):
            raise ValueError("a window is not inside its chromosome (pad=True allows it)")
        if mask is not None:
            sq = sq.masked(*_genome_mask(r, mask))
        L = int((end - start)[0]) if len(start) else 0
        strand = torch.as_tensor(_minus_strand(intervals), device=r.device) if "strand" in intervals.columns else None
    else:
        if mask is not None:
            raise ValueError("mask needs windows given as intervals of the genome")
        dev = _gpu._device(device)
        intervals = _as_seqs(intervals)
        if isinstance(intervals, list):
            if len({len(s) for s in intervals}) > 1:
                raise ValueError("the windows must have one length")
            sq = Seqs.of(intervals, dev)
        else:
            sq = Seqs.of(torch.as_tensor(intervals).to(dev))
        cid, strand = None, None
        chrom = torch.arange(len(sq.sizes), device=dev)
        start = torch.zeros_like(chrom)
        L = int(sq.sizes[0]) if len(chrom) else 0
    ed = None
    if edits is not None and len(edits):
        ed = _edits_from_frame(edits, sq, chrom, cid, len(start))
        check_edits(ed)
    out = perturb(sq, chrom, start, L, ed, anchor=anchor, strand=strand, maps=maps)
    if not maps:
        return onehot_codes(out) if onehot else out
    return onehot_codes(out[0]) if onehot else out[0], out[1], out[2]
