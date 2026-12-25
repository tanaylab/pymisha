"""PWM, k-mer, masked-base and Potts scores of DNA sequences with torch, on a GPU or on the CPU.

Sequences are integer codes (A=0, C=1, G=2, T=3, anything else 4), one row per sequence. Two
users share the kernels:

- ``gseq_pwm``, ``gseq_kmer`` and ``gseq_potts`` given an ``(n, L)`` tensor of codes (or
  ``device=``): the rules of those functions on the decoded strings, and their arithmetic (double
  for gseq_pwm and gseq_potts).
- ``gextract_torch`` and ``gextract(device=)`` for the sequence virtual tracks: the rules of
  PWMScorer, KmerCounter, MaskedBpCounter and PottsScorer in src/. A PWM window score is the float
  sum of its terms in the order the C++ adds them (the PSSM logs taken with the C library's
  logf), and a Potts window score the double sum of PottsModel::score_codes() (its blocked or
  naive kernel, as the C++ picks for the model and for its reverse-complement twin), so
  pwm.count, pwm.max.pos, potts.max.pos and the one-strand potts.max and potts.count match
  gextract in the tests. pwm, pwm.max and the bidirectional union of the Potts scores (exp and
  log, which torch rounds differently from the C library in the last bit) and potts (log-sum-exp
  in another order) agree within float rounding.

An extended potts.max on adjacent 1 bp bins reads the overlapping windows as one slice of
genome per block, including the W-1 bases beyond the last anchor. max_edits=1 considers the
original bases and every single substitution, combining both orientations for the same edit.
Every window of a row is anchored at its first base on either strand. torch is imported on first
use.
"""
from __future__ import annotations

import functools
import sys
from typing import Any

import numpy as np

from ._gpu import _CODE_LUT, _torch

NAN = float("nan")
INF = float("inf")

PWM_FUNCS = {"pwm", "pwm.max", "pwm.max.pos", "pwm.count"}
KMER_FUNCS = {"kmer.count", "kmer.frac"}
MASKED_FUNCS = {"masked.count", "masked.frac"}
POTTS_FUNCS = {"potts", "potts.max", "potts.max.pos", "potts.count"}
FUNCS = PWM_FUNCS | KMER_FUNCS | MASKED_FUNCS | POTTS_FUNCS
# vtrack keys read for each family (besides src, func, params, shifts and filter); a key with a
# value that is not here raises NotImplementedError
KEYS = {
    "pwm": {"pssm", "bidirect", "extend", "prior", "strand", "score_thresh", "spat_factor", "spat_bin",
            "spat_min", "spat_max"},
    "kmer": {"kmer", "extend", "strand"},
    "masked": set(),
    "potts": {"e", "J", "pairs", "intercept", "bidirect", "extend", "strand", "score_thresh", "width",
              "pair_strength", "attr", "link", "max_edits"},
}
_LOWER_BLOCK = 512   # bases per block of the lowercase prefix counts
# masked.* intervals per block: r.chunk // _MASKED_ROW_CELLS. _lower_before takes about 1.75 KB
# per interval, about what 16 cells of a pwm block take
_MASKED_ROW_CELLS = 16


def family(func: str) -> str:
    return func.split(".")[0]


def is_tensor(x: Any) -> bool:
    """x is a torch tensor (torch is not imported to tell)."""
    t = sys.modules.get("torch")
    return t is not None and bool(t.is_tensor(x))


# --------------------------------------------------------------------------- inputs

def as_codes(seqs: Any, device: Any = None):
    return _as_codes(seqs, device, compact=False)


def _as_codes(seqs, device, *, compact):
    """(codes, lens): an (n, L) tensor of codes on the device, N (4) past each row's
    length, and the length of each row (-1 for a None or NaN string). seqs: an (n, L) tensor or
    array of codes, or strings (one string is one sequence)."""
    from ._gpu import _device

    torch = _torch()
    if is_tensor(seqs) or (isinstance(seqs, np.ndarray) and seqs.dtype.kind in "iu"):
        x = torch.as_tensor(seqs)
        if device is not None:
            x = x.to(_device(device))
        if x.ndim != 2:
            raise ValueError("sequences given as codes must be an (n, L) array")
        if x.dtype.is_floating_point or x.dtype == torch.bool:
            raise ValueError("sequences given as codes must be integers (A=0, C=1, G=2, T=3, other 4)")
        if compact and x.dtype == torch.uint8:
            # K-mer matching only compares codes, never uses them as indices.
            x = x.clamp(max=4)
        else:
            x = x.long()
            x = torch.where((x < 0) | (x > 3), 4, x)
        return x, torch.full((x.shape[0],), x.shape[1], dtype=torch.int64, device=x.device)
    from ._shared import _seq_bytes

    dev = _device(device)
    if isinstance(seqs, str):
        seqs = [seqs]
    # one code per byte, as the CPU functions read a string (UTF-8 bytes past U+00FF)
    seqs = [_seq_bytes(s) if isinstance(s, str) else s for s in seqs]
    lens = np.array([len(s) if isinstance(s, str) else -1 for s in seqs], dtype=np.int64)
    L = max(int(lens.max(initial=0)), 0)
    out = np.full((len(seqs), L), 4, dtype=np.uint8)
    for i, s in enumerate(seqs):
        if isinstance(s, str) and s:
            out[i, :len(s)] = _CODE_LUT[np.frombuffer(s.encode("latin-1", "replace"), dtype=np.uint8)]
    codes = torch.as_tensor(out, device=dev)
    return (codes if compact else codes.long()), torch.as_tensor(lens, device=dev)


def check_strings(seqs: Any, chars: str, what: str) -> None:
    """Refuse strings holding a character outside ``chars`` (case ignored): the codes keep only
    A, C, G, T and N, so the CPU function would treat such a character differently."""
    if is_tensor(seqs) or (isinstance(seqs, np.ndarray) and seqs.dtype.kind in "iu"):
        return
    if isinstance(seqs, str):
        seqs = [seqs]
    allowed = set(chars.upper() + chars.lower())
    for s in seqs:
        if isinstance(s, str) and not set(s) <= allowed:
            bad = sorted(set(s) - allowed)[:5]
            raise NotImplementedError(
                f"{what} on torch reads sequences as A, C, G, T and N codes; the strings hold "
                f"{''.join(bad)!r}, which the CPU function treats differently. Score them on the CPU "
                "(without device=), or replace those characters.")


def _per_seq(x: Any, n: int, default: Any, device):
    torch = _torch()
    if x is None:
        return None if default is None else torch.full((n,), default, dtype=torch.int64, device=device)
    return torch.as_tensor(np.resize(np.asarray(x, dtype=np.int64), n), device=device)


# --------------------------------------------------------------------------- PWM kernels

def _pwm_tables(logp, v4):
    """Per motif column m, the term of each code 0..4: (W, 5) for the forward strand and (W, 5) for
    the complement (codes 0..3 read as 3..0). v4: the term of code 4 per column."""
    torch = _torch()
    tab = torch.cat([logp, v4[:, None]], 1)
    tabc = torch.cat([logp.flip(1), v4[:, None]], 1)
    return tab, tabc


def pwm_windows(codes, tab, tabc, P: int, fwd: bool = True, rc: bool = False, rc_rev: bool = False):
    """Scores of the windows at anchors 0..P-1 of each row of codes (rows of >= P + W - 1 codes),
    each the sum of its W terms in the order C++ adds them, from 0:

    - fwd: tab[j, x[a + j]] for j = 0..W-1 (DnaPSSM::calc_like);
    - rc: tabc[W - 1 - j, x[a + j]] (calc_like_rc, the reverse complement);
    - rc_rev: tabc[j, x[a + W - 1 - j]] (calc_like over the reverse-complemented sequence: the
      same terms in the opposite order).

    Returns (fwd, rc) with None for a strand not asked; rc and rc_rev both fill the second.
    """
    W = tab.shape[0]
    f = r = None
    for j in range(W):
        x = codes[:, j:j + P]
        if fwd:
            t = tab[j][x]
            f = t if f is None else f + t
        if rc or rc_rev:
            t = tabc[W - 1 - j][x] if rc else tabc[j][codes[:, W - 1 - j:W - 1 - j + P]]
            r = t if r is None else r + t
    return f, r


def lse2(a, b):
    """util.h's log_sum_log of two scores, elementwise, in their dtype: the larger plus
    log(1 + exp(smaller - larger)); -inf when both are."""
    torch = _torch()
    hi, lo = torch.maximum(a, b), torch.minimum(a, b)
    if a.dtype == torch.float32:
        # expf and logf taken as the double function rounded to float (glibc's are within an ulp
        # of that, usually equal), which torch's float32 kernels are not as often
        t = (1 + torch.exp((lo - hi).double()).float()).double()
        add = torch.log(t).float()
    else:
        add = torch.log(1 + torch.exp(lo - hi))
    return torch.where(torch.isinf(lo) & (lo < 0), hi, hi + add)


def _cpp_pssm(pssm: Any, prior: float):
    """The (W, 4) float32 log-probabilities the C++ scorers build (PMVTrack's parse_pssm and
    DnaProbVec): a (W, 4) or (4, W) matrix, each row normalized in float, the prior added and the
    row normalized again."""
    import pandas as pd

    if isinstance(pssm, pd.DataFrame):
        cols = [c for c in "ACGT" if c in pssm.columns]
        p = pssm[cols].to_numpy(np.float64) if len(cols) == 4 else pssm.to_numpy(np.float64)
    else:
        p = np.asarray(pssm, dtype=np.float64)
    if p.ndim != 2 or (p.shape[1] != 4 and p.shape[0] != 4):
        raise ValueError("pwm functions require a numeric pssm matrix (shape Lx4)")
    if p.shape[1] != 4:
        p = p.T
    q = p.astype(np.float32)

    def norm(v):
        s = ((v[:, 0] + v[:, 1]) + v[:, 2]) + v[:, 3]
        return v / s[:, None]

    q = norm(q)
    if prior > 0:
        q = norm(q + np.float32(prior))
    logf = _c_logf()
    if logf is None:
        with np.errstate(divide="ignore"):
            return np.where(q != 0, np.log(q.astype(np.float64)), -np.inf).astype(np.float32)
    out = np.full(q.shape, -np.inf, dtype=np.float32)
    nz = q != 0
    out[nz] = [logf(float(x)) for x in q[nz]]
    return out


@functools.lru_cache(maxsize=1)
def _c_logf():
    """The C library's logf (what DnaProbVec::normalize calls on a float), or None when it cannot
    be loaded; an ulp from log in double rounded to float on some inputs."""
    import ctypes
    import ctypes.util

    for name in (None, ctypes.util.find_library("m")):
        try:
            f = ctypes.CDLL(name).logf
        except (OSError, AttributeError, TypeError):
            continue
        f.argtypes = [ctypes.c_float]
        f.restype = ctypes.c_float
        return f
    return None


def _py_pssm(pssm: Any, prior: float) -> np.ndarray:
    """The (W, 4) double log-probabilities gseq_pwm's Python paths build."""
    from .sequence import _pssm_wx4

    p = _pssm_wx4(pssm)
    rs = p.sum(axis=1, keepdims=True)
    if np.any(rs <= 0):
        raise ValueError("Each PSSM row must have a positive total weight")
    p = p / rs
    if prior > 0:
        p = p + prior
        p = p / p.sum(axis=1, keepdims=True)
    out: np.ndarray = np.full_like(p, -np.inf)
    out[p > 0] = np.log(p[p > 0])
    return out


# --------------------------------------------------------------------------- Potts kernels

def _potts_model(cfg: dict, device):
    """(e (W, 4), J (npair, 16) flat as PMPottsParams reads it, p1, p2 0-based, blocked tables or
    None) with e and J float64; see _potts_blocked."""
    torch = _torch()
    e = torch.as_tensor(np.ascontiguousarray(np.asarray(cfg["e"], dtype=np.float64)), device=device)
    pairs = cfg.get("pairs")
    if pairs is None or len(np.asarray(pairs)) == 0:
        J = torch.zeros((0, 16), dtype=torch.float64, device=device)
        p1 = p2 = []
    else:
        pr = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        J = torch.as_tensor(np.asarray(cfg["J"], dtype=np.float64).reshape(len(pr), 16), device=device)
        p1, p2 = (pr[:, 0] - 1).tolist(), (pr[:, 1] - 1).tolist()
    return e, J, p1, p2, _potts_blocked(e, J, p1, p2)


def _potts_rc(e, J, p1, p2, _blk=None):
    """The model whose score of a window is the model's score of the window's reverse complement
    (PottsModel::rc()), with its own blocked tables."""
    W = e.shape[0]
    er = e.flip(0).flip(1)
    if not len(p1):
        return er, J, p1, p2, _potts_blocked(er, J, p1, p2)
    # pair (p1, p2) on the reverse complement y (y_i = 3 - x_{W-1-i}) reads x at q1 = W-1-p2 and
    # q2 = W-1-p1: J_rc[a, b] (a at q1, b at q2) = J[3 - b, 3 - a]; flat [a, b] at b * 4 + a
    a = np.arange(16) % 4
    b = np.arange(16) // 4
    src = (3 - a) * 4 + (3 - b)
    Jr = J[:, _torch().as_tensor(src, device=J.device)]
    q1, q2 = [W - 1 - x for x in p2], [W - 1 - x for x in p1]
    return er, Jr, q1, q2, _potts_blocked(er, Jr, q1, q2)


_POTTS_MAX_BLOCKS = 128


def _potts_blocked(e, J, p1, p2):
    """PottsModel::build_blocked_tables: when score_codes() runs the dinucleotide-blocked kernel
    for this model, (block tables (nblocks, 16), first positions of the block pairs with a table,
    of their second blocks, and their tables (npair_blocks, 256)), each entry summed in the C++
    order; None when it runs the naive kernel. A block code is 4 * (first base) + second base."""
    torch = _torch()
    dev = e.device
    e = e.cpu().numpy()
    J = J.cpu().numpy()
    W = e.shape[0]
    nb = (W + 1) // 2
    if nb == 0 or nb > _POTTS_MAX_BLOCKS:
        return None
    jsum = np.zeros((W, W, 16))
    for k, (i, j) in enumerate(zip(p1, p2, strict=True)):
        jsum[i, j] += J[k]
    code = np.arange(16)
    x0, x1 = code >> 2, code & 3
    bt = np.zeros((nb, 16))
    for b in range(nb):
        p0 = 2 * b
        v = e[p0, x0].copy()
        if p0 + 1 < W:
            v = v + e[p0 + 1, x1]
            v = v + jsum[p0, p0 + 1, x1 * 4 + x0]
        bt[b] = v
    linked = np.zeros((nb, nb), dtype=bool)
    for i, j in zip(p1, p2, strict=True):
        if i // 2 != j // 2:
            linked[i // 2, j // 2] = True
    nlinked = int(linked.sum())
    npb = nb * (nb - 1) // 2
    if 5 * nlinked >= 4 * npb:
        linked[np.triu_indices(nb, 1)] = True
        nlinked = npb
    a2 = 2 if nlinked == npb else 3
    if not a2 * nlinked + nb < 2 * (W + len(p1)) + 8:
        return None
    cu, cv = code[:, None], code[None, :]
    xu0, xu1, xv0, xv1 = cu >> 2, cu & 3, cv >> 2, cv & 3
    pu, pv, tabs = [], [], []
    for u in range(nb):
        u1 = 2 * u + 1 if 2 * u + 1 < W else -1
        for v in range(u + 1, nb):
            if not linked[u, v]:
                continue
            v1 = 2 * v + 1 if 2 * v + 1 < W else -1
            t = jsum[2 * u, 2 * v][xv0 * 4 + xu0]
            if v1 >= 0:
                t = t + jsum[2 * u, v1][xv1 * 4 + xu0]
            if u1 >= 0:
                t = t + jsum[u1, 2 * v][xv0 * 4 + xu1]
            if u1 >= 0 and v1 >= 0:
                t = t + jsum[u1, v1][xv1 * 4 + xu1]
            pu.append(2 * u)
            pv.append(2 * v)
            tabs.append(t.reshape(256))
    pt = np.stack(tabs) if tabs else np.zeros((0, 256))
    return torch.as_tensor(bt, device=dev), pu, pv, torch.as_tensor(pt, device=dev)


def potts_windows(codes, model, intercept: float, P: int, flip: bool = False):
    """Potts scores (float64) of the windows at anchors 0..P-1 of each row of codes, codes 4 read
    as A (the caller drops the windows that hold one), each the sum of PottsModel::score_codes():
    the blocked or the naive kernel, as the model's tables say, in the C++ order. flip: score the
    reverse complement of each row (PottsScorer's target on strand -1) and return the scores in
    the row's order."""
    torch = _torch()
    e, J, p1, p2, blk = model
    x = codes.clamp(max=3)
    if flip:
        x = (3 - x).flip(1)
    s = torch.full((codes.shape[0], P), float(intercept), dtype=torch.float64, device=codes.device)
    if blk is None:
        for i in range(e.shape[0]):
            s = s + e[i][x[:, i:i + P]]
        for k, (a, b) in enumerate(zip(p1, p2, strict=True)):
            s = s + J[k][x[:, b:b + P] * 4 + x[:, a:a + P]]
    else:
        bt, pu, pv, pt = blk
        # the code of the block at each position; the last position's second base counts as A,
        # read only by a trailing one-base block, whose tables ignore it
        bc = x * 4 + torch.nn.functional.pad(x[:, 1:], (0, 1))
        for b in range(bt.shape[0]):
            s = s + bt[b][bc[:, 2 * b:2 * b + P]]
        for k, (u, v) in enumerate(zip(pu, pv, strict=True)):
            s = s + pt[k][bc[:, u:u + P] * 16 + bc[:, v:v + P]]
    return s.flip(1) if flip else s


def _bad_windows(codes, W: int, P: int):
    """True for the windows at anchors 0..P-1 that hold a code 4."""
    torch = _torch()
    n4 = torch.nn.functional.pad((codes == 4).int().cumsum(1), (1, 0))
    return (n4[:, W:W + P] - n4[:, :P]) > 0


# --------------------------------------------------------------------------- reductions

# --------------------------------------------------------------------------- virtual tracks

def vtrack(r, cfg: dict, func: str, c, s, e, sub=None):
    """The value of a sequence vtrack over each interval [s, e) of chromosome c, shifts applied
    and cut to the chromosome (s < e; others are NaN), as float64 holding gextract's float.

    Rows of up to r.chunk bases are scored in blocks of rows (r._count_chunks); a longer row is
    scored in pieces of at most r.chunk bases, whose reductions are combined (see _long_row).
    sub: (global position, base code) per row, read in place of the genome's base; the case of
    the genome's base is kept, so masked.* is unchanged."""
    torch = r.torch
    out = torch.full((len(s),), NAN, dtype=torch.float64, device=r.device)
    if len(s) == 0:
        return out
    fam = family(func)
    if fam == "masked":
        return _masked(r, c, s, e, func)
    sc: _PwmVt | _KmerVt | _PottsVt
    if fam == "pwm":
        sc = _PwmVt(r, cfg, func)
    elif fam == "kmer":
        sc = _KmerVt(r, cfg, func)
    else:
        sc = _PottsVt(r, cfg, func)
    W = sc.W
    sq = r.seq(c)
    if (sub is not None and isinstance(sc, _PottsVt) and sc.mode == "max" and sc.extend
            and _potts_substitutions(sc, sq, c, s, e, sub, out)):
        return out
    if (sub is None and isinstance(sc, _PottsVt) and sc.mode == "max" and sc.extend
            and _potts_contiguous(sc, sq, c, s, e, out, r.chunk)):
        return out
    # pwm and potts score the windows of what the CPU reads, which stops at the end of a
    # sequence file shorter than the chromosome; kmer.frac counts the positions of the chromosome
    L = r.sizes[c] if fam == "kmer" else torch.minimum(r.sizes[c], sq["held"][c])
    ext = W - 1 if sc.extend and W > 1 else 0
    E = torch.minimum(e + ext, L)
    T = (E - s).clamp(min=0)
    na = torch.minimum(e - s, T - W + 1).clamp(min=0)          # anchors 0..na-1 (forward offsets)
    lo = torch.zeros_like(na)
    hi = na - 1
    if sc.range is not None:      # pwm spat_min / spat_max: anchors kept
        lo = lo.clamp(min=max(0, sc.range[0]))
        hi = hi.clamp(max=sc.range[1])
    has = (s < e) & (T >= W) & (lo <= hi)
    if fam == "kmer":     # KmerCounter counts 0 where nothing fits, never NaN
        out = torch.where(s < e, 0.0, NAN).to(torch.float64)
    cap = max(int(r.chunk), 2 * W)
    long = has & (cap < T)
    cnt = torch.where(has & ~long, T, 0)
    codes_all, off = sq["codes"], sq["off"]
    for sl, Tc in r._count_chunks(cnt):
        cs, ss, Ts = c[sl], s[sl], T[sl]
        k = torch.arange(Tc, device=r.device)
        idx = off[cs][:, None] + ss[:, None] + k
        codes = torch.where(k < Ts[:, None], codes_all[idx.clamp(max=len(codes_all) - 1)], 4).long()
        if sub is not None:
            codes = torch.where((idx == sub[0][sl, None]) & (k < Ts[:, None]), sub[1][sl, None].long(), codes)
        P = Tc - W + 1
        a = torch.arange(P, device=r.device)
        valid = (a >= lo[sl][:, None]) & (a <= hi[sl][:, None]) & (a < (Ts - W + 1)[:, None])
        v = sc.finish(sc.stats(codes, P, valid, 0), lo[sl], hi[sl])
        out[sl] = torch.where(has[sl], v, out[sl])
    for i in torch.nonzero(long)[:, 0].tolist():
        g = int(off[c[i]]) + int(s[i])
        si = None if sub is None else (int(sub[0][i]), int(sub[1][i]))
        out[i] = _long_row(sc, codes_all, g, int(lo[i]), int(hi[i]), cap - W + 1, si)[0]
    return out


def _long_row(sc, codes_all, g: int, lo: int, hi: int, step: int, sub=None):
    """sc's value of the row whose window at anchor a starts at codes_all[g + a], over anchors
    lo..hi, scored in pieces of at most step anchors: per piece the scorer's stats (log-sum-exp,
    maximum, best value with its position, or count), merged in anchor order."""
    torch = _torch()
    st = None
    for a0 in range(lo, hi + 1, step):
        P = min(step, hi + 1 - a0)
        codes = codes_all[g + a0:g + a0 + P + sc.W - 1].long()[None, :]
        if sub is not None and 0 <= sub[0] - g - a0 < codes.shape[1]:
            codes = codes.clone()
            codes[0, sub[0] - g - a0] = sub[1]
        valid = torch.ones((1, P), dtype=torch.bool, device=codes.device)
        x = sc.stats(codes, P, valid, a0)
        st = x if st is None else sc.merge(st, x)
    one = torch.tensor([lo], device=codes_all.device), torch.tensor([hi], device=codes_all.device)
    return sc.finish(st, *one)


def _merge_pos(a, b, last: bool):
    """(best, pos) of two pieces in anchor order: the first best, or the last with last."""
    torch = _torch()
    take = (b[0] >= a[0]) if last else (b[0] > a[0])
    return tuple(torch.where(take, y, x) for x, y in zip(a, b, strict=True))


class _PwmVt:
    """PWMScorer: pwm, pwm.max, pwm.max.pos and pwm.count, with spatial weights."""

    def __init__(self, r, cfg: dict, func: str):
        torch = r.torch
        dev = r.device

        def get(k, d):
            v = cfg.get(k)
            return d if v is None else v
        self.func = func
        prior = float(get("prior", 0.01))
        logp = torch.as_tensor(_cpp_pssm(cfg["pssm"], prior), device=dev)
        self.W = logp.shape[0]
        self.tab, self.tabc = _pwm_tables(logp, torch.full((self.W,), -INF, dtype=torch.float32, device=dev))
        self.bidirect = bool(get("bidirect", True))
        self.extend = bool(get("extend", True))
        strand = int(get("strand", 0)) if not self.bidirect else 0
        if not self.bidirect and strand not in (1, -1):
            raise NotImplementedError("pwm vtrack strand other than 1 or -1 with bidirect=False")
        self.strand = strand
        self.thresh = float(np.float32(get("score_thresh", 0.0)))
        sf = cfg.get("spat_factor")
        self.spat = None
        if sf is not None and len(np.atleast_1d(sf)):
            f32 = np.asarray(sf, dtype=np.float64).astype(np.float32)
            self.spat = torch.as_tensor(np.log(np.maximum(np.float32(1e-30), f32).astype(np.float64))
                                        .astype(np.float32), device=dev)
            self.spat_bin = max(1, int(get("spat_bin", 1)))
        smin, smax = cfg.get("spat_min"), cfg.get("spat_max")
        self.range: tuple[int, int] | None = None
        if smin is not None or smax is not None:
            self.range = (int(smin) if smin is not None else 0,
                          int(smax) if smax is not None else 2147483647)
        self.range_lo = max(0, self.range[0]) if self.range is not None else 0

    def stats(self, codes, P, valid, a0: int):
        """Per row, over the valid anchors a0..a0+P-1 (codes start at anchor a0): (best, pos) for
        pwm.max.pos, else the count, the maximum or the log-sum-exp (double) of the scores."""
        torch = _torch()
        minus = self.strand == -1
        f, rr = pwm_windows(codes, self.tab, self.tabc, P, fwd=self.bidirect or self.strand == 1,
                            rc=self.bidirect, rc_rev=minus)
        a = torch.arange(a0, a0 + P, device=codes.device)
        sp = None
        if self.spat is not None:
            b = torch.div(a - self.range_lo, self.spat_bin, rounding_mode="floor").clamp(0, len(self.spat) - 1)
            sp = self.spat[b][None, :]
        if self.func == "pwm.max.pos":
            if self.bidirect:
                fs, rs = (f, rr) if sp is None else (f + sp, rr + sp)
                use_r = rs > fs
                v, d = torch.where(use_r, rs, fs), torch.where(use_r, -1.0, 1.0)
            else:
                v = f if f is not None else rr
                v = v if sp is None else v + sp
                d = torch.ones_like(v)
            vv = torch.where(valid, v, -INF)
            # the reverse-complemented target is scanned from the right: there the last best wins
            j = P - 1 - vv.flip(1).argmax(1) if minus else vv.argmax(1)
            best = vv.gather(1, j[:, None])[:, 0]
            pos = (j + a0 + 1).double() * (d.gather(1, j[:, None])[:, 0].double() if self.bidirect else 1.0)
            return best, pos
        u = lse2(f, rr) if self.bidirect else (f if f is not None else rr)
        if sp is not None:
            u = u + sp
        if self.func == "pwm.count":
            return torch.where(valid, u >= self.thresh, False).sum(1)
        if self.func == "pwm.max":
            return torch.where(valid, u, -INF).amax(1)
        return torch.logsumexp(torch.where(valid, u.double(), -INF), 1)

    def merge(self, x, y):
        torch = _torch()
        if self.func == "pwm.max.pos":
            return _merge_pos(x, y, self.strand == -1)
        if self.func == "pwm.count":
            return x + y
        if self.func == "pwm.max":
            return torch.maximum(x, y)
        return torch.logaddexp(x, y)

    def finish(self, st, lo, hi):
        torch = _torch()
        if self.func == "pwm.max.pos":
            best, pos = st
            return torch.where(torch.isfinite(best), pos, NAN)
        if self.func == "pwm":
            return st.float().double()
        return st.double()


class _KmerVt:
    """KmerCounter: kmer.count and kmer.frac."""

    range: tuple[int, int] | None = None

    def __init__(self, r, cfg: dict, func: str):
        torch = _torch()
        km = cfg.get("kmer") or cfg.get("params")
        if not isinstance(km, str) or not km:
            raise ValueError("kmer functions require 'kmer' parameter")
        km = km.upper()
        if set(km) - set("ACGT"):
            raise NotImplementedError("a kmer with characters other than A, C, G and T is not supported on torch")
        self.k = torch.as_tensor(_CODE_LUT[np.frombuffer(km.encode(), np.uint8)].astype(np.int64), device=r.device)
        self.W = len(km)
        self.extend = bool(cfg.get("extend", True) if cfg.get("extend") is not None else True)
        self.strand = int(cfg.get("strand") or 0)
        self.frac = func == "kmer.frac"

    def stats(self, codes, P, valid, a0: int):
        """Hits over the valid anchors of each row."""
        return _count_kmers(codes, self.k, P, self.strand, valid)

    def merge(self, x, y):
        return x + y

    def finish(self, cnt, lo, hi):
        torch = _torch()
        if not self.frac:
            return cnt.float().double()
        pos = (hi - lo + 1).clamp(min=0) * (2 if self.strand == 0 else 1)
        return torch.where(pos > 0, cnt.float() / pos.float(), 0.0).double()


def kmer_hits(codes, km, P: int):
    """1 where the k-mer km (codes) starts at anchors 0..P-1."""
    torch = _torch()
    m = torch.ones((codes.shape[0], P), dtype=torch.bool, device=codes.device)
    for j in range(len(km)):
        m &= codes[:, j:j + P] == km[j]
    return m


def _count_kmers(codes, km, P, strand, valid):
    """Each anchor contributes at most two hits, including palindromes."""
    torch = _torch()
    if strand >= 0:
        hits = kmer_hits(codes, km, P).byte()
        if strand == 0:
            hits.add_(kmer_hits(codes, 3 - km.flip(0), P))
    else:
        hits = kmer_hits(codes, 3 - km.flip(0), P).byte()
    hits.masked_fill_(~valid, 0)
    # Keep the row totals in int64 for merging blocks. Use a narrower accumulator
    # only when even a hit on both strands at every anchor fits.
    dtype = torch.int32 if P < (1 << 30) else torch.int64
    return hits.sum(1, dtype=dtype).long()


class _PottsVt:
    """PottsScorer: potts, potts.max, potts.max.pos and potts.count."""

    range: tuple[int, int] | None = None

    def __init__(self, r, cfg: dict, func: str):
        me = cfg.get("max_edits")
        if me and (func != "potts.max" or me != 1):
            raise NotImplementedError("torch supports max_edits=1 only on potts.max")
        self.model = _potts_model(cfg, r.device)
        self.icpt = float(cfg.get("intercept") or 0.0)
        self.W = self.model[0].shape[0]
        self.bidirect = bool(cfg.get("bidirect", True) if cfg.get("bidirect") is not None else True)
        self.extend = bool(cfg.get("extend", True) if cfg.get("extend") is not None else True)
        self.strand = int(cfg.get("strand") or 1)
        # Strand-locked virtual tracks reverse the input, so only the original model is used.
        self.rc = _potts_rc(*self.model) if self.bidirect else self.model
        self.thresh = float(cfg.get("score_thresh") or 0.0)
        self.edits = None
        if me:
            self.edits = (_delta_tables(self.model), _delta_tables(self.rc) if self.bidirect else None)
        self.mode = {"potts": "lse", "potts.max": "max", "potts.max.pos": "pos", "potts.count": "count"}[func]

    def stats(self, codes, P, valid, a0: int):
        return potts_stats(codes, P, valid, self.model, self.rc, self.icpt, self.bidirect, self.strand,
                           self.mode, self.thresh, vtrack=True, a0=a0, edits=self.edits)

    def merge(self, x, y):
        return potts_merge(x, y, self.mode)

    def finish(self, st, lo, hi):
        return potts_finish(st, self.mode, vtrack=True)


def potts_reduce(codes, P, valid, model, rc, icpt, bidirect, strand, mode, thresh, vtrack):
    """A Potts reduction over the valid anchors of each row: lse, max, pos or count, as
    PottsScorer (vtrack: values as float, pos maximizes the float value) or pm_gseq_potts."""
    st = potts_stats(codes, P, valid, model, rc, icpt, bidirect, strand, mode, thresh, vtrack)
    return potts_finish(st, mode, vtrack)


def _delta_tables(model):
    """Field and incident-pair differences indexed by reference bases, in PottsModel pair order.

    Each lookup returns four values, one per alternative including the reference. For an
    incident pair the row is 4 * other_base + old_base, whichever end is being edited.
    """
    torch = _torch()
    e, J, p1, p2, _ = model
    field = e[:, None, :] - e[:, :, None]
    coupling = J.reshape(-1, 4, 4)     # p2, p1
    both = torch.cat((coupling, coupling.transpose(1, 2)))
    table = (both[:, :, None, :] - both[:, :, :, None]).reshape(-1, 16, 4)
    links: list[list[tuple[int, int]]] = [[] for _ in range(len(e))]
    for k, (i, j) in enumerate(zip(p1, p2, strict=True)):
        links[i].append((j, k))
        links[j].append((i, k + len(p1)))
    return field, table, links


def _site_deltas(x, tables, i):
    field, table, links = tables
    old = x[..., i]
    delta = field[i][old]
    for j, k in links[i]:
        delta += table[k][4 * x[..., j] + old]
    return delta


def potts_deltas(codes, model):
    """(batch, width, 4) energy changes for valid windows in the given model's orientation."""
    x = codes.long()
    torch = _torch()
    field, table, links = tables = _delta_tables(model)
    width = x.shape[-1]
    degree = max(map(len, links))
    # Gather all incident couplings at once on a GPU. Pad unused slots with
    # a zero table. For highly irregular graphs use the sparse order instead.
    if not x.is_cuda or not degree or width * degree > 4 * len(table):
        return torch.stack([_site_deltas(x, tables, i) for i in range(width)], dim=-2)
    index = np.zeros((width, degree, 2), dtype=np.int64)
    index[:, :, 1] = len(table)
    for i, pairs in enumerate(links):
        if pairs:
            index[i, :len(pairs)] = pairs
    other, lookup = torch.as_tensor(index, device=x.device).unbind(-1)
    table = torch.cat((table, table.new_zeros((1, 16, 4))))
    result = field[torch.arange(width, device=x.device), x]
    step = max(1, (1 << 21) // (width * degree))
    for start in range(0, len(x), step):
        part = x[start:start + step]
        key = 4 * part[:, other] + part[:, :, None]
        result[start:start + step] += table[lookup, key].sum(-2)
    return result


def _one_edit(windows, f, r, edits):
    """Best energy per anchor. Keep one site's four deltas live at a time.

    f is the score of the original model on the oriented windows, r its twin's score if
    bidirectional. Invalid and padded windows are masked out by the caller.
    """
    torch = _torch()
    rows, n, width = windows.shape
    result = torch.empty_like(f)
    # Bound alternative scores even for a single very long interval. Keep windows as
    # an overlapping view throughout, so adjacent anchors share their W-1 common bases.
    limit = 1 << 20
    row_step = max(1, limit // n)
    for a in range(0, rows, row_step):
        for b in range(0, n, limit):
            sl = (slice(a, a + row_step), slice(b, b + limit))
            x = windows[sl]
            best = result[sl]
            best.fill_(-INF)
            for i in range(width):
                v = f[sl].unsqueeze(-1) + _site_deltas(x, edits[0], i)
                if r is not None:
                    v = torch.logaddexp(v, r[sl].unsqueeze(-1) + _site_deltas(x, edits[1], i))
                torch.maximum(best, v.amax(-1), out=best)
    return result


def unit_run(r, c, s, e):
    """Recognize a single unit-spaced chromosome run once for all shifted tracks."""
    torch = _torch()
    if not bool(((c == c[0]) & (e == s + 1) &
                 (s == s[0] + torch.arange(len(s), device=s.device))).all()):
        return None
    chrom = int(c[0])
    sq = r.seq([chrom])
    return sq["codes"], int(sq["off"][chrom]), int(sq["held"][chrom]), int(s[0])


def potts_run(r, cfg, run, shift, count):
    """Score a verified run without building per-track index or boundary tensors."""
    # Reuse the compiled tables across pieces of this iterator only.
    key = id(cfg)
    if key not in r._potts_runs:
        r._potts_runs[key] = _PottsVt(r, cfg, "potts.max")
    sc = r._potts_runs[key]
    codes, offset, length, start = run
    start += shift
    out = _torch().full((count,), NAN, dtype=_torch().float64, device=r.device)
    first, stop = max(0, -start), min(count, length - start - sc.W + 1)
    _fill_run(sc, codes, out, first, stop, offset + start + first, r.chunk)
    return out


def _fill_run(sc, sequence, out, a, z, pos, chunk):
    step = max(1, min(1 << 21, chunk - sc.W + 1))
    for i in range(a, z, step):
        n = min(step, z - i)
        p = pos + i - a
        codes = sequence[p:p + n + sc.W - 1].long()[None, :]
        scores, _ = _potts_scores(codes, n, sc.model, sc.rc, sc.icpt, sc.bidirect,
                                  sc.strand, sc.mode, True, sc.edits)
        out[i:i + n] = scores[0].float().masked_fill(_bad_windows(codes, sc.W, n)[0], NAN)


def _potts_substitutions(sc, sq, c, s, e, sub, out):
    """Reuse one energy and all incident-pair deltas per repeated unit window."""
    torch = _torch()
    if sc.bidirect or sc.edits is not None or len(s) < 256 or sc.W > 64:
        return False
    if not bool(((e == s + 1) & (s + sc.W <= sq["held"][c])).all()):
        return False
    starts = sq["off"][c] + s
    unique, inv = torch.unique_consecutive(starts, return_inverse=True)
    if len(unique) * sc.W > len(s) or len(unique) * sc.W > 1 << 22:
        return False
    x = sq["codes"][unique[:, None] + torch.arange(sc.W, device=c.device)].long()
    if bool((x > 3).any()):
        return False  # a substitution can repair an ambiguous window
    site = sub[0] - starts
    alt = sub[1].long()
    if sc.strand == -1:
        x = 3 - x.flip(1)
        site, alt = sc.W - 1 - site, 3 - alt
    base = potts_windows(x, sc.model, sc.icpt, 1)[:, 0]
    delta = potts_deltas(x, sc.model)
    change = delta[inv, site.clamp(0, sc.W - 1), alt]
    inside = (site >= 0) & (site < sc.W)
    value = base[inv] + torch.where(inside, change, 0.)
    # The native scorer rounds a complete double-precision sum to float.
    # Recompute ambiguous rows in that order if arithmetic on differences
    # could cross a float rounding boundary (including severe cancellation).
    fields, pairs = sc.model[:2]
    scale = abs(sc.icpt) + fields.abs().amax(1).sum() + pairs.abs().amax(1).sum()
    tolerance = scale * (8 * np.finfo(np.float64).eps * (1 + sc.W + len(pairs)))
    ambiguous = inside & (((value - tolerance).float() != (value + tolerance).float())
                          | ~torch.isfinite(value) | ~torch.isfinite(tolerance))
    rows = torch.nonzero(ambiguous).flatten()
    if len(rows) * sc.W > 1 << 22:
        return False
    if len(rows):
        edited = x[inv[rows]]
        edited[torch.arange(len(rows), device=c.device), site[rows]] = alt[rows]
        value[rows] = potts_windows(edited, sc.model, sc.icpt, 1)[:, 0]
    out[:] = value.float()
    return True


def _potts_contiguous(sc, sq, c, s, e, out, chunk):
    """Fill unit bins in long runs. Leave clipped and incomplete windows NaN.

    Detect runs after shifting so this also works on explicit, gapped and mixed-chromosome
    iterators. Return False for fragmented inputs better served by the regular batch path.
    """
    torch = _torch()
    if len(s) < 64 or bool(((e - s) > 1).any()):
        return False
    width = sc.W
    valid = (e > s) & (s + width <= sq["held"][c])
    joined = valid[1:] & valid[:-1] & (c[1:] == c[:-1]) & (s[1:] == e[:-1])
    starts = torch.nonzero(valid & ~torch.nn.functional.pad(joined, (1, 0))).flatten()
    if len(starts) * 64 > len(s):
        return False
    ends = torch.nonzero(valid & ~torch.nn.functional.pad(joined, (0, 1))).flatten() + 1
    offsets = sq["off"][c[starts]] + s[starts]
    for a, z, pos in torch.stack((starts, ends, offsets), dim=1).tolist():
        _fill_run(sc, sq["codes"], out, a, z, pos, chunk)
    return True


def _potts_scores(codes, P, model, rc, icpt, bidirect, strand, mode, vtrack, edits):
    """Per-anchor score and optional strand before masking and reduction."""
    torch = _torch()
    use_f = bidirect or strand != -1
    use_r = bidirect or strand == -1
    flip = vtrack and strand == -1
    # on the reverse-complemented target the twin scores the forward strand, and the model the reverse
    mf, mr = (rc, model) if flip else (model, rc)
    f = potts_windows(codes, mf, icpt, P, flip) if use_f else None
    r = potts_windows(codes, mr, icpt, P, flip) if use_r else None
    if edits is not None:
        x = codes.clamp(max=3)
        if flip:
            # Reverse the target once, rather than reversing every overlapping window.
            x = 3 - x.flip(1)
            f, r = r.flip(1), f.flip(1) if bidirect else None
        windows = x.unfold(1, model[0].shape[0], 1)
        best = _one_edit(windows, f, r, edits)
        return (best.flip(1) if flip else best), None
    d = None
    if f is not None and r is not None:
        if mode == "pos":
            take_r = r > f
            u, d = torch.where(take_r, r, f), torch.where(take_r, -1.0, 1.0)
        else:
            u = torch.where(f > r, f + torch.log(1 + torch.exp(r - f)), r + torch.log(1 + torch.exp(f - r)))
    elif f is not None:
        u = f
    else:
        u = r
        if mode == "pos":
            d = torch.full_like(u, -1.0)
    return u, d


def potts_stats(codes, P, valid, model, rc, icpt, bidirect, strand, mode, thresh, vtrack, a0: int = 0, edits=None):
    """(value, any scorable window) per row over the valid anchors a0..a0+P-1: the log-sum-exp,
    maximum or count of the scores, or for pos (best value, signed 1-based position). On a vtrack
    with strand -1 the C++ scores the reverse-complemented target: the windows are summed so."""
    torch = _torch()
    ok = valid & ~_bad_windows(codes, model[0].shape[0], P)
    u, d = _potts_scores(codes, P, model, rc, icpt, bidirect, strand, mode, vtrack, edits)
    anyok = ok.any(1)
    if mode == "count":
        return torch.where(ok, u >= thresh, False).sum(1), anyok
    if mode == "lse":
        return torch.logsumexp(torch.where(ok, u, -INF), 1), anyok
    if mode == "max":
        return torch.where(ok, u, -INF).amax(1), anyok
    uv = torch.where(ok, u.float() if vtrack else u, -INF)
    j = uv.argmax(1)
    pos = (j + a0 + 1).double()
    if bidirect and d is not None:
        pos = pos * d.gather(1, j[:, None])[:, 0]
    return (uv.gather(1, j[:, None])[:, 0], pos), anyok


def potts_merge(x, y, mode: str):
    """potts_stats of two pieces of a row, in anchor order."""
    torch = _torch()
    (vx, ax), (vy, ay) = x, y
    if mode == "count":
        v = vx + vy
    elif mode == "lse":
        v = torch.logaddexp(vx, vy)
    elif mode == "max":
        v = torch.maximum(vx, vy)
    else:
        # the first best: a piece with no scorable window never wins
        take = ay & (~ax | (vy[0] > vx[0]))
        v = tuple(torch.where(take, b, a) for a, b in zip(vx, vy, strict=True))
    return v, ax | ay


def potts_finish(st, mode: str, vtrack: bool):
    torch = _torch()
    v, anyok = st
    if mode == "count":
        return v.double()
    if mode == "pos":
        v = v[1]
    elif vtrack:
        v = v.float().double()
    return torch.where(anyok, v, NAN)


# --------------------------------------------------------------------------- masked bases

def _lower(r, chroms=None):
    """Lowercase (masked) bases of the genome held by Resident r: bits (one per base, packed) and
    the number of lowercase bases before each block of _LOWER_BLOCK bases. Read from the files of
    r.seq(chroms) (which drops them when the genome is read again)."""
    from . import _gpu

    r.seq(chroms)
    st = r._seq_state
    got = getattr(r, "_gpu_seq_lower", None)
    if got is not None and got["key"] == st.key:
        return got

    torch = r.torch

    def build():
        blobs = _gpu._genome_blobs(st, r.names, r.threads)
        low = np.concatenate([(b >= 97) & (b <= 122) for b in blobs]) if blobs else np.zeros(0, bool)
        n = len(low)
        nb = -(-n // _LOWER_BLOCK)
        pad = np.zeros(nb * _LOWER_BLOCK, dtype=bool)
        pad[:n] = low
        cum = np.concatenate([[0], np.cumsum(pad.reshape(nb, _LOWER_BLOCK).sum(1))]).astype(np.int64)
        bits = np.concatenate([np.packbits(pad, bitorder="little"), np.zeros(_LOWER_BLOCK // 8 + 1, np.uint8)])
        return {"bits": bits, "cum": cum}

    a = _gpu._cached(r.cache_dir, lambda: "lower" + st.key, build)
    pc = torch.as_tensor(np.array([bin(i).count("1") for i in range(256)], dtype=np.int64), device=r.device)
    got = {"bits": torch.from_numpy(np.ascontiguousarray(a["bits"])).to(r.device),
           "cum": torch.from_numpy(np.ascontiguousarray(a["cum"])).to(r.device), "pc": pc,
           "key": st.key}
    r._gpu_seq_lower = got
    return got


def _lower_before(lw, g):
    """Lowercase bases in [0, g) of the flat genome, for each g."""
    torch = _torch()
    B = _LOWER_BLOCK
    blk = torch.div(g, B, rounding_mode="floor")
    b0 = blk * (B // 8)
    gb = torch.div(g, 8, rounding_mode="floor")
    k = torch.arange(B // 8, device=g.device)
    idx = b0[:, None] + k
    full = torch.where(idx < gb[:, None], lw["pc"][lw["bits"][idx].long()], 0).sum(1)
    part = lw["bits"][gb].long() & ((1 << (g % 8)) - 1)
    return lw["cum"][blk] + full + lw["pc"][part]


def _masked(r, c, s, e, func):
    """MaskedBpCounter: lowercase bases in [s, e), or their fraction of e - s."""
    torch = r.torch
    lw = _lower(r, c)
    sq = r.seq(c)
    off, held = sq["off"], sq["held"]
    out = torch.empty(len(s), dtype=torch.float64, device=s.device)
    for sl in r._chunks(len(s), _MASKED_ROW_CELLS):
        cs, ss, es = c[sl], s[sl], e[sl]
        g0, g1 = off[cs] + ss, off[cs] + torch.maximum(es, ss)
        n = _lower_before(lw, g1) - _lower_before(lw, g0)
        # the fraction is of the bases read: a sequence file shorter than the chromosome gives
        # those before its end, none from its end on (0), as MaskedBpCounter reads them
        h = held[cs]
        got = torch.minimum(es, h) - ss
        v = n.float() if func == "masked.count" else torch.where(got > 0, n.float() / got.clamp(min=1).float(), 0.0)
        out[sl] = torch.where(ss < es, v.double(), NAN)
    return out


# --------------------------------------------------------------------------- gseq_* on tensors

def _row_bounds(lens, W, start_pos, end_pos, ext):
    """gseq_pwm / gseq_kmer's window starts of each row (0-based, inclusive): start_min, start_max
    and whether the ROI exists (start_pos <= end_pos after clipping, W <= length)."""
    torch = _torch()
    rs = start_pos.clamp(min=1) if start_pos is not None else torch.ones_like(lens)
    re = torch.minimum(end_pos, lens) if end_pos is not None else lens
    end_lim = torch.minimum(lens - 1, re - 1 + ext)
    return rs - 1, end_lim - W + 1, rs, (rs <= re) & (lens >= W)


def gseq_pwm(seqs, pssm, mode, bidirect, strand, score_thresh, start_pos, end_pos, extend,
             spat_factor, spat_bin, spat_min, spat_max, return_strand, neutral_chars,
             neutral_chars_policy, prior, device):
    """gseq_pwm on codes (arguments checked by the caller)."""
    torch = _torch()
    codes, lens = as_codes(seqs, device)
    dev = codes.device
    n, Lmax = codes.shape
    if mode == "scores":
        return _gseq_pwm_scores(codes, lens, pssm, bidirect, strand, start_pos, end_pos, extend, prior)
    logp = _py_pssm(pssm, prior)
    W = logp.shape[0]
    neutral = neutral_chars is not None and any(
        isinstance(ch, str) and ch.upper() == "N" for ch in neutral_chars)
    if not neutral:
        v4 = np.full(W, -np.inf)
    elif neutral_chars_policy == "average":
        v4 = logp.mean(axis=1)
    elif neutral_chars_policy == "log_quarter":
        v4 = np.full(W, np.log(0.25))
    else:
        v4 = np.full(W, np.nan)
    tab, tabc = _pwm_tables(torch.as_tensor(logp, device=dev), torch.as_tensor(v4, device=dev))
    ext = (W - 1 if extend else 0) if isinstance(extend, bool) else int(extend)
    sp = _per_seq(start_pos, n, None, dev)
    ep = _per_seq(end_pos, n, None, dev)
    smin_, smax_, rs, roi = _row_bounds(lens, W, sp, ep, ext)
    origin = rs
    if spat_min is not None:
        smin_ = torch.maximum(smin_, rs + spat_min - 2)
        origin = rs + spat_min - 1
    if spat_max is not None:
        smax_ = torch.minimum(smax_, rs + spat_max - 1 - W)
    has = roi & (smax_ >= smin_) & (lens >= 0)
    nanv = torch.full((n,), NAN, dtype=torch.float64, device=dev)
    P = Lmax - W + 1
    if P <= 0 or not bool(has.any()):
        return (nanv, torch.zeros(n, dtype=torch.int64, device=dev)) if (mode == "pos" and return_strand) else nanv
    scan_f = bidirect or strand == 1
    scan_r = bidirect or strand == -1
    f, r = pwm_windows(codes, tab, tabc, P, fwd=scan_f, rc=scan_r)
    a = torch.arange(P, device=dev)
    valid = has[:, None] & (a >= smin_[:, None]) & (a <= smax_[:, None])
    na_seq = torch.zeros(n, dtype=torch.bool, device=dev)
    for x in (f, r):
        if x is not None:
            na_seq |= (torch.isnan(x) & valid).any(1)
    if spat_factor is not None:
        sl = torch.as_tensor(np.log(np.maximum(np.asarray(spat_factor, dtype=float), 1e-30)), device=dev)
        b = torch.div(a[None, :] + 1 - origin[:, None], max(1, int(spat_bin)), rounding_mode="floor")
        spv = sl[b.clamp(0, len(sl) - 1)]
        f = None if f is None else torch.where(f > -INF, f + spv, f)
        r = None if r is None else torch.where(r > -INF, r + spv, r)
    bad = ~has | na_seq
    if mode == "pos":
        fv = torch.where(valid, f, -INF) if f is not None else torch.full((n, P), -INF, dtype=torch.float64, device=dev)
        rv = torch.where(valid, r, -INF) if r is not None else torch.full((n, P), -INF, dtype=torch.float64, device=dev)
        both = torch.stack([fv, rv], 2).reshape(n, 2 * P)
        j = both.argmax(1)
        best = both.gather(1, j[:, None])[:, 0]
        pos = torch.where(bad | ~torch.isfinite(best), NAN, (torch.div(j, 2, rounding_mode="floor") + 1).double())
        if return_strand:
            st = torch.where(torch.isnan(pos), 0, torch.where(j % 2 == 0, 1, -1))
            return pos, st
        return pos
    u = lse2(f, r) if (f is not None and r is not None) else (f if f is not None else r)
    if mode == "count":
        v = torch.where(valid, u >= float(score_thresh), False).sum(1).double()
    elif mode == "max":
        v = torch.where(valid, u, -INF).amax(1)
    else:
        v = torch.logsumexp(torch.where(valid, u, -INF), 1)
    return torch.where(bad, NAN, v)


def _gseq_pwm_scores(codes, lens, pssm, bidirect, strand, start_pos, end_pos, extend, prior):
    """gseq_pwm(mode="scores") on codes: an (n, L) float32 tensor, NaN where no window is
    anchored, the C++ float terms of the pwm vtrack at iterator 1."""
    from .sequence import _pssm_wx4

    torch = _torch()
    dev = codes.device
    n, Lmax = codes.shape
    logp = torch.as_tensor(_cpp_pssm(_pssm_wx4(pssm), float(prior)), device=dev)
    W = logp.shape[0]
    tab, tabc = _pwm_tables(logp, torch.full((W,), -INF, dtype=torch.float32, device=dev))
    e = (W - 1 if extend else 0) if isinstance(extend, bool) else int(extend)
    sp = _per_seq(start_pos, n, None, dev)
    ep = _per_seq(end_pos, n, None, dev)
    lo = (sp.clamp(min=1) - 1) if sp is not None else torch.zeros_like(lens)
    roi_end = torch.minimum(lens, ep) if ep is not None else lens
    stop = torch.minimum(roi_end + e, lens)            # the part scored is [lo, stop)
    out = torch.full((n, Lmax), NAN, dtype=torch.float32, device=dev)
    P = Lmax - W + 1
    if P <= 0:
        return out
    minus = not bidirect and strand == -1
    f, r = pwm_windows(codes, tab, tabc, P, fwd=not minus, rc=bidirect, rc_rev=minus)
    v = lse2(f, r) if bidirect else (r if minus else f)
    a = torch.arange(P, device=dev)
    ok = (lo[:, None] < roi_end[:, None]) & (a >= lo[:, None]) & (a + W <= stop[:, None]) & (lens[:, None] >= 0)
    out[:, :P] = torch.where(ok, v, NAN)
    return out


def gseq_kmer(seqs, kmer, mode, strand, start_pos, end_pos, extend_val, device):
    """gseq_kmer on codes (arguments checked by the caller)."""
    torch = _torch()
    codes, lens = _as_codes(seqs, device, compact=True)
    dev = codes.device
    n, Lmax = codes.shape
    km = torch.as_tensor(_CODE_LUT[np.frombuffer(kmer.encode(), np.uint8)].astype(np.int64), device=dev)
    w = len(kmer)
    sp = _per_seq(start_pos, n, 1, dev)
    ep = lens.clone() if end_pos is None else _per_seq(end_pos, n, None, dev)
    lo, hi, _, roi = _row_bounds(lens, w, sp, ep, int(extend_val))
    has = roi & (hi >= lo)
    out = torch.where(lens < 0, NAN, 0.0).to(torch.float64)
    P = Lmax - w + 1
    if P <= 0 or not bool(has.any()):
        return out
    a = torch.arange(P, device=dev)
    valid = has[:, None] & (a >= lo[:, None]) & (a <= hi[:, None])
    cnt = _count_kmers(codes, km, P, strand, valid).double()
    if mode == "frac":
        cnt = cnt / ((hi - lo + 1).clamp(min=1) * (2 if strand == 0 else 1)).double()
    return torch.where(has, cnt, out)


def gseq_potts(seqs, params: dict, mode: str, device):
    """gseq_potts on codes (params as _potts_params builds them)."""
    torch = _torch()
    codes, lens = as_codes(seqs, device)
    dev = codes.device
    n, Lmax = codes.shape
    model = _potts_model(params, dev)
    W = model[0].shape[0]
    out = torch.full((n,), NAN, dtype=torch.float64, device=dev)
    P = Lmax - W + 1
    if P <= 0:
        return out
    a = torch.arange(P, device=dev)
    valid = (a[None, :] <= (lens - W)[:, None])
    v = potts_reduce(codes, P, valid, model, _potts_rc(*model), float(params.get("intercept") or 0.0),
                     bool(params["bidirect"]), int(params["strand"]), mode, float(params["score_thresh"]),
                     vtrack=False)
    return torch.where(lens >= W, v, out)
