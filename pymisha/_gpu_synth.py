"""gsynth_sample(device=...): the Markov chain of a gsynth model sampled with torch.

The rules are those of the C++ sampler (src/PMGsynth.cpp, pm_gsynth_sample): a base is drawn
from the CDF of the bin of the position k bases to its left and of the k bases before it; the
first k bases of an interval, a base after an N within k bases, and a base without a bin are
drawn from the model's marginal base distribution (uniformly when it has none); mask_copy
positions take the reference base and, with preserve_n, N (or n) stays N while the other
non-ACGT codes are sampled.
All rows advance together, one position per step. The draws come from torch's generator, so
they differ from those of the C++ sampler.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# positions (rows x length) sampled at once
_CHUNK = 1 << 26


def _position_bins(bin_indices, iter_starts, iter_ends, iter_ivids, starts: np.ndarray, L: int) -> np.ndarray:
    """(R, L) flat bin of every position of each interval (row r starts at starts[r]), -1 where
    no iterator interval of the row covers it or its bin is invalid."""
    R = len(starts)
    o = np.lexsort((iter_starts, iter_ivids))
    iv = iter_ivids[o].astype(np.int64)
    ks = iv * L + (iter_starts[o] - starts[iv])
    ke = iv * L + (iter_ends[o] - starts[iv])
    b = bin_indices[o]
    key = np.arange(R * L, dtype=np.int64)
    i = np.searchsorted(ks, key, side="right") - 1
    ok = (i >= 0) & (key < ke[np.maximum(i, 0)])
    return np.where(ok, b[np.maximum(i, 0)], -1).astype(np.int32).reshape(R, L)


def _walk(cdf, bins, copy, ref, u, k: int):
    """The chain over the rows, position by position. cdf (B * 4**k + 1, 4) float32, its last row
    uniform; bins (L, E) flat bin of the position k bases to the left (-1: none); copy (L, E)
    bool; ref (L, E) uint8; u (L, E) uniforms. Returns (L, E) uint8 codes."""
    import torch

    L, E = bins.shape
    nctx = 4 ** k
    uniform = len(cdf) - 1
    dev = bins.device
    out = torch.empty(L, E, dtype=torch.uint8, device=dev)
    ctx = torch.zeros(E, dtype=torch.int64, device=dev)
    run = torch.zeros(E, dtype=torch.int64, device=dev)    # valid bases ending at the last one
    for j in range(L):
        bj = bins[j]
        c = cdf[torch.where((run >= k) & (bj >= 0), bj * nctx + ctx, uniform)]
        b = (u[j, :, None] >= c[:, :3]).sum(1)
        if copy is not None:
            b = torch.where(copy[j], ref[j].long(), b)
        out[j] = b
        run = torch.where(b < 4, run + 1, 0)
        ctx = (ctx * 4 + b.clamp(max=3)) % nctx
    return out


def sample(cdf_list: list[np.ndarray], k: int, bin_data: tuple, intervals: pd.DataFrame, mask_copy,
           preserve_n: bool, n_samples: int, seed: int | None, device: Any,
           fallback_cdf: np.ndarray | None = None):
    """(len(intervals) * n_samples, L) uint8 codes: each interval's samples one after the other.
    *intervals* are of one length L, inside their chromosomes; *bin_data* is _extract_bin_data's
    (bin_indices, iter_starts, iter_ends, iter_ivids) over them."""
    from ._gpu import _device, _torch
    from ._gpu_edit import encode
    from .intervals import _normalize_chroms
    from .sequence import gseq_extract
    from .windows import _in_mask

    torch = _torch()
    dev = _device(device)
    R = len(intervals)
    L = int(intervals["end"].iloc[0] - intervals["start"].iloc[0]) if R else 0
    if R == 0 or L == 0:
        return torch.empty(R * n_samples, L, dtype=torch.uint8, device=dev)
    starts = intervals["start"].to_numpy(np.int64)
    bin_indices, iter_starts, iter_ends, iter_ivids = bin_data
    bins = _position_bins(bin_indices, iter_starts, iter_ends, iter_ivids, starts, L)
    # the bin of a base is that of the position k to its left
    bins = np.concatenate([np.full((R, min(k, L)), -1, np.int32), bins[:, :max(L - k, 0)]], axis=1)
    bins[(bins < 0) | (bins >= len(cdf_list))] = -1

    copy = ref = None
    if mask_copy is not None or preserve_n:
        seqs = gseq_extract(intervals[["chrom", "start", "end"]])
        ref = encode(seqs)[0].reshape(R, L)
        copy = np.zeros((R, L), dtype=bool)
        if preserve_n:   # N or n only: other codes (R, Y, ...) are sampled
            raw = np.frombuffer("".join(seqs).encode(), dtype=np.uint8).reshape(R, L)
            copy |= (raw == ord("N")) | (raw == ord("n"))
        if mask_copy is not None and len(mask_copy):
            pos = starts[:, None] + np.arange(L)
            names = np.array(_normalize_chroms(intervals["chrom"].astype(str).tolist()), dtype=object)
            mc = mask_copy.assign(chrom=_normalize_chroms(mask_copy["chrom"].astype(str).tolist()))
            copy |= _in_mask(mc, names, pos)

    if seed is None:
        seed = int(np.random.randint(0, 2**31 - 1))
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    # the last row: the draw of a base without a context or a bin, from the model's marginal
    # distribution where it has one, else uniform
    last = [0.25, 0.5, 0.75, 1.0] if fallback_cdf is None else list(np.asarray(fallback_cdf, dtype=float))
    cdf = np.concatenate([np.stack(cdf_list).reshape(-1, 4), [last]])
    cdf = torch.as_tensor(cdf.astype(np.float32), device=dev)
    # positions along the first axis: a step reads one contiguous row
    bins_t = torch.as_tensor(np.ascontiguousarray(bins.T), device=dev)
    copy_t = None if copy is None else torch.as_tensor(np.ascontiguousarray(copy.T), device=dev)
    ref_t = None if ref is None else torch.as_tensor(np.ascontiguousarray(ref.T), device=dev)

    step = max(1, _CHUNK // (L * n_samples))
    parts = []
    for a in range(0, R, step):
        rows = torch.arange(a, min(R, a + step), device=dev).repeat_interleave(n_samples)
        u = torch.rand(L, len(rows), generator=gen, device=dev)
        parts.append(_walk(cdf, bins_t[:, rows], None if copy_t is None else copy_t[:, rows],
                           None if ref_t is None else ref_t[:, rows], u, k))
    return torch.cat(parts, 1).T.contiguous()

