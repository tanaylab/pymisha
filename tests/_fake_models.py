"""Fake sequence models for the model virtual track tests."""
import numpy as np


class GcModel:
    """Head ``gc``: the number of G/C (codes 1 and 2) in the bin's own ``bin_size`` input bases,
    the bases under output bin ``b`` starting at ``(seq_len - bins*bin_size)//2 + b*bin_size``.
    Head ``idx``: the output bin index. ``calls`` counts ``score`` calls, ``windows`` the
    windows scored."""

    def __init__(self, seq_len, bins, bin_size, heads=("gc", "idx"), stride=None):
        self.seq_len = seq_len
        self.bins = bins
        self.bin_size = bin_size
        self.track_names = list(heads)
        if stride is not None:
            self.stride = stride
        self.calls = 0
        self.windows = 0

    def score(self, codes):
        codes = np.asarray(codes)
        assert codes.dtype == np.int8 and codes.ndim == 2 and codes.shape[1] == self.seq_len
        n = codes.shape[0]
        self.calls += 1
        self.windows += n
        off = (self.seq_len - self.bins * self.bin_size) // 2
        core = codes[:, off:off + self.bins * self.bin_size].reshape(n, self.bins, self.bin_size)
        per_head = {
            "gc": ((core == 1) | (core == 2)).sum(axis=2).astype(np.float64),
            "idx": np.broadcast_to(np.arange(self.bins, dtype=np.float64), (n, self.bins)),
        }
        return np.stack([per_head[h] for h in self.track_names], axis=2)
