# Machine Learning

pymisha turns a misha database into training batches for sequence models: one-hot DNA and track signals over fixed-width windows. It has three parts, each usable alone:

- a chromosome split (`pm.gsplit_chroms`),
- window samplers that return ordinary intervals (`pm.gsample_tiles`, `pm.gsample_random`, `pm.gsample_matched`),
- in the submodule `pymisha.ml`, a batch-level dataset over [`gextract_windows`](../api/data-operations.md) (`WindowDataset`) and a PyTorch loader for it (`torch_loader`).

None of it needs torch or jax. `torch_loader` imports torch when it is called; everything else returns numpy arrays and DataFrames.

```python
import pymisha as pm
from pymisha import ml

pm.gdb_init("/path/to/hg38")
```

## A complete example

```python
# 1. Hold out whole chromosomes
split = pm.gsplit_chroms(val=["chr8", "chr10"], test=["chr9", "chr18"])

# 2. Windows: peaks plus GC-matched background, on the training chromosomes
peaks = pm.gintervals_load("atac_peaks")
peaks = peaks[peaks["chrom"].isin(split.train)]
mid = (peaks["start"] + peaks["end"]) // 2
peaks_2kb = peaks.assign(start=mid - 1024, end=mid + 1024)     # one width for all
neg = pm.gsample_matched(peaks_2kb, n_per=1, chroms=split.train, exclude="ENCODE.blacklist")

# 3. Targets: tracks or virtual tracks, in 32 bp bins
pm.gvtrack_create("atac_sum", "atac.es", func="sum")

ds = ml.WindowDataset(
    {"peak": peaks_2kb, "neg": neg},
    tracks={"atac": "atac_sum"},
    width=2048, binsize=32,
    batch_size=64, shuffle=True, split=split,
)
ds.spec.to_json("run/data_spec.json")          # tracks, widths, bin size, split, pymisha version

# 4. Train
loader = ml.torch_loader(ds, num_workers=4)
for epoch in range(10):
    ds.set_epoch(epoch)                        # a new order of the windows
    for x, y, meta in loader:                  # x (64, 4, 2048) uint8, y (64, 1, 64) float32
        ...
```

`gsample_matched` needs windows of equal width, hence `peaks_2kb`.

## Splits

`gsplit_chroms` holds out whole chromosomes, so that no validation or test window shares sequence with a training window.

```python
split = pm.gsplit_chroms(val=["chr8", "chr10"], test=["chr9", "chr18"])
split.train, split.val, split.test             # tuples of chromosome names
split = pm.gsplit_chroms(folds=8)              # 8 folds of about equal total length
split = pm.gsplit_chroms(folds=8, val=3, test=4)   # other folds held out, for cross-validation
pm.ChromSplit.from_dict(split.to_dict())       # save and restore with the model
```

With `folds`, the chromosomes are assigned largest first, each to the fold with the smallest total length so far; fold 0 is the test set and fold 1 the validation set unless `val` and `test` name other folds. The seed orders chromosomes of equal length and numbers the folds.

By default only the main chromosomes take part. A chromosome is left out when its name contains an underscore (`chr1_KI270706v1_random`, `chrUn_GL000195v1`, `chr6_GL000250v2_alt`, `chr1_KN196472v1_fix`), starts with `Un` after an optional `chr`, or is the mitochondrion (`chrM`, `M`, `chrMT`, `MT`). The samplers follow the same rule when no chromosomes are given. Pass `chroms=[...]` to choose them yourself.

## Samplers

Each sampler returns a DataFrame of intervals (`chrom`, `start`, `end`), so its result can be filtered, concatenated or saved like any other intervals.

| Function | Windows |
|---|---|
| `gsample_tiles(width, stride=None, chroms=None, exclude=None, max_n_frac=None)` | Every chromosome tiled from 0 in steps of `stride` (default `width`); whole windows only. |
| `gsample_random(n, width, chroms=None, exclude=None, seed=60427)` | `n` windows drawn uniformly with `gintervals_random`. |
| `gsample_matched(intervals, n_per=1, match="gc", bins=20, chroms=None, exclude=None, seed=60427)` | `n_per` background windows per input window, of the same width, not overlapping the input, with the same distribution of G+C fraction. |

`exclude` takes intervals or the name of an intervals set (assembly gaps, a blacklist): a window that overlaps it is not returned. `max_n_frac` drops tiles in which more than that fraction of the bases is N; the sequence of every tile is read for it.

`gsample_matched` cuts the G+C fraction of the input into `bins` quantile bins, draws uniform candidates ten times the number still needed, and lets every bin take candidates until it holds `n_per` times its number of input windows. The two distributions then agree bin by bin.

Cost on hg38 (sequence in the page cache; a first read from a file server is several times slower):

SAMPLER_TABLE

## WindowDataset

One item of the dataset is one batch: `ds[i]` returns `(x, y, meta)`.

- `x`: one-hot sequence, `(B, 4, width)` uint8, channels A, C, G, T.
- `y`: signals, `(B, T, signal_width // binsize)` float32, or None without tracks.
- `meta`: a DataFrame with one row per window: `chrom`, `start`, `end` of the sequence window, `signal_start`, `signal_end`, the other columns of the input, `index` (row of the input) and `set` (for a dict of inputs).

The arrays equal those of `pm.gextract_windows` called on the windows in `meta`, and are C-contiguous, so `torch.from_numpy` takes them without a copy. The dataset is a plain object with `__len__` and `__getitem__`: loop over it, pass it to `torch_loader`, or wrap it for another framework.

What the dataset does, and why:

- **Batches, not single windows.** A `gextract_windows` call costs about 7 ms plus about 0.3 ms for every track and chromosome it touches, whatever the number of windows. The dataset extracts `prefetch` batches in one call (by default about 512 windows and at most 64 MB of sequence) and serves the next indexes from memory.
- **Windows on the bin grid.** The window is centred on its interval as in `gextract_windows`; with tracks, the centre is then moved left by less than `binsize`, so that the signal window starts at a multiple of `binsize`. The sequence window moves with it. Bins on the grid are read several times faster, and they are the bins of a track made with that bin size. A window that is already on the grid is not moved. `meta` and `ds.intervals` hold the windows that are read.
- **Sorted reads.** Within a call the windows are read sorted by chromosome and put back in batch order.
- **No inner multitasking.** The extraction runs with `CONFIG['multitasking']` off, which is faster for calls of this size and needed inside worker processes. The setting is restored afterwards.
- **Reproducible order.** With `shuffle=True` the order of the windows is a function of `(seed, epoch)`; call `ds.set_epoch(e)` before each pass. Batch `i` is the same whichever process computes it.

Windows that run past a chromosome end are left out when the dataset is made and listed in `ds.dropped`.

`ds.spec` is a dict with the tracks, widths, bin size, batch settings, the split and the pymisha version; `ds.spec.to_json(path)` writes it. Save it with the model. Virtual tracks are recorded by name only: keep the code that creates them.

There is no augmentation in the dataset: no random reverse complement, no random shift or crop, no variants. Apply them to the batch in the training loop. (Rows with strand -1 are reverse complemented, as in `gextract_windows`.)

## PyTorch

```python
loader = ml.torch_loader(ds, num_workers=4, pin_memory=True)
for epoch in range(n_epochs):
    ds.set_epoch(epoch)
    for x, y, meta in loader:
        x = x.float().cuda(non_blocking=True)
        ...
```

`torch_loader` returns a `DataLoader` with `batch_size=None` (the dataset already returns batches); `x` and `y` arrive as tensors and `meta` as the DataFrame. The workers are forked, so they inherit the open database and the virtual tracks, and each turns `CONFIG['multitasking']` and the progress bar off. Before the loader is made, one window of every track is read in the parent process.

- The batches do not depend on `num_workers`, but their order does: with workers, the batches of one extraction call stay in one worker, so they arrive as 0, 8, 16, 24, 1, 9, ... (4 workers, `prefetch=8`). Use `num_workers=0` where the plain order matters, or sort by `meta`.
- Do not pass `persistent_workers=True`: workers are forked at the start of each pass and would otherwise keep the epoch they started with.
- Open the database (`gdb_init`) and create virtual tracks before making the loader.

Without torch, a fork pool does the same; reading a batch turns multitasking off by itself:

```python
import multiprocessing as mp

def batch(i):
    return ds[i]

with mp.get_context("fork").Pool(8) as pool:
    for x, y, meta in pool.imap(batch, range(len(ds)), chunksize=ds.prefetch):
        ...
```

## Throughput

Measured on hg38 over NFS, 2 kb windows, 5 Dense tracks, 32 bp bins, batch 64, files in the page cache (`dev/benchmarks/bench_ml_hg38.py`):

THROUGHPUT_TABLE

Two things decide the first epoch:

- The first read of a track in a process scans its chromosome files (0.1 to 0.6 s per track, seconds when the file server has not seen the track lately). `torch_loader` does it once in the parent.
- Track and sequence files that are not in the page cache are read at the speed of the file server: about 20 ms per window and track on the lab's NFS, i.e. tens of windows per second per process. More workers help, and after a few thousand random windows per track the files are cached. For a large run, read the files once beforehand (`cat <groot>/tracks/<track>.track/chr* > /dev/null`), or train from a local copy made with `pm.gdb_subset`.

## Genome-wide targets on disk

For models trained on tiles of the whole genome with many tracks (Borzoi-style), extracting every batch from the tracks repeats work in every epoch. `pm.gextract_to_npy(tracks, binsize, path)` writes the binned values once, one memory-mappable `(n_bins, n_tracks)` `.npy` file per chromosome plus a `metadata.json`. `WindowDataset` does not read such a cache yet: slice the arrays for `y` by `meta["signal_start"] // binsize` and take `x` from `pm.gseq_onehot(meta)`.
