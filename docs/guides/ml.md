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

Without the augmentation options below, the arrays equal those of `pm.gextract_windows` called on the windows in `meta`. They are C-contiguous, so `torch.from_numpy` takes them without a copy. The dataset is a plain object with `__len__` and `__getitem__`: loop over it, pass it to `torch_loader`, or wrap it for another framework.

What the dataset does, and why:

- **Batches, not single windows.** A `gextract_windows` call costs about 7 ms plus about 0.3 ms for every track and chromosome it touches, whatever the number of windows. The dataset extracts `prefetch` batches in one call (by default about 512 windows and at most 64 MB of sequence) and serves the next indexes from memory.
- **Windows on the bin grid.** The window is centred on its interval as in `gextract_windows`; with tracks, the centre is then moved left by less than `binsize`, so that the signal window starts at a multiple of `binsize`. The sequence window moves with it. Bins on the grid are read several times faster, and they are the bins of a track made with that bin size. A window that is already on the grid is not moved. `meta` and `ds.intervals` hold the windows that are read.
- **Sorted reads.** Within a call the windows are read sorted by chromosome and put back in batch order.
- **No inner multitasking.** The extraction runs with `CONFIG['multitasking']` off, which is faster for calls of this size and needed inside worker processes. The setting is restored afterwards.
- **Reproducible order.** With `shuffle=True` the order of the windows is a function of `(seed, epoch)`; call `ds.set_epoch(e)` before each pass. Batch `i` is the same whichever process computes it.

Windows that run past a chromosome end are left out when the dataset is made and listed in `ds.dropped`, unless `pad=True`, which keeps them with all-zero bases and NaN signal bins outside the chromosome.

`ds.spec` is a dict with the tracks, widths, bin size, batch settings, the split and the pymisha version; `ds.spec.to_json(path)` writes it. Save it with the model. Virtual tracks are recorded by name only: keep the code that creates them.

Augmentation is drawn again each epoch from `(seed, epoch)` and is the same in every worker process. `samples_per_region=n` draws `n` random crops of each region, with the signal on the bin grid inside the region. `shift_max=s` shifts the sequence alone by up to `s` bases either way; the signal stays in place. `reverse_complement=True` flips each window with probability one half and reverses the bins of each track; paired plus and minus tracks are not swapped. `meta` gives the windows actually read. Variants are not applied. Rows with strand -1 are reverse complemented, as in `gextract_windows`.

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

| windows/s | 0 workers | 1 | 4 | 16 |
|---|---|---|---|---|
| `torch_loader`, tensors in the parent | 6,064 | 5,178 | 13,424 | 25,670 |
| `gextract_windows`, 64 windows a call | | 1,306 | 4,423 | 11,659 |
| `gextract_windows`, 512 windows a call | | 7,430 | 21,693 | 64,759 |

The node was shared (load average 22 to 61 during the run), so the numbers vary by tens of percent.

Two things decide the first epoch:

- The first read of a track in a process scans its chromosome files (0.1 to 0.6 s per track, seconds when the file server has not seen the track lately). `torch_loader` does it once in the parent.
- Track and sequence files that are not in the page cache are read at the speed of the file server: about 20 ms per window and track on the lab's NFS, i.e. tens of windows per second per process. More workers help, and after a few thousand random windows per track the files are cached. For a large run, read the files once beforehand (`cat <groot>/tracks/<track>.track/chr* > /dev/null`), or train from a local copy made with `pm.gdb_subset`.

## Genome-wide targets on disk

For models trained on tiles of the whole genome with many tracks (Borzoi-style), extracting every batch from the tracks repeats work in every epoch. `pm.gextract_to_npy(tracks, binsize, path)` writes the binned values once, one memory-mappable `(n_bins, n_tracks)` `.npy` file per chromosome plus a `metadata.json`. `WindowDataset` does not read such a cache yet: slice the arrays for `y` by `meta["signal_start"] // binsize` and take `x` from `pm.gseq_onehot(meta)`.

## Values on a GPU

With torch installed, `pm.gextract_torch` computes track expressions with torch on a GPU (or the CPU) and returns tensors; `pm.gextract(..., device="cuda")` returns the usual DataFrame. A track is read into the device's memory at its first use and kept there, so later calls over any intervals are a gather:

```python
v = pm.gextract_torch(["vt", "np.log2(1 + atac)"], intervals, iterator=32, device="cuda")
v["vt"], v["chrom"], v["start"], v["intervalID"]      # tensors, in gextract's row order
df = pm.gextract("vt", intervals, iterator=32, device="cuda")
```

Dense, Sparse and Array tracks are supported, with the vtrack functions avg, sum, min, max, nearest, stddev, quantile, exists, size, first, last, lse, sample, weighted.sum, the positions max.pos.\*, min.pos.\*, first.pos.\*, last.pos.\* and sample.pos.\*, global.percentile (and .min, .max) on Dense tracks, array slices (`gvtrack_array_slice`), the intervals-source functions distance, distance.center, distance.edge, coverage and neighbor.count, and the sequence functions pwm, pwm.max, pwm.max.pos, pwm.count (with `spat_factor`, `spat_bin`, `spat_min`, `spat_max`), kmer.count, kmer.frac, masked.count, masked.frac, potts, potts.max, potts.max.pos and potts.count, with shifts and filters (no filters on the sequence functions); anything else (2D tracks, an intervals source with a value column, the pwm edit-distance functions) raises `NotImplementedError`. `gextract(device=)` also writes `file=` and `intervals_set_out=` and joins with `intervals_join=`, as without `device`.

For a single-substitution screen, register a second `potts.max` track with
`max_edits=1` to get the best score within one edit, including the unedited
sequence. Use `pm.gextract_variants(score, candidates, iterator=1, device="cuda")`
to score individual substitutions. PyMisha pairs variants with intervals
and assembles the result on the CPU. Torch scores the substituted rows.
Model and user-function vtracks require native variant evaluation.

`gextract`, `gscreen`, `gextract_torch` and `gextract_variants` accept numeric
expressions such as `plogis(ifelse(signal > 0, signal, 0))`.
A missing operand in the comparison gives a missing result. Use a numeric test
or a single comparison. `plogis` takes one argument. `pmax` and `pmin` propagate
missing values by default and accept `na.rm=TRUE` to skip them. These aliases
use array broadcasting and do not implement R vector recycling.


A track is loaded on the device whole (all chromosomes, whatever the scope) and stays there between calls: a 1 bp Dense track of hg38 takes 12 GB in float32. When a new track does not fit, the tracks kept from earlier calls are dropped first; `pm.gpu_clear()` frees them all.

The other functions that evaluate track expressions take the same `device=` and return what they return on the CPU, with the values computed and reduced on the device: `gscreen`, `gsummary`, `gquantiles`, `gdist`, `gcor`, `glookup`, `gpartition`, `gtrack_create` (the track is written as usual), `gextract_matrix` and `gextract_windows` (the signals). The iterator is evaluated a piece of about 16M intervals at a time, so a genome-wide call at a small bin size fits in device memory:

```python
pm.gsummary("np.log2(1 + atac)", iterator=32, device="cuda")
pm.gquantiles("vt", [0.5, 0.99], iterator=32, device="cuda")      # exact, all the values on the device
pm.gscreen("atac > 5", device="cuda")
pm.gtrack_create("atac_log", "log2 of atac", "np.log2(1 + atac)", iterator=32, device="cuda")
```

What differs from the CPU: gsummary's Sum, Mean and Std dev and gcor's statistics are summed in another order, so they agree within float64 rounding; gquantiles and gcor's "spearman" are exact, where the CPU estimates them from a sample beyond `CONFIG['max_data_size']` values. For that the values are held and sorted on the device: measured with torch on the CPU, the peak is about 32 bytes per value for gquantiles (about 750 million values on a 24 GB card, less the tracks held there) and about 40 bytes per pair for gcor. Otherwise `CONFIG['max_data_size']` limits results as on the CPU (the rows of gextract, gscreen and glookup, the bins of gdist, the pairs of gcor's "spearman.exact"). `band` raises; `vars` may hold only numbers (numpy scalars and 0-d arrays keep their numpy type), and variables of the caller are not read (gpartition, gcor, glookup and gtrack_create, which have no `vars`, cannot use them on the device). Expressions can use `START` and `END`, not `CHROM`. An expression whose result numpy computes in uint64, long double or complex raises `NotImplementedError`, as does anything whose value on the CPU depends on how the iterator intervals are split into chunks: the builtin `min` or `max` of a track value, a numpy function outside the element-wise ones or a ufunc method (`np.sum`, `np.add.reduce`) given a track value (also inside a list, tuple or dict), an index into a track value (but `x[...]`, `x[:]`), a track value as an index, `in` a track value, and the truth value of a track value of one row (in `if`, `and`, `or`, `not` or a chained comparison; more rows raise numpy's error). With `vars`, an expression whose result is a 0-d array raises `NotImplementedError` (on the CPU `gsummary`, `gdist` and `gscreen` count it as one value). `gsegment` has no `device=`.

With `dtype="float32"` the values are gextract's, except within float rounding for pwm, pwm.max, potts, the two-strand potts.max and potts.count; lse of a Dense track is exact, but lse of a Sparse or Array track differs more the more values a window holds (about 3e-6 relative at 3,000 values, 3e-5 at 12,800), since gextract adds them one at a time in single precision, as R misha does, and the device in double; stddev under a filter is computed in double, where gextract merges the float mean and stddev of each unmasked part, so the two differ more the larger the mean is against the spread (1e-3 relative for values near 10000 that spread over 0.1); quantile is exact where gextract samples windows of more than 10000 values, and sample and sample.pos use torch's generator. Rows where two source intervals of a distance function are equally near with different answers, and rows of nearest under a filter on a Sparse or Array track without an unmasked value, are computed by gextract's code on the CPU. On CUDA, numpy functions in expressions and divisions can differ from the CPU in the last bit of a double, min and max over a window holding both 0 and -0 can return either zero, the negation of NaN can lose the sign bit (seen only by `np.signbit` and `np.copysign`), avg and sum over many values can differ from the CPU in the last bit (the additions are in another order), and under a filter also between runs (that order is not fixed); on either device the numpy functions that are not exactly rounded (`np.exp`, `np.log`, `np.sin`, `np.tanh`, `np.power`, `**` and the like) can differ from numpy's in the last bits of a double, and on torch's CPU device so can `np.sqrt` and `** 0.5` (torch does not round them exactly there). float16 storage keeps about 3 digits, and values below about 3e-8 become 0 (below 6e-5 it keeps only multiples of 6e-8). On an L40S, 16,384 windows of 2 kb in 32 bp bins (1M bins) were 48-93x faster than gextract in one process for Dense vtracks, 8-20x for Sparse ones, 51-62x for pwm, and 4-31x for vtracks with a filter (`dev/benchmarks/results/gpu_ops/hg38_cuda.json`).

`pm.GpuWindows` keeps the genome and binned targets on the device and gathers training batches there, with reverse complement and shift jitter:

```python
src = pm.GpuWindows({"plus": "cage_plus", "minus": "cage_minus", "atac": "atac"}, binsize=32,
                    seq="2bit", dtype="float16", device="cuda", cache_dir="/scratch/gpucache")
for epoch in range(10):
    for x, y in src.batches(train_windows, batch_size=64, rc=True, shift=3, crop=8,
                            strand_pairs=[("plus", "minus")], epoch=epoch):
        ...   # x (64, 4, L), y (64, 3, L / 32 - 16), on the device
```

The targets are evaluated once over the genome at `binsize`, so the windows must start on the bin grid. The order of the windows and the random draws depend only on `seed` and `epoch`. hg38 at one byte per base takes 3.1 GB, a quarter of that with `seq="2bit"`; each target takes 2 bytes per bin in float16 (190 MB per track at 32 bp). A device holds one copy of the genome per form: with `seq="uint8"` it is the copy `gseq_extract_edited` and `gextract_torch` read, so using them together does not take a second 3.1 GB; the 2-bit form is a copy of its own. `cache_dir` keeps the decoded tracks and sequence on a local disk for the next session.

`batches(..., mask=held_out)` reads the genome bases inside the `held_out` intervals as N in every batch, after the shift and the reverse complement, for regions a model must not see; `gseq_onehot`, `gseq_extract` and `gseq_extract_edited` take the same `mask=`. The targets are not masked: mask them out of the loss, or keep the windows that hold them out of the training set.

Predictions made on the GPU go back to tracks without a host copy of the whole genome: `gtrack_writer`'s `write()` (and `gtrack_create_dense` and `gtrack_create_sparse`) take torch tensors on any device, and `write()` copies them to host memory one column at a time.


## Edited sequences for model interpretation

In-silico perturbation scores a model on windows whose sequence was edited: every substitution of a region, a motif written in, a site shuffled, a segment inserted. `pm.gseq_extract_edited` builds such a batch on the device in one call. The edits are a DataFrame, one edit per row, made by the `gseq_edit_*` functions and joined with `pandas.concat`: A call needs about 23 bytes of device memory per output base (800 M bases fit in 24 GB), so split larger calls by rows.

| function | edit |
|---|---|
| `gseq_edit_implant(row, start, seqs)` | write sequences over the bases they cover (substitution, motif) |
| `gseq_edit_insert(row, pos, seqs)` | insert sequences before a position |
| `gseq_edit_delete(row, start, end)` | delete a span |
| `gseq_edit_transplant(row, start, end, source)` | replace a span by a copy of other intervals of the genome (`strand` -1: reverse complement) |
| `gseq_edit_revcomp(row, start, end)` | reverse complement a span in place |
| `gseq_edit_shuffle(row, start, end, k=2)` | shuffle a span keeping its k-mer counts |
| `gseq_edit_ism(intervals, start, end)` | the three substitutions at every position of a region, one output row each |

`row` is the output row an edit belongs to. Every output row is one window with its own edits, so to score several variants of a window, repeat it:

```python
import pandas as pd
import pymisha as pm

window = pm.gintervals("chr8", 10_000_000, 10_000_000 + 1024)
ed = pd.concat([pm.gseq_edit_implant(1, 10_000_500, "TGACTCA"),      # row 1: a motif
                pm.gseq_edit_shuffle(2, 10_000_480, 10_000_540)])     # row 2: a shuffled site
x = pm.gseq_extract_edited(window.iloc[[0, 0, 0]], ed, onehot=True, device="cuda")   # (3, 4, 1024); row 0 unedited
```

The same functions (all but `gseq_edit_ism`) take intervals in place of `row, start, end`: one edit per interval, so `gseq_edit_shuffle(spans, k=2)`, `gseq_edit_implant(spans, seqs)` (each sequence as long as its interval), `gseq_edit_insert(spans, seqs)` (before each start) and `gseq_edit_transplant(spans, source)`. The result names the chromosome of each edit in a `chrom` column instead of a row, and keeps the other columns of the intervals (a `strand` column is kept and not read: sequences are written on the plus strand). With `row=` the edits name output rows, as `gseq_extract_edited` needs. `gintervals_repeat` makes the repeated windows and records in `window` which window each row copies:

```python
lib = pm.gintervals_repeat(peaks, 20)                                  # 20 rows per peak
spans = lib.assign(start=lib.start + 100, end=lib.start + 120)         # the span to shuffle in each row
ed = pm.gseq_edit_shuffle(spans, row=lib.index, seed=60427)            # ed["window"]: the peak of each row
x = pm.gseq_extract_edited(lib, ed, onehot=True, device="cuda")
```

**Edits under a virtual track.** The same tables go to `gvtrack_create(..., edits=)`, for a sequence virtual track (`src=None`) or a model: the virtual track then reads the genome with the edits applied, and one `gextract` returns a value, the value on the edited genome and their difference. A table with `chrom` edits the genome; a table with `row` gives each row of the iterator its own edits (`row` is 0-based, `intervalID` in the result is `row + 1`), with the same DataFrame as the intervals and the iterator of the query.

```python
ko = pm.gseq_edit_shuffle(sites, k=2, seed=60427)
pm.gvtrack_create("pred", model, head="atac")
pm.gvtrack_create("pred_ko", model, head="atac", edits=ko)
pm.gextract(["atac", "pred", "pred_ko", "pred_ko - pred"], peaks, iterator=peaks)

pm.gvtrack_create("pred_lib", model, head="atac", edits=ed)           # the library above
pm.gextract(["pred", "pred_lib", "pred_lib - pred"], lib, iterator=lib)
```

Only the windows that touch an edit are scored again, and a model with a `cache_key` attribute has its outputs kept for the session, so further queries over the same loci score only new sequence. For edits that change the length, `gvtrack_create` defaults to `anchor="center"` (`gseq_extract_edited` to `"left"`), and the anchor is applied to each window or interval the virtual track reads. See [`gvtrack_create`](../api/vtracks.md).

The result is `(n, L)` uint8 codes (A=0, C=1, G=2, T=3, other 4), or with `onehot=True` a float32 `(n, 4, L)` as `gseq_onehot`; `x.transpose(1, 2)` gives `(n, L, 4)`. The genome is read into the device's memory once, the copy `gextract_torch` and `GpuWindows(seq="uint8")` keep there; that first call took 28 s for hg38 on an L40S node. Positions are chromosome coordinates on the plus strand, and the windows must lie inside their chromosomes (`pad=True` allows windows past the ends, with N there). `mask=` takes intervals whose genome bases read as N, for held-out regions a model must not see; it also covers transplant sources and revcomp and shuffle spans, and `gseq_edit_ism` takes the same `mask=`; for windows given as strings or as an array of codes (sequences that are not in the genome) they are offsets. Edits of one row must not overlap.

**Length changes.** Every row keeps the window's length. After an insertion, a deletion, or a transplant of another length, `anchor` says which position stays in place (`"left"`, `"right"`, `"center"`, or positions; the names are genomic, also on strand -1 rows); sequence on the other side moves and the far edge of the window takes in or drops bases. `maps=True` also returns `ref_pos` (the reference position of every output base, -1 for edited bases) and `edit_id` (the edit that wrote it, as its 0-based position in the edits DataFrame), to align model outputs with reference coordinates.

**Saturation mutagenesis** of the central 320 bp of 8 windows of 1,024 bp, 7,680 sequences, scored in batches:

```python
ed = pm.gseq_edit_ism(windows, 352, 672)                  # ed["window"]: the window of each output row
for lo in range(0, len(ed), 512):
    e = ed.iloc[lo:lo + 512]
    x = pm.gseq_extract_edited(windows.iloc[e["window"]], e.assign(row=e["row"] - lo), onehot=True, device="cuda")
    ...                                                   # model(x); the substitution is e["start"], e["seq"]
```

**A motif at several offsets**, with a control of the same bases in another order:

```python
offsets = np.array([-400, -300, -200, -100, 0, 100, 200, 300, 400])
row = np.arange(len(offsets))
at = centre + offsets - len(consensus) // 2
ed = pd.concat([pm.gseq_edit_implant(row, at, consensus),
                pm.gseq_edit_implant(row + len(offsets), at, permuted)])
x = pm.gseq_extract_edited(tile.iloc[np.zeros(2 * len(offsets), int)], ed, onehot=True, device="cuda")
```

A motif instance drawn from a PWM instead of its consensus: `pm.gseq_pwm_sample(pssm, n)`.

**Scoring the edited sequences.** `gseq_pwm`, `gseq_kmer` and `gseq_potts` take the `(n, L)` codes and compute on their device, returning tensors there; strings with `device=` go to the device too. The values are those of the same call on the decoded strings (code 4 is N):

```python
x = pm.gseq_extract_edited(window.iloc[[0, 0, 0]], ed, device="cuda")     # codes, not onehot
best = pm.gseq_pwm(x, pssm, mode="max")                                    # (3,) float64 on cuda
pos, strand = pm.gseq_pwm(x, pssm, mode="pos", return_strand=True)
per_base = pm.gseq_pwm(x, pssm, mode="scores", extend=True)                # (3, L) float32, NaN where no window starts
cg = pm.gseq_kmer(x, "CG", strand=1)
e = pm.gseq_potts(x, model, mode="lse")
```

Every mode and argument of the CPU functions works, except that codes hold no gap characters (strings with gaps and `skip_gaps`, or with other characters than ACGTN together with `neutral_chars`, raise `NotImplementedError`). `gseq_pwm` and `gseq_potts` compute in double, as their CPU versions do; `gseq_pwm(mode="scores")` adds float terms in the order of the pwm vtrack, as on the CPU.

**Two sites alone and together** (wild type, A, B, A and B), each replaced by background sequence sampled from a gsynth model. Because the edits are a table, A in the double variant is the same draw as in the single one:

```python
sites = pd.DataFrame({"chrom": chrom, "start": [a_start, b_start], "end": [a_end, b_end]})
sample_a, sample_b = pm.gsynth_sample(model, intervals=sites, seed=60427)
ed = pd.concat([pm.gseq_edit_implant([1, 3], a_start, sample_a),
                pm.gseq_edit_implant([2, 3], b_start, sample_b)])
x = pm.gseq_extract_edited(window.iloc[[0, 0, 0, 0]], ed, onehot=True, device="cuda")
```

`pm.gsynth_sample(..., device="cuda")` samples whole windows with torch on the device and returns them as codes there, which `gseq_extract_edited` takes as windows.

**Synthetic background around kept sites.** To replace a window's sequence outside some sites by sequence sampled from a gsynth model, sample the whole window with the sites in `mask_copy`: the sites keep the reference, and every gap between them, of any length, is sampled, its first bases following the kept bases before it. A `bin_merge` that maps every bin of each dimension to one bin samples all windows from one cell of the model, here the cell of G+C 0.45 and CpG 0.015 of a model stratified by those two:

```python
cell = [[{"from": (-np.inf, np.inf), "to": 0.45}], [{"from": (-np.inf, np.inf), "to": 0.015}]]
x = pm.gsynth_sample(model, intervals=windows, mask_copy=sites, bin_merge=cell,
                     n_samples=3, seed=60427, device="cuda")      # (3 * len(windows), L) codes
```

Positions whose track value is outside the model's breaks (or NaN) have no bin and are drawn uniformly, also with such a `bin_merge`, so train with breaks over the whole range. Without `device`, `pm.gsynth_sample(model, intervals=pm.gintervals_diff(windows, sites))` returns one string per gap, of its length, each starting with `k` uniform bases. On the device the draws come from torch's generator: a seed gives the same sequences on one device, but not those of the C++ sampler. The model's expressions are evaluated with torch where `gextract_torch` supports them, otherwise by `gextract` on the CPU (`kmer.frac` vtracks, for example). On the CPU, sampling 600 windows of 1 kb 3 times took 0.07 s with the C++ sampler and 0.15 s with torch.

**An insertion scan**: a spacer of L bp inserted at x, the window clipped at its far left so that everything right of x stays in place:

```python
grid = pd.DataFrame([(x, n) for x in range(10, 501, 10) for n in (10, 20, 40, 80, 160) if n <= x], columns=["x", "L"])
ed = pm.gseq_edit_insert(grid.index + 1, window_start + grid["x"], [spacer[:n] for n in grid["L"]])   # row 0: baseline
x = pm.gseq_extract_edited(window.iloc[np.zeros(len(grid) + 1, int)], ed, anchor="right", onehot=True, device="cuda")
```

**Sequences that are not in the genome**, such as the states of an optimization: `states` is an `(n_chains, L)` array of codes, and each variant gets `m` substitutions.

```python
variants = np.repeat(states, 500, axis=0)                               # 500 variants per chain
pos = np.argpartition(rng.random(variants.shape, dtype=np.float32), m - 1, axis=1)[:, :m]
alt = (np.take_along_axis(variants, pos, 1) + rng.integers(1, 4, pos.shape)) % 4
ed = pm.gseq_edit_implant(np.repeat(np.arange(len(variants)), m), pos.ravel(), np.array(list("ACGT"))[alt.ravel()])
x = pm.gseq_extract_edited(variants, ed, onehot=True, device="cuda")
```

With the states already in an array, a plain `variants[rows, pos] = alt` does the same; the table earns its keep when edits have lengths, sources or length changes.

Notes:

- `gseq_edit_shuffle` with `k >= 2` draws with `gseq_shuffle` on the CPU and copies the short segments to the device; `k=1` is drawn on the device.
- An edit that must be applied to the result of another edit of the same bases takes two calls: give the first result (codes) as the windows of the second, with offsets as positions.
- Building the batch is a small part of scoring it. On an L40S, 16,384 windows of 1,024 bp with one 12 bp implant each took 1.7 ms to make the edits and 8.6 ms to apply them (`dev/benchmarks/results/gpu_edit/bench3.json`), against 221 ms for a numpy construction with its one-hot on the CPU and the copy to the card (`bench2.json`); a model takes seconds for the same batch, so expect a few percent of a scoring run.
