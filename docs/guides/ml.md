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
ds.spec.to_json("run/data_spec.json")          # tracks and their virtual tracks, widths, bin size, split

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
| `gsample_matched(intervals, n_per=1, match="gc", bins=20, chroms=None, exclude=None, seed=60427, max_n_frac=0.1)` | `n_per` background windows per input window, of the same width, not overlapping the input, with the same distribution of G+C fraction. |

`exclude` takes intervals or the name of an intervals set (assembly gaps, a blacklist): a window that overlaps it is not returned. `max_n_frac` drops tiles in which more than that fraction of the bases is N; the sequence of every tile is read for it.

`gsample_matched` cuts the G+C fraction of the input into `bins` quantile bins, draws uniform candidates ten times the number still needed, and lets every bin take candidates until it holds `n_per` times its number of input windows. The two distributions then agree bin by bin. The draws are with replacement, so two background windows may overlap. A candidate in which more than `max_n_frac` of the bases is N is never taken (`max_n_frac=None`: no limit).

Cost on hg38 (sequence in the page cache; a first read from a file server is several times slower):

| Call | Windows | Time |
|---|---|---|
| `gsample_tiles(2048)` | 1,507,931 | 0.08 s |
| `gsample_tiles(2048, max_n_frac=0.1)` | 1,434,106 | 14 s |
| `gsample_tiles(524288, stride=174762)` | 17,608 | 0.002 s |
| `gsample_tiles(524288, stride=174762, max_n_frac=0.1)` | 16,607 | 38 to 43 s |
| `gsample_random(100_000, 2048)` | 100,000 | 0.012 s |
| `gsample_matched` of 10,000 random windows of 2,048 bp | 9,520 | 1.5 s |

Measured with `dev/benchmarks/bench_ml_hg38.py` on a shared node (load average about 22; results in `dev/benchmarks/results/ml_hg38.json`).

## WindowDataset

One item of the dataset is one batch: `ds[i]` returns `(x, y, meta)`.

- `x`: one-hot sequence, `(B, 4, width)` uint8, channels A, C, G, T.
- `y`: signals, `(B, T, signal_width // binsize)` float32, or None without tracks. With a bin size per track (`binsize={"atac": 32, "cage": 1}`) it is a dict of one such array per bin size, each holding the tracks of that bin size in the order of `tracks`: `y[32]`, `y[1]`.
- `meta`: a DataFrame with one row per window: `chrom`, `start`, `end` of the sequence window, `signal_start`, `signal_end`, the other columns of the input, `index` (row of the input) and `set` (for a dict of inputs).

Without the augmentation options below, the arrays equal those of `pm.gextract_windows` called on the windows in `meta`. They are C-contiguous, so `torch.from_numpy` takes them without a copy. The dataset is a plain object with `__len__` and `__getitem__`: loop over it, pass it to `torch_loader`, or wrap it for another framework.

What the dataset does, and why:

- **Batches, not single windows.** A `gextract_windows` call costs about 7 ms plus about 0.3 ms for every track and chromosome it touches, whatever the number of windows. The dataset extracts `prefetch` batches in one call (by default about 512 windows and at most 64 MB of sequence) and serves the next indexes from memory.
- **Windows on the bin grid.** The window is centred on its interval as in `gextract_windows`; with tracks, the centre is then moved left by less than `binsize`, so that the signal window starts at a multiple of `binsize` (of the least common multiple of the bin sizes, when the tracks have several). The sequence window moves with it. Bins on the grid are read several times faster, and they are the bins of a track made with that bin size. A window that is already on the grid is not moved. `meta` and `ds.intervals` hold the windows that are read.
- **Sorted reads.** Within a call the windows are read sorted by chromosome and put back in batch order.
- **No inner multitasking.** The extraction runs with `CONFIG['multitasking']` off, which is faster for calls of this size and needed inside worker processes. The setting is restored afterwards.
- **Reproducible order.** With `shuffle=True` the order of the windows is a function of `(seed, epoch)`; call `ds.set_epoch(e)` before each pass. Batch `i` is the same whichever process computes it.

Windows that run past a chromosome end are left out when the dataset is made and listed in `ds.dropped`, unless `pad=True`, which keeps them with all-zero bases and NaN signal bins outside the chromosome.

`ds.spec` is a dict with the tracks, widths, bin size, batch settings, the augmentation options (`strand_pairs` and `shift_tracks` among them), `rank` and `world_size` with several ranks, the split and the pymisha version; `ds.spec.to_json(path)` writes it. Save it with the model.

Each virtual track the track expressions use is recorded with its definition, as `gvtrack_info` gives it - the source, the function, its parameters, the shifts, a filter, an array slice - so the spec alone rebuilds the targets:

```python
ds = ml.WindowDataset.from_spec("run/data_spec.json", windows, batch_size=128)
```

`from_spec` takes the spec or the path it was written to, creates the virtual tracks it records (overwriting a virtual track of the same name) and returns the dataset over the windows given here; a keyword argument replaces what the spec says. It checks that each virtual track it creates has the recorded definition and raises if not. Tracks and intervals sets are recorded by name, so the database must hold the same ones; an intervals source given as a DataFrame is recorded in full.

A virtual track whose source is a model or a function cannot be written to JSON: the spec names it with no definition, and `from_spec` uses the one the session has created, or raises when there is none. A spec written by pymisha 0.36 or earlier records no virtual tracks: create them before calling `from_spec`.

Augmentation is drawn again each epoch from `(seed, epoch)` and is the same in every worker process. `samples_per_region=n` draws `n` random crops of each region, with the signal on the bin grid inside the region. `shift_max=s` shifts the sequence alone by up to `s` bases either way; the signal stays in place, except for the tracks of `shift_tracks`, whose window moves with the sequence (for labels that follow the bases, such as a track read at `binsize` 1). `reverse_complement=True` flips each window with probability one half and reverses the bins of each track; the two tracks of each pair of `strand_pairs` are swapped, as in `GpuWindows.batches`. `meta` gives the windows actually read; the window of a shifted track starts at `meta["start"] + width // 2 - signal_width // 2`. Variants are not applied. Rows with strand -1 are reverse complemented, as in `gextract_windows`, and their strand pairs swapped.

Stranded signals and labels at two resolutions in one pass:

```python
ds = ml.WindowDataset(
    windows,
    tracks={"cage_plus": "cage_plus", "cage_minus": "cage_minus", "starts": "cage_starts"},
    width=524288, signal_width=196608,
    binsize={"cage_plus": 32, "cage_minus": 32, "starts": 1},
    shift_max=3, shift_tracks=["starts"],
    reverse_complement=True, strand_pairs=[("cage_plus", "cage_minus")],
)
x, y, meta = ds[0]            # y[32] (B, 2, 6144) float32, y[1] (B, 1, 196608) float32
```

A flipped window (or a row of strand -1) has its sequence reverse complemented, the bins of every track reversed and `cage_plus` and `cage_minus` swapped. The 32 bp bins stay on the bin grid whatever the shift; the 1 bp labels move with the sequence.

### Given samples, one call

A training loop with its own sampler places the windows itself and still reads them as the dataset does:

```python
table = ds.windows([17, 4, 92])     # the windows of these samples of this epoch
x, y, meta = ds.read(table)         # the same as ds.read([17, 4, 92])
```

`ds.windows(indices)` gives the windows the dataset reads for those samples, with the crop, the `shift` and the `flip` drawn for each; `strand` is the orientation that is read. A sample index numbers the windows of an epoch, from 0 to `ds.n_windows - 1`, before shuffling and over all the ranks, so every rank and every worker draws the same window for it. `ds.read` takes those indexes, or a table of windows, and returns a batch of any size as `ds[i]` gives it: `(x, y, meta)`, and the contact maps as a fourth item in a dataset with `contacts=`. Both take `epoch=` to give or read the samples of another epoch than the current one, without `set_epoch`. `ds[i]` returns the same `x`, `y` and contact maps as `ds.read` of the sample indexes of batch `i`; its `meta` is that of `read` without the `shift` and `flip` columns.

A table of windows read by another dataset of the same geometry (other tracks, other targets, another genome's sequence) reads those very windows: the crop, shift and flip are the table's and nothing is drawn again.

```python
table = atac.windows(range(64))
x, cage, _ = cage_tracks.read(table)      # the same windows, another set of tracks
```

### Another genome's sequence

`seq=` reads the bases from a second genome and leaves everything else in the open database:

```python
ds = ml.WindowDataset(windows, tracks=tracks, width=524288, signal_width=196608, binsize=32,
                      seq="/path/to/designed.fa")
```

`seq` is a FASTA with its `.fai` index (`samtools faidx`), as `gsetroot` takes one, or the root of another database. The intervals, the windows, the crops, shifts and flips, the tracks and the targets stay the open database's; only `x` comes from the other genome, which must give every chromosome that is read the same name and the same size, else the dataset is refused. Two datasets that differ only in `seq` therefore read the same windows of two genomes, and the table of one read by the other gives the pair:

```python
mm10 = ml.WindowDataset(windows, tracks=tracks, width=2048, binsize=32, reverse_complement=True)
designed = ml.WindowDataset(windows, tracks=tracks, width=2048, binsize=32, reverse_complement=True,
                            seq="/path/to/designed.fa")
table = mm10.windows(indices)
x_mm10, y, meta = mm10.read(table)
x_designed, _, _ = designed.read(table)     # the same windows, the same targets, other bases
```

`gextract_windows(..., seq=)` and `gseq_onehot(..., seq=)` read one call that way, and `ds.spec` records the path, so `from_spec` rebuilds the dataset over the same genome.

## PyTorch

```python
loader = ml.torch_loader(ds, num_workers=4, pin_memory=True)
for epoch in range(n_epochs):
    ds.set_epoch(epoch)
    for x, y, meta in loader:
        x = x.float().cuda(non_blocking=True)
        ...
```

`torch_loader` returns a `DataLoader` with `batch_size=None` (the dataset already returns batches); `x` and `y` arrive as tensors and `meta` as the DataFrame. The workers are forked, so they inherit the open database and the virtual tracks, and each turns `CONFIG['multitasking']` and the progress bar off. Before the loader is made, one window of every track is read in the parent process (with `targets=`, the arrays are mapped there).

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

### Several ranks

In data-parallel training each process gives its own `rank` and the `world_size`:

```python
ds = ml.WindowDataset(windows, tracks=tracks, width=2048, binsize=32, shuffle=True,
                      drop_last=True, rank=rank, world_size=world_size)
loader = ml.torch_loader(ds, num_workers=4)
```

Every rank draws the same order of the epoch from `(seed, epoch)` and reads every `world_size`-th window of it, from its own `rank`. The shares are disjoint and together they are the whole epoch, so a window is read once per epoch over all the ranks, and it keeps the crop, shift and flip it would have in a dataset of one rank. The ranks' numbers of batches differ by at most one. Where they must agree, as in a step that synchronizes gradients, use `drop_last=True`: as with torch's `DistributedSampler(drop_last=True)`, the last `n % world_size` windows of the epoch's order are then left out, every rank reads `n // world_size` windows, in whole batches only, and all ranks have the same number of batches. Call `ds.set_epoch(e)` in every rank before each pass.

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
- Track and sequence files that are not in the page cache are read at the speed of the file server. Each batch asks for the pages of all its windows at once (see [Reading Track Files Ahead](../tutorials/manual.md#reading-track-files-ahead)), which took about 2 ms per window and track in one process on the lab's NFS, against about 13 ms without. For an epoch over many windows, read the track files beforehand with `pm.gtrack_prefetch(tracks)`, or only the chromosomes of the split with `pm.gtrack_prefetch(tracks, pm.gintervals(split.train))`; or train from a local copy made with `pm.gdb_subset`. On hg38, with 5 Dense tracks (400 MB each) that the file server had not read lately and the sequence not in the page cache, an epoch of 1,024 windows with no workers took 67.1 s without the read-ahead, 12.0 s with it, and 5.4 s of `gtrack_prefetch` plus 0.7 s; 16,384 windows with 16 workers took 22.8 s, 17.1 s, and 3.9 s plus 2.2 s (`dev/benchmarks/bench_readahead_hg38.py`).

## Genome-wide targets on disk

For models trained on tiles of the whole genome with many tracks (Borzoi-style), extracting every batch from the tracks repeats work in every epoch. `pm.gextract_to_npy(tracks, binsize, path)` writes the binned values once, one memory-mappable `(n_bins, n_tracks)` `.npy` file per chromosome plus a `metadata.json`. `targets=` reads them:

```python
pm.gextract_to_npy(["atac_sum", "cage_plus", "cage_minus"], 32, "run/targets")

regions = pm.gsample_tiles(524288, stride=196608, chroms=split.train)
ds = ml.WindowDataset(regions, tracks=["atac_sum", "cage_plus"], targets="run/targets",
                      width=524288, signal_width=196608, binsize=32, batch_size=4,
                      samples_per_region=1, shift_max=3, reverse_complement=True)
```

`y` is then taken from the arrays and `x` is still read from the genome. The windows, bins, padding, crops, shifts, flips and order are those of the same dataset reading the tracks, and the values are the ones the files hold: for an export of the same expressions in float32 (the default), the batches are those of the dataset that reads the tracks. `tracks` names columns of the export, as `metadata.json` lists them, and a dict renames them (`{"atac": "atac_sum"}`); without `tracks` every column is read, in the order of the export. `binsize` must be the bin size of the export, and every chromosome of the windows must be in it. A bin outside the chromosome, or one the chromosome covers only in part, is NaN, as it is when the tracks are read; so is a bin past the rows of an array.

With a bin size per track, give one export per bin size, as a list; each track is a column of the export of its bin size, and `tracks` must be given:

```python
pm.gextract_to_npy(["cage_plus", "cage_minus"], 32, "run/targets32")
pm.gextract_to_npy(["cage_starts"], 1, "run/targets1")
ds = ml.WindowDataset(windows, tracks={"plus": "cage_plus", "minus": "cage_minus", "starts": "cage_starts"},
                      targets=["run/targets32", "run/targets1"],
                      binsize={"plus": 32, "minus": 32, "starts": 1}, width=524288, signal_width=196608,
                      shift_max=3, shift_tracks=["starts"],
                      reverse_complement=True, strand_pairs=[("plus", "minus")])
```

The tracks of `shift_tracks` are read from an export only at bin size 1: a shifted window of coarser bins is off the grid the export holds.

The directory needs a `metadata.json` with `format` `"npy-dir-v1"`, `track_names`, `bin_size` and, optionally, `chromosomes` and `chrom_sizes`; any writer of that layout will do, not only `gextract_to_npy` (a `.zarr` group is not read). When the dataset is made, it checks the bin size, the column names and that each chromosome of the windows has the size of this database's (from `chrom_sizes`; without it, that no array has more rows than its chromosome has bins), and maps the arrays. It does not check how the values were computed: `metadata.json` records the expressions but not the virtual tracks they name, so re-export after changing a virtual track.

`ds.spec` records the absolute path of the directory (or of each), and `from_spec` reads the same files; pass `targets=` to `from_spec` to read a copy elsewhere. The files are mapped, not loaded, so a cache of any size costs no memory of its own, and forked `torch_loader` workers share the mapping.

## Contact maps as targets

A model that predicts the contact map of its input window (Hi-C or Micro-C, as the pair head of AlphaGenome, or Akita and Orca) takes its targets from a 2D track. `pm.gextract_2d_to_npy(expr, binsize, band, path)` writes, for each chromosome, the cells of a square grid of `binsize` bp within `band` bins of the diagonal, an `(n_bins, band)` array per chromosome plus a `metadata.json`:

```python
for r in range(1, 5):
    pm.gvtrack_create(f"es{r}", f"hic.ES.gc_es{r}", func="area")    # the contacts in a cell
pm.gextract_2d_to_npy("es1 + es2 + es3 + es4", 2048, 512, "run/contacts")
```

Row `i`, column `d` of `<chrom>.npy` is the cell of bins `i` and `i + d` (the first coordinate in bin `i`, the second `d` bins after it: column 0 is the diagonal, the upper triangle), with the value `pm.gextract(expr, pm.gintervals_2d(chrom, 0, size, chrom, 0, size), iterator=(binsize, binsize), band=(1 - band * binsize, binsize))` gives the cell, NaN included; the cells past the end of the chromosome are NaN. For 2D tracks and 2D virtual tracks without shifts any band that holds the cell gives that value: on chr1, chr2, chr4 and chr19 of mm10 the export of the expression above equals, cell by cell, R misha's `gextract` of it in 25 Mb blocks along the diagonal with `band = c(-1.1e6, 1.1e6)`. The values are stored raw: an observed over expected ratio, or any other normalization by distance, is left to the training code.

Each chromosome is extracted in blocks of rows along the diagonal, with `max_memory_gb` (default 2) the memory of all the processes together, and with `CONFIG['multitasking']` on the blocks are shared out between up to `CONFIG['max_processes']` processes. With up to 16 processes the track files of each chromosome are read ahead of it (`PYMISHA_DISABLE_READAHEAD=1` turns this off). On mm10, with the four Hi-C tracks above at 2048 bp and a band of 512, files the file server had not served lately took about 0.8 s per Mb of chromosome in 4 processes (3.1 s without reading ahead) and 0.5 s in 32, about 36 and 25 min for the genome; from the page cache, 0.08 s in 4 processes. Memory stays within `max_memory_gb`.

`contacts=` reads the maps of the windows of a `WindowDataset` from such a directory, and each batch then has a fourth item:

```python
ds = ml.WindowDataset(regions, tracks=["atac_sum"], width=1048576, signal_width=524288, binsize=32,
                      contacts="run/contacts", samples_per_region=1, reverse_complement=True, shift_max=3)
x, y, meta, maps = ds[0]          # maps: (batch_size, 512, 512) float32
```

The map of a window covers its sequence window, `n = width // bin_size` bins of the export (its bin size must divide `width`); entry `[a, b]` is the export's cell of bins `a` and `b` of the window, so the map is symmetric. The windows start on the export's bins: the centre of a window is moved left until the sequence window starts on a bin of the contacts and the signal window on the bin grid of the tracks (an error when no position does both: `width // 2 - signal_width // 2` must be a multiple of the greatest common divisor of the two bin sizes), and crops are drawn only at such positions. The map follows the sequence: through a crop, through a flip (both axes reversed) and through a shift, by the shift rounded to whole bins, half a bin rounding towards no move, so a shift of a few bp leaves the map in place. NaN are the cells farther from the diagonal than the export's band and the rows and columns of the bins that are partly or wholly outside the chromosome (with `pad=True`). The arrays are memory-mapped and shared by forked `torch_loader` workers; `ds.spec` records the absolute path of the directory and `from_spec` reads it again. `ds.windows` gives windows on these positions, and `ds.read` returns the maps too; a table of windows given to `ds.read` must, before its shifts, start on the export's bins. With `seq=`, `x` comes from the other genome and the maps are those of the export.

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


A track is loaded on the device whole (all chromosomes, whatever the scope) and stays there between calls: a 1 bp Dense track of hg38 takes 12 GB in float32. When a new track does not fit, the tracks kept from earlier calls are dropped first; `pm.gpu_clear()` frees them all. A call checks the files of a kept track as the CPU reader does, by their size, modification time and inode: the track's `track.idx` and `track.dat`, and the file of each chromosome the call reads. A track whose checked file changed is read again, whole. So a file of a chromosome rewritten in place is noticed by the first later call that reads that chromosome, not by calls over other chromosomes.

The other functions that evaluate track expressions take the same `device=` and return what they return on the CPU, with the values computed and reduced on the device: `gscreen`, `gsummary`, `gquantiles`, `gdist`, `gcor`, `glookup`, `gpartition`, `gtrack_create` (the track is written as usual), `gextract_matrix` and `gextract_windows` (the signals). The iterator is evaluated a piece of about 16M intervals at a time, so a genome-wide call at a small bin size fits in device memory:

```python
pm.gsummary("np.log2(1 + atac)", iterator=32, device="cuda")
pm.gquantiles("vt", [0.5, 0.99], iterator=32, device="cuda")      # exact, all the values on the device
pm.gscreen("atac > 5", device="cuda")
pm.gtrack_create("atac_log", "log2 of atac", "np.log2(1 + atac)", iterator=32, device="cuda")
```

What differs from the CPU: gsummary's Sum, Mean and Std dev and gcor's statistics are summed in another order, so they agree within float64 rounding; gquantiles and gcor's "spearman" are exact, where the CPU estimates them from a sample beyond `CONFIG['max_data_size']` values. For that the values are held and sorted on the device: measured with torch on the CPU, the peak is about 32 bytes per value for gquantiles (about 750 million values on a 24 GB card, less the tracks held there) and about 40 bytes per pair for gcor. Otherwise `CONFIG['max_data_size']` limits results as on the CPU (the rows of gextract, gscreen and glookup, the bins of gdist, the pairs of gcor's "spearman.exact"). `band` raises; `vars` may hold only numbers (numpy scalars and 0-d arrays keep their numpy type), and variables of the caller are not read (gpartition, gcor, glookup and gtrack_create, which have no `vars`, cannot use them on the device). Expressions can use `START` and `END`, not `CHROM`. An expression whose result numpy computes in uint64, long double or complex raises `NotImplementedError`, as does anything whose value on the CPU depends on how the iterator intervals are split into chunks: the builtin `min` or `max` of a track value, a numpy function outside the element-wise ones or a ufunc method (`np.sum`, `np.add.reduce`) given a track value (also inside a list, tuple or dict), an index into a track value (but `x[...]`, `x[:]`), a track value as an index, `in` a track value, and the truth value of a track value of one row (in `if`, `and`, `or`, `not` or a chained comparison; more rows raise numpy's error). With `vars`, an expression whose result is a 0-d array raises `NotImplementedError` (on the CPU `gsummary`, `gdist` and `gscreen` count it as one value). `gsegment` has no `device=`.

With `dtype="float32"` the values are gextract's, except within float rounding for pwm, pwm.max, potts, the two-strand potts.max and potts.count; lse of a Dense track is exact, but lse of a Sparse or Array track differs more the more values a window holds (about 3e-6 relative at 3,000 values, 3e-5 at 12,800), since gextract adds them one at a time in single precision, as R misha does, and the device in double; stddev under a filter is computed in double, where gextract merges the float mean and stddev of each unmasked part, so the two differ more the larger the mean is against the spread (1e-3 relative for values near 10000 that spread over 0.1); quantile is exact where gextract samples windows of more than `CONFIG['max_data_size']` values, and sample and sample.pos use torch's generator. Rows where two source intervals of a distance function are equally near with different answers, and rows of nearest under a filter on a Sparse or Array track without an unmasked value, are computed by gextract's code on the CPU. On CUDA, numpy functions in expressions and divisions can differ from the CPU in the last bit of a double, min and max over a window holding both 0 and -0 can return either zero, the negation of NaN can lose the sign bit (seen only by `np.signbit` and `np.copysign`), avg and sum over many values can differ from the CPU in the last bit (the additions are in another order), and under a filter also between runs (that order is not fixed); on either device the numpy functions that are not exactly rounded (`np.exp`, `np.log`, `np.sin`, `np.tanh`, `np.power`, `**` and the like) can differ from numpy's in the last bits of a double, and on torch's CPU device so can `np.sqrt` and `** 0.5` (torch does not round them exactly there). float16 storage keeps about 3 digits, and values below about 3e-8 become 0 (below 6e-5 it keeps only multiples of 6e-8). On an L40S, 16,384 windows of 2 kb in 32 bp bins (1M bins) were 48-93x faster than gextract in one process for Dense vtracks, 8-20x for Sparse ones, 51-62x for pwm, and 4-31x for vtracks with a filter (`dev/benchmarks/results/gpu_ops/hg38_cuda.json`).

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

`pm.gtrack_create_from_model(model, prefix="pred_")` writes a model's predictions over the whole genome, one Dense track per head, on one GPU, on several GPUs of a node or on several nodes ([below](#prediction-tracks-over-the-genome)).

## Sequence models

A trained sequence model can be read like a track: pymisha places the model's input windows, reads their sequence, calls the model and reduces its output bins as it reduces a track's values, so predictions sit next to stored tracks in one `gextract`, with no prediction track written first. pymisha imports no model code and no torch; it reads a few attributes of the model object and calls its `score`.

### The model interface

A model is any object with these attributes:

| Attribute | Meaning |
|---|---|
| `seq_len` | input window, in bp |
| `bin_size` | bp per output bin |
| `track_names` | the names of the heads, the last axis of the output |
| `score(codes)` | `(n, seq_len)` int8 numpy codes to `(n, bins, len(track_names))` floats, as numpy or torch |
| `bins` | optional: the number of output bins, a positive integer; without it (or with None) `score` is called once on an all-N window to learn it |
| `batch_size` | optional: the most windows per `score` call, 64 by default |
| `stride` | optional: bp between the output spans of successive windows, by default the whole output span |
| `offset` | optional: bp from the chromosome start to the output span of its first window on a bin-size iterator (tgseq2f's `tile_offset`), 0 by default |
| `cache_key` | optional: any hashable value; with it the outputs are kept for the session ([below](#the-cache-of-model-outputs)) |

The codes are 0, 1, 2, 3 for A, C, G, T and 4 for any other base and for positions past a chromosome end, as `gseq_extract_edited` writes them: `np.eye(4)[codes]` fails on N, `np.eye(5)[codes][..., :4]` gives N an all-zero column. The output covers the central `bins * bin_size` bp of the window, starting `(seq_len - bins * bin_size) // 2` bp into it; pymisha reads `bins` from the model if it declares it, and an output with another number of bins is then an error; otherwise it learns it from one `score` call on an all-N window. `score` may instead return a dict by head name, `(n, bins)` for a profile head and `(n,)` for a head with one value per window. A head with one value per window, shape `(n,)`, says nothing about the count and is repeated over the declared bins, so a wrong count is not noticed there. If `score` has a parameter named `heads`, it is given the names of the heads a query reads, in `track_names` order: an array it returns then holds exactly those heads, in that order, and a dict may hold others, which are ignored. Reverse-complement averaging, and anything else inference does per window, happens inside `score`: pymisha scores each window once.

```python
import numpy as np
import torch

class Scorer:                                   # wraps a trained network
    seq_len, bin_size = 524_288, 32
    track_names = ["CTCF_ES", "ATAC_ES"]
    stride = 32_768
    batch_size = 8
    cache_key = ("rf524k.pt", "rc_average")

    def __init__(self, net, device):
        self.net, self.device = net.to(device).eval(), device

    @torch.inference_mode()
    def score(self, codes, heads):
        x = torch.from_numpy(np.eye(5, dtype=np.float32)[codes][..., :4]).to(self.device)
        out = self.net(x)                       # (n, bins, all heads), both strands averaged
        return out[..., [self.track_names.index(h) for h in heads]]
```

### A model as a virtual track

```python
model = Scorer(net, "cuda")
pm.gvtrack_create("ctcf_pred", model, func="sum", head="CTCF_ES")
pm.gvtrack_create("atac_pred", model, func="sum", head="ATAC_ES")
res = pm.gextract(["ctcf", "ctcf_pred", "atac_pred"], peaks, iterator=peaks)
pm.gvtrack_create("ctcf_fine", model, head="CTCF_ES", stride=8_192)     # overlapping windows
```

- `head=` names the head a virtual track reads; it is needed when the model has more than one. Virtual tracks on the same model object, with the same stride, shifts and offset, share its windows in a query: each window is scored once for all their heads. Make one virtual track per head, not one model per head.
- `stride=` sets the step between windows for one virtual track: a multiple of `bin_size`, no larger than the output span. It defaults to the model's `stride`, else the whole output span. When windows overlap, a bin takes the window whose centre is nearest.
- On a bin-size iterator (or none: a model alone iterates its `bin_size`) the output spans start at `offset` (`offset=` of the virtual track, else the model's `offset`, else 0: the chromosome start) and step by `stride`, as whole-genome inference places them, so a bin has the same value whatever the scope. `offset` is a multiple of `bin_size` smaller than the stride; the bins before it have no value. On an intervals iterator each interval gets one window centred on it, or several stepping by `stride` when it is longer.
- `func` reduces the output bins as it reduces a track's values (`sum` over a peak, `avg` over the centre bins), on the values as `score` returned them: `avg` of a log head is the mean of the logs.
- A query that needs more than 20,000,000 output bins of one head runs in pieces, with the values of one run (`gsummary`'s Sum, Mean and Std dev to float64 rounding); it is refused with `device=`, in `gtrack_smooth`, for a virtual track with a filter, and for iterator intervals that overlap after the shifts. A genome-wide `gextract` of a 32 bp model returns 97 million rows on hg38: write tracks (below) and read those.
- `device=` and `gextract_torch` take model virtual tracks; `score` still gets numpy codes, and a tensor it returns on the query's device is used there.

### All the output bins of given windows

[`gseq_model_score`](../api/sequence.md) runs the model on windows the caller places and returns every output bin of every head, a numpy array `(len(windows), bins, len(heads))` in host memory. Each window must be exactly `seq_len` long and is read on the plus strand; positions past a chromosome end read as N.

```python
half = model.seq_len // 2
mid = (peaks["start"] + peaks["end"]) // 2
windows = peaks[["chrom"]].assign(start=mid - half, end=mid - half + model.seq_len)
out = pm.gseq_model_score(model, windows, heads=["ATAC_ES"])      # (len(peaks), bins, 1)
```

[`gseq_model_intervals`](../api/sequence.md) returns the part of the genome that output covers, one interval per window, which a model that crops its input needs for reading a track in the same bins:

```python
iv = pm.gseq_model_intervals(model, windows)
observed = pm.gextract_matrix("my.atac", iv, iterator=model.bin_size)     # (len(peaks), bins)
```

With `per_bin=True` it returns one interval per output bin, with `window_idx` and `bin_idx`. Intervals past a chromosome end are not cut; give `gextract_matrix` `pad=True` for them. `gseq_model_info(model)` returns the bins, the bp cropped on each side and the other sizes of a model.

`gseq_model_observed(model, windows, tracks)` returns tracks in the model's bins as `(len(windows), bins, len(tracks))`, and `gseq_model_to_intervals(model, windows, values, heads=names)` turns such an array, or predictions, into a table of genomic bins with one column per name.

`edits=` takes the tables of [edited sequences](#edited-sequences-for-model-interpretation): with `row`, row `r` edits window `r`; with `chrom`, the genome under every window is edited.

### Scoring sequences without a database

For a library of DNA strings, give `sequences=` in place of `windows`.
Each string must have length `model.seq_len`. You can also pass an int8 or
uint8 array of codes directly. Both calls below use the model's batch size,
head selection and output cache.

```python
seqs = ["A" * model.seq_len, "C" * model.seq_len]
out = pm.gseq_model_score(model, sequences=seqs, heads=["ATAC_ES"])
codes = pm.gseq_onehot(seqs, codes=True)
same = pm.gseq_model_score(model, sequences=codes, heads=["ATAC_ES"])
```

When the library does not fit in memory, or arrives one sequence at a time, `gseq_model_score_iter` takes any iterable of strings, or of 1D code arrays, and yields the output of one batch of `model.batch_size` rows at a time, in input order. It reads no further than the batch it yields.

```python
def library():
    with open("library.txt") as f:          # one sequence per line
        for line in f:
            yield line.strip()

for out in pm.gseq_model_score_iter(model, library(), heads=["ATAC_ES"]):
    ...                                     # (n, bins, 1)
```

`codes=True` gives one int8 per base (A=0, C=1, G=2, T=3, other=4). To prepare codes from an open genome, use
`pm.gseq_onehot(windows, codes=True, pad=True, mask=held_out)`. Masked
and padded bases have code 4. A minus strand gives the reverse complement.
The model reads supplied sequences in the order and orientation you give them.
Only genomic windows take `edits=` and `anchor=` or have genomic output intervals.
A model that fails on code 4 can score sequences of A, C, G and T only if it declares `bins`: the call that learns the
number of bins is on an all-N window.

### The cache of model outputs

A model with a `cache_key` has its outputs kept in host memory for the session, per window and head, by the window's base codes. A later query scores only the windows whose sequence was not scored before for the heads it reads: another `func`, other shifts or another iterator over the same windows, or one more edited genome over the same loci, costs forward passes only for what is new. Model virtual tracks and `gseq_model_score` share the cache.

- `cache_key` must change whenever the output for given codes would change: another checkpoint, reverse-complement averaging switched on or off, another precision, weights changed in place. Otherwise old values come back with no error. Models with equal `cache_key`, `seq_len`, `bin_size` and number of output bins share entries; a model without `cache_key` is not cached.
- `pm.CONFIG["model_cache_size"]` is about the memory the cache may take, in bytes: the arrays held plus an estimate of 450 bytes per window and head. 1 GB by default. The least recently used entries go first; a lower value takes effect at the next query of a model, and 0 switches the cache off and empties it. `pm.gvtrack_cache_clear()` empties it.
- With a `cache_key` the outputs are copied to host memory, also from a GPU. Queries run in pieces (over the limit above) and `gtrack_create_from_model` neither read nor fill the cache.

```python
pm.CONFIG["model_cache_size"] = 8e9         # bytes
pm.gvtrack_cache_clear()
```

### Prediction tracks over the genome

[`gtrack_create_from_model`](../api/tracks.md) writes one Dense track per head, at the model's `bin_size` or at `binsize=`, running the model once over the genome for all the heads, a chromosome at a time. The values are those `gextract` gives for a model virtual track of the head with `iterator=model.bin_size`; `gtrack_create` over such a virtual track writes one head per call and runs the model again for each.

```python
pm.gtrack_create_from_model(Scorer(net, "cuda"), prefix="pred.rf524k.", description="ES predictions")
# ['pred.rf524k.CTCF_ES', 'pred.rf524k.ATAC_ES']
```

The track of a head is named `prefix + head + suffix`. `heads=` writes some of the heads, or, as a dict, gives each its track's name (`heads={"CTCF_ES": "pred.ctcf"}`), `stride=` and `offset=` override the model's stride and offset, and `description`, `overwrite` and `attrs` are those of `gtrack_writer`. Bins the model does not predict (a last bin cut by the chromosome end, the bins before `offset`) are NaN, and so are infinite values.

`binsize=` gives the tracks another bin size, any positive integer (it need not be a multiple of the model's). A track bin then holds the mean of the model's bins it overlaps, weighted by the overlap, as `gtrack_writer`'s `write` computes it from the model's bins: the mean is over the model bins with a finite value, so a track bin across `offset` or across the end of the last whole model bin of a chromosome holds the mean of the part the model predicts, and a track bin is NaN only where the model predicts none of it.

```python
pm.gtrack_create_from_model(Scorer(net, "cuda"), prefix="pred20.rf524k.", binsize=20)   # 20 bp tracks of a 32 bp model
```

`intervals=` (1D intervals, or the name of an intervals set) scores only part of the genome: the windows whose output spans the track bins that overlap the intervals. Those bins hold the values they have in a run over the whole genome, and every other bin is NaN.

```python
pm.gtrack_create_from_model(Scorer(net, "cuda"), heads={"CTCF_ES": "pred.ctcf_peaks"}, intervals="peaks.ctcf")
```

With ranks, each must be given the same intervals (a checksum of them is recorded with the run), and the chromosomes are split by the number of windows to score.

`seq=` scores the sequence of a second genome, a FASTA with its `.fai` index or another database root, over the open database's chromosomes: the windows, the bins and the tracks written are the open database's, and the other genome must give every chromosome the same name and the same size. With ranks it is one of the arguments they must agree on, by the path it is given as.

Around the model, pymisha reads each window's sequence as base codes, places the output on the bins and writes the files. With a model that returns at once, one process scoring an eighth of hg38 (2,064 windows of 524,288 bp, the sequence in the page cache) spent 1.2 ms per window on this, 0.19 ms of it reading the codes.

On several GPUs, give a list of models, the same model loaded once on each device:

```python
models = [Scorer(load_net(), f"cuda:{i}") for i in range(torch.cuda.device_count())]
pm.gtrack_create_from_model(models, prefix="pred.rf524k.")
```

- The models take chromosomes off one queue, largest first, each model on a thread of its own, and another thread writes the tracks while the next chromosomes are scored. Every chromosome is planned and batched on its own, so a model is given the same windows in the same batches however many models run.
- The models must be distinct objects and agree on `seq_len`, `bin_size`, `batch_size`, `stride`, `offset`, the number of output bins and `track_names`.
- The threads run under the calling thread's torch grad and inference modes. Other thread-local torch state, such as `torch.autocast` or the current CUDA device, is not carried over: a model that needs it sets it in its `score`. A single model runs in the calling thread.
- Memory grows with the largest chromosome. While a chromosome is scored, its windows are planned at once (more of them at a smaller stride) and the model's output for all of them is held as the model returns it, in device memory when `score` returns tensors on a GPU. It then becomes one float32 array in host memory of the chromosome's bins for the heads written: 4 bytes per bin and head, 31 MB per head for chr1 of hg38 at 32 bp. Each model can have up to two such arrays waiting to be written, and the writer holds one more. With `binsize=` the writing thread also averages each chromosome onto the track's bins, one track at a time, which takes about 80 bytes per model bin and per track bin of the chromosome (1.6 GB for chr1 of hg38 from 32 bp to 20 bp, 20 GB to 1 bp).
- If any model fails, the others stop after the chromosome they are on, the error is raised and no track is created; a track that `overwrite=True` would replace stays as it was. An interrupt (Ctrl-C) is raised once the current write ends, and no track is created unless the tracks were already being published. With several models, each finishes the chromosome it is on in the background, and a new call with any of them is refused until it has.

On several nodes, start the processes with a launcher (`torchrun`, a Slurm array) and give each its `rank`, the same `world_size` and the same `staging` directory on a shared filesystem. Each process (which may hold a list of models) scores its share of the chromosomes into the directory and creates no track; once all have returned, one call publishes the tracks:

```python
pm.gtrack_create_from_model(model, prefix="pred_", rank=rank, world_size=world_size,
                            staging="/shared/pred_run")       # in each process
pm.gtrack_create_from_model_finish("/shared/pred_run")       # once, after all of them
```

A process that fails or is killed is run again alone. The finish call refuses to publish until every process has finished with the same arguments (`offset`, `binsize` and `intervals` among them), and creates all the tracks or none.

`gtrack_writer` runs in processes the same way, for predictions that your own code makes: open it in each process with `rank`, `world_size` and `staging`, write the chromosomes that process chose, and publish with `gtrack_writer_finish` once all have ended their block. Which process writes which chromosome is up to the caller. A chromosome is written whole by one process: the finish call refuses two processes that wrote the same one, and a chromosome no process wrote is NaN. With `staging`, `attrs` is read when the process opens the writer.

```python
with pm.gtrack_writer(names, binsize=32, rank=rank, world_size=world_size,
                      staging="/shared/pred_run") as w:          # in each process
    for chrom in chroms[rank::world_size]:                      # any split the caller chooses
        starts, preds = predict(chrom)
        w.write(chrom, starts, starts + 32, preds)
pm.gtrack_writer_finish("/shared/pred_run")                    # once, after all of them
```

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
lib = pm.gintervals_repeat(peaks_2kb, 20)                              # 20 rows per peak, windows of one length
spans = lib.assign(start=lib.start + 100, end=lib.start + 120)         # the span to shuffle in each row
ed = pm.gseq_edit_shuffle(spans, row=lib.index, seed=60427)            # ed["window"]: the peak of each row
x = pm.gseq_extract_edited(lib, ed, onehot=True, device="cuda")
```

**Edits under a virtual track.** The same tables go to `gvtrack_create(..., edits=)`, for a sequence virtual track (`src=None`) or a model: the virtual track then reads the genome with the edits applied, and one `gextract` returns a value, the value on the edited genome and their difference. A table with `chrom` edits the genome; a table with `row` gives each row of the iterator its own edits (`row` is 0-based, `intervalID` in the result is `row + 1`), with the same DataFrame as the intervals and the iterator of the query.

```python
ko = pm.gseq_edit_shuffle(sites, k=2, seed=60427)
pm.gvtrack_create("pred", model, head="ATAC_ES")
pm.gvtrack_create("pred_ko", model, head="ATAC_ES", edits=ko)
pm.gextract(["atac_sum", "pred", "pred_ko", "pred_ko - pred"], peaks, iterator=peaks)

pm.gvtrack_create("pred_lib", model, head="ATAC_ES", edits=ed)           # the library above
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

Positions whose track value is outside the model's breaks (or NaN) have no bin and are drawn from the model's base composition, also with such a `bin_merge`, so train with breaks over the whole range. Without `device`, `pm.gsynth_sample(model, intervals=pm.gintervals_diff(windows, sites))` returns one string per gap, of its length, each starting with `k` bases drawn from that composition. On the device the draws come from torch's generator: a seed gives the same sequences on one device, but not those of the C++ sampler. The model's expressions are evaluated with torch where `gextract_torch` supports them, otherwise by `gextract` on the CPU (`kmer.frac` vtracks, for example). On the CPU, sampling 600 windows of 1 kb 3 times took 0.07 s with the C++ sampler and 0.15 s with torch.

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
