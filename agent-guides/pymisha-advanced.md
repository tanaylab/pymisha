# pymisha - advanced topics

Specialized recipes that aren't part of the everyday flow. Read [`pymisha-core.md`](pymisha-core.md) first for concepts and the common workhorse recipes.

## Contents

- [1. Meta-profile around peak centers](#1-meta-profile-around-peak-centers)
- [2. 2D contact pile-ups](#2-2d-contact-pile-ups)
- [3. Insulation, directionality index, domain borders](#3-insulation-directionality-index-domain-borders)
- [4. Sequence and PWM (motif) tracks](#4-sequence-and-pwm-motif-tracks)
- [5. Bulk import and export](#5-bulk-import-and-export)
- [6. Training data for sequence models (`pymisha.ml`)](#6-training-data-for-sequence-models-pymishaml)
- [6b. Values and batches on a GPU (torch)](#6b-values-and-batches-on-a-gpu-torch)
- [6c. Edited sequences for model interpretation (torch)](#6c-edited-sequences-for-model-interpretation-torch)
- [6d. Models and functions as virtual tracks](#6d-models-and-functions-as-virtual-tracks)
- [6e. Virtual tracks on edited sequence (`edits=`)](#6e-virtual-tracks-on-edited-sequence-edits)
- [7. Side topics (pointers)](#7-side-topics-pointers)

## 1. Meta-profile around peak centers

**Goal.** For a peak set, get a `(peak × offset)` signal matrix you can heatmap, row-cluster, or average into a smooth meta-profile.

```python
import numpy as np
import pandas as pd

# 1. Equal-width windows centered on the peak midpoints, in the peaks' row order.
W = 1000
mid = (peaks["start"] + peaks["end"]) // 2
win = peaks.assign(start=mid - W, end=mid + W)
win = pm.gintervals_force_range(win)
win = win[win["end"] - win["start"] == 2 * W]      # drop windows clipped at a chromosome end

# 2. Row i = window i, column j = the 20bp bin starting at -W + 20 * j.
mat = pd.DataFrame(
    pm.gextract_matrix("np.where(np.isnan(epi.k27me3.es), 0, epi.k27me3.es)", win, iterator=20),
    index=win.index, columns=np.arange(-W, W, 20))
profile = mat.mean()
```

The bins start at each window's start, so every row shares the same offset axis (an integer `gextract` iterator would put them on the chromosome's grid, A13).

**Variants.**
- **Multi-track in one pass.** `pm.gextract_matrix(track_names, win, iterator=20)` returns an `(N, L, E)` array, the third axis in the order of `track_names`.
- **Stranded anchors (TSS).** Columns are in genomic order whatever the strand; flip the minus-strand rows to read upstream -> downstream: `minus = (win["strand"] == -1).to_numpy(); mat.loc[minus] = mat.loc[minus].to_numpy()[:, ::-1]`.
- **Pre-aggregated sum (no offset axis).** If you don't need the offset axis, skip the matrix and build a window vtrack: `pm.gvtrack_create("v", track, "sum", sshift=-W, eshift=W)`, then `pm.gextract("v", intervals=peaks, iterator=peaks)`.
- **Argmax-recenter first.** When peak centers are coarse, refine via the `groupby + idxmax` recipe in pymisha-core §4.6 before building the windows.

**Avoid:**
- `(peaks["start"] + peaks["end"]) / 2` - float division yields non-integer centers. Always `// 2`.
- Forgetting to wrap the signal column with `"np.where(np.isnan(...), 0, ...)"` inside the extract expression.
- Building the offset axis from a `distance.center` vtrack on 1bp centers - `distance.center` is NaN wherever the bin center is outside a source interval, so every bin but the center's comes back NaN.
- Rebuilding the windows with `pm.gintervals()` - it sorts them, so row `i` of the matrix is no longer peak `i` (A14b).

## 2. 2D contact pile-ups

**Goal.** From a 2D contact track (Hi-C / capture-HiC), build a feature-pair contact density matrix - e.g. CTCF × CTCF, enhancer × promoter - stratified by genomic distance.

**Build a 2D pair iterator.** `pm.giterator_cartesian_grid(intervals1, expansion1, intervals2, expansion2, min_band_idx, max_band_idx)` produces a 2D iterator over the cartesian product of two 1D intervals sets. `expansionN` is a sorted list of offsets from each interval's center, and consecutive values are bin edges: `[-1000, 1000]` gives one 2kb bin per center, `np.arange(-1000, 1001, 200)` ten. A single number is an error.

Self-pair (CTCF × CTCF) restricted to a cis off-diagonal band - the common case. `intervals2=None` makes it a self-pair, which is the form that supports `min_band_idx` / `max_band_idx`:

```python
sites = pm.gintervals_load("intervs.ctcf_peaks")

it = pm.giterator_cartesian_grid(
    intervals1=sites,  expansion1=[-1000, 1000],
    intervals2=None,   expansion2=None,           # None: same as expansion1
    min_band_idx=1, max_band_idx=len(sites))    # cis-only, off-diagonal
```

`min_band_idx` / `max_band_idx` restrict the pairs by `idx1 - idx2`, the difference of the two sites' indices - `1, len(sites)` is "off-diagonal cis only", `1, 1` is "adjacent sites", `0, 0` is "each site with itself". Give both as integers or neither (`None` or `np.inf` for one of them is an error). With `idx1 > idx2` the first axis holds the later site, so these pairs lie below the diagonal (`start1 > start2`). **Constraint:** band-index filtering requires `intervals2=None`. For an explicit pair of two different intervals sets (`sites_x` × `sites_y`), pass `intervals2=sites_y` and omit `min_band_idx` / `max_band_idx` - the band filter is unavailable in that mode.

**Aggregate contacts in the 2D window per pair.**

```python
pm.gvtrack_create("obs", src="hic.es.score", func="area")

pair_mat = pm.gextract("obs", intervals=pm.gintervals_2d_all(), iterator=it,
                       band=(1000, 100_000_000))   # exclude near-diagonal trivial contacts
```

`band=(d1, d2)` keeps the contacts with `d1 <= x - y < d2` (`x` on the first axis): `(1000, 1e8)` keeps those at least 1kb below the diagonal, where the grid above puts its pairs. A negative band, `(-1e8, -1000)`, is the triangle above the diagonal and would drop nearly all of them. The scope is `gintervals_2d_all()`: the grid as `intervals=` too is an error when two sites are closer than the window. The `band=` arg is a 2D-specific feature of `gextract` / `gscreen` / `gdist`.

**Per-axis distance binning** (asymmetric feature pile-up). Use the explicit-pair iterator (two different intervals sets, no band filter):

```python
sites_x = pm.gintervals_load("intervs.ctcf_peaks")
sites_y = pm.gintervals_load("intervs.global.tss")
grid = list(range(-1000, 1001, 200))
it_pair = pm.giterator_cartesian_grid(
    intervals1=sites_x, expansion1=grid,
    intervals2=sites_y, expansion2=grid)        # no band_idx in explicit-pair mode

# Signed offset of each bin from the nearest center: `distance` to 1bp + strand centers.
def centers(x):
    m = (x["start"] + x["end"]) // 2
    return pm.gintervals(x["chrom"], m, m + 1, strand=1)

pm.gvtrack_create("dx", src=centers(sites_x), func="distance")
pm.gvtrack_iterator("dx", dim=1)
pm.gvtrack_create("dy", src=centers(sites_y), func="distance")
pm.gvtrack_iterator("dy", dim=2)

dist_breaks = grid                          # one bin per grid step
obs_breaks = [0, 1, 2, 5, 10, 20, 50, 100]  # obs per pair-bin; values above the last are not counted
h = pm.gdist("dx", dist_breaks,
             "dy", dist_breaks,
             "obs", obs_breaks,
             intervals=pm.gintervals_2d_all(), iterator=it_pair,
             include_lowest=True)
# Collapse the obs-value axis to (dx, dy) mean obs, weighting each obs-bin by
# its midpoint (not its lower edge) and dividing by the total count per cell:
mids = (np.asarray(obs_breaks[:-1]) + np.asarray(obs_breaks[1:])) / 2
mat = np.apply_along_axis(lambda w: np.sum(w * mids) / max(np.sum(w), 1),
                          axis=2, arr=h)
```

**A region, or many windows, as matrices (`gextract_matrix`).** For a heatmap of a region or a stack of equal-size windows (loops, pile-ups), take the cells as an array instead of pivoting gextract rows:

```python
pm.gvtrack_create("obs", src="hic.es.obs", func="area")
region = pm.gintervals_2d("chr1", 100_000, 300_000, "chr1", 100_000, 300_000)
m = pm.gextract_matrix("obs", region, iterator=(5000, 5000))[0]   # (40, 40): m[i, j] is bin i of axis 1, bin j of axis 2
stack = pm.gextract_matrix("obs", it, iterator=(200, 200))        # (N, 10, 10): each window of the pairs above, all of one size
```

Values are gextract's with `iterator=(w, h)`, cell by cell; cells start at each window's corner, so windows off the `(w, h)` grid work too. `band=` as in gextract; cells outside the band are NaN. A cell without data: 0 for `area`, `exists`, `size`, NaN for `weighted.sum`, `avg`, `min`, `max` and the bare track. Both triangles come from the track (imported contacts are stored both ways, so a square region on the diagonal is symmetric). Windows may be cis or trans, rectangular, unsorted or overlapping. Element-wise expressions only. Width and height must be multiples of `w` and `h`: for a whole chromosome, round its end down. hg38 Micro-C chr21, one process: a 20 Mb x 20 Mb region at 5 kb (16M cells) in 6 s and 0.8 GB (3.3 GB for gextract and a pivot); 5,000 windows of 41 x 41 cells in 8 s (68 s for one gextract per window).

**Materialize a 2D track from a contacts text file.**

```python
pm.gtrack_2d_import_contacts("hic.cell_a", "Cell A Hi-C contacts",
                             contacts="/path/to/contacts.txt",
                             fends="/path/to/redb.fends",
                             allow_duplicates=False)
```

For pre-scored rectangle outputs (shaman `.score` files), `contacts=` accepts a list of file paths.

`contacts=` also takes 4DN `.pairs` files (plain, gzipped or bgzipped, as pairtools and the 4DN portal write them), read directly: each line is one contact of value 1 at (pos1 - 1, pos2 - 1), and `min_mapq=30` keeps the lines whose `mapq1` and `mapq2` are both at least 30. With `fends=` as well, each read is assigned to a restriction fragment end (the rule of the old `sampair2adj.pl`) and the contact lies at the two fends; this needs the `strand1` and `strand2` columns.

**Banded export of a contact map (`gextract_2d_to_npy`).** For model targets, or any per-bin work near the diagonal of every chromosome, write the cis map once instead of `gextract`-ing blocks by hand:

```python
pm.gvtrack_create("obs", src="hic.es.obs", func="area")              # contacts per cell
pm.gextract_2d_to_npy("obs", 2048, 512, "run/contacts")              # <chrom>.npy (n_bins, 512) float32 + metadata.json
a = np.load("run/contacts/chr1.npy", mmap_mode="r")                  # a[i, d]: bins i and i + d, d = 0 the diagonal
```

Values are gextract's for `iterator=(2048, 2048)` with `band=(1 - 512 * 2048, 2048)`, the band that holds columns 0 to 511 whole (for tracks and unshifted 2D vtracks, the same as any band holding the cell); only the upper triangle (`start2 >= start1`) is stored, NaN past the chromosome end. Raw values, no distance normalization. With up to 16 processes the track files of each chromosome are read ahead of it (off with `PYMISHA_DISABLE_READAHEAD=1`); no `gtrack_prefetch` needed. mm10, four Hi-C tracks, cold: about 36 min for the genome in 4 processes, 25 min in 32.

**`gtrack_2d_create` for sparse rectangles from Python.** `rects` is a frame of 2D intervals with an `obs` column, e.g. `pair_mat` above when no two sites are closer than the window (its rectangles must not overlap):

```python
rects_with_value = rects.assign(value=rects["obs"])
pm.gtrack_2d_create("hic.derived", "Per-rectangle scores",
                    intervals=rects_with_value, values=rects_with_value["value"])
```

**Raw contacts of a region.** `pm.gextract("hic.es.score", pm.gintervals_2d("chr21", 30_000_000, 31_000_000, "chr21", 30_000_000, 31_000_000))` returns the track's objects in the block (the track is its own iterator), reading only the parts of the track that hold them. Many intervals far apart on one chromosome pair go in one call: 2,000 random 100 kb squares of chr19 of an hg38 Hi-C track (100 million points) take 0.2 s. `gextract(..., file=)`, `gquantiles`, `gsummary`, `gcis_decay`, `gdist`, `gscreen`, `gpartition` and `glookup` of a bare 2D track (or a vtrack of one) stream whole chromosome pairs, and all but `gquantiles`, `gsummary` and `gcis_decay` also an element-wise expression of 2D tracks such as `"t * 2"` or `"t1 > t2"` (not one whose value depends on other rows, such as `"t - np.mean(t)"`): 9 s and 0.3 GB for `gcis_decay` of that pair.

**Avoid:**
- 2D iterator without `min_band_idx` / `max_band_idx` when you only care about cis - the implicit "everything" scope is much slower.
- `gtrack_2d_create` with overlapping rectangles - 2D tracks expect non-overlapping cells.
- Forgetting `band=(-X, -Y)` on cis extracts - the near-diagonal dominates the signal numerically.
- Per-axis offsets from `distance.center` vtracks on the sites - NaN for every grid bin whose center lies outside a site. Note that `distance` measures to the nearest center, which near clustered sites can be a neighbor's.

## 3. Insulation, directionality index, domain borders

**Goal.** From a 2D track of contact counts (as `gtrack_2d_import_contacts` writes, not a track of scores), build 1D per-bin scores of local TAD structure - *insulation* (low at a TAD border, high inside) and the *directionality index* (whether a bin contacts more upstream or downstream) - then call borders and domains.

**Insulation track.** `gtrack_2d_gen_insu_track` writes a Dense track with one value per bin of `res` bp: `log2(ins / (big + 10))`, where `ins` sums the contacts across the bin (one end up to `scale` bp before the bin's end, the other up to `scale` bp after its start) and `big` the contacts of the square `[start - scale, end + scale)` around it, both without the contacts within `min_diag_d` of the diagonal. It reads each chromosome's contacts once, the chromosomes in parallel. Bins with no contact across them are NaN. `ignore_below` is that of the lab's Hi-C scripts (see its docstring).

```python
pm.gtrack_2d_gen_insu_track("hic.es.obs", 100_000, 1000, min_diag_d=1000,
                            new_track="hic.es.ins_100k")
# replicates: their contacts are summed into the same windows
pm.gtrack_2d_gen_insu_track(["hic.es.rep1", "hic.es.rep2"], 100_000, 1000,
                            new_track="hic.es.pool_ins_100k")
```

**Borders and domains.** Take the threshold from the track's own distribution: borders are the bins below it, domains the bins above it or without a value. Both are `gscreen` calls, so adjacent bins merge and each valley comes back as one interval; pass the bin size of the insulation track as `iterator`.

```python
threshold = pm.gquantiles("hic.es.ins_100k", percentiles=0.1).iloc[0]
valleys = pm.gtrack_2d_get_insu_borders("hic.es.ins_100k", threshold, iterator=1000)
domains = pm.gtrack_2d_get_insu_doms("hic.es.ins_100k", threshold, iterator=1000)
```

**One border per valley.** A valley below the threshold spans several bins; keep the bins that are the minimum of their neighborhood:

```python
W = 100_000
pm.gvtrack_create("ins_min", src="hic.es.ins_100k", func="min", sshift=-W, eshift=W)
borders = pm.gscreen("hic.es.ins_100k == ins_min & hic.es.ins_100k < threshold",
                     iterator=1000)
```

`threshold` is read from the caller's variables, as any name of an expression that is not a track. The bins at the ends of a chromosome have few contacts across them, so their insulation is low too: leave out the borders there.

**Multi-scale insulation.** TAD sizes vary; one track per scale:

```python
for scale in (50_000, 100_000, 200_000, 500_000):
    name = f"hic.es.ins_{scale // 1000}k"
    if not pm.gtrack_exists(name):
        pm.gtrack_2d_gen_insu_track("hic.es.obs", scale, 1000, new_track=name)
```

**Directionality index.** Count the contacts of each bin with the `W` bp before it and with the `W` bp after it. A 2D track takes a 2D iterator: one square on the diagonal per bin, `[s, e) x [s, e)`, and 2D `weighted.sum` vtracks shifted from it (an integer `iterator=` over a 2D track is an error). `weighted.sum` sums the counts of a contacts track; `area` would count each contacted position once.

```python
def contact_counts(track, W, res, min_diag=1_000):
    """Per bin of size res: the contacts with the W upstream of it ("up") and with the W
    downstream of it ("dn"); the contacts closer than min_diag to the diagonal left out."""
    windows = {                        # sshift1, eshift1, sshift2, eshift2 from [s, e) x [s, e)
        "up": (-W, -res, 0, 0),
        "dn": (0, 0, res, W),
    }
    for name, (s1, e1, s2, e2) in windows.items():
        pm.gvtrack_create(name, src=track, func="weighted.sum")
        pm.gvtrack_iterator_2d(name, sshift1=s1, eshift1=e1, sshift2=s2, eshift2=e2)
    bins = pm.giterator_intervals(intervals=pm.gintervals_all(), iterator=res)
    diag = pm.gintervals_2d(bins["chrom"], bins["start"], bins["end"],
                            bins["chrom"], bins["start"], bins["end"])

    def counts(band):
        return pm.gextract(list(windows), intervals=pm.gintervals_2d_all(), iterator=diag, band=band)

    # one triangle (x <= y: the track holds each cis contact twice, as (x, y) and (y, x)),
    # minus the band next to the diagonal
    far, near = counts((-2 * W, 1)), counts((-min_diag, 1))
    prof = far[["chrom1", "start1", "end1"]].set_axis(["chrom", "start", "end"], axis=1)
    for name in windows:
        prof[name] = far[name].fillna(0).to_numpy() - near[name].fillna(0).to_numpy()
    return prof

W, res = 100_000, 20_000
prof = contact_counts("hic.es.obs", W, res)
prof["di"] = (prof["dn"] - prof["up"]) / (prof["dn"] + prof["up"] + 1)   # > 0: leans downstream
pm.gtrack_create_dense("hic.es.di_100k", "Directionality index, 100kb",
                       prof[["chrom", "start", "end"]], prof["di"], res)
```

The near-diagonal band is taken off with a second extract because a band that ends at 0 or below also shrinks each diagonal square to its part inside the band before the shifts apply, which moves the edges of the windows (by `min_diag` + 1 bp for one that ends at `-min_diag`); a band that ends at 1 leaves the square as it is.

**Avoid:**
- An integer `iterator=` (or a 1D scope) with a 2D vtrack - a 2D track needs a 2D iterator such as the diagonal squares above.
- A sum over one square window around each bin as "insulation" - it measures coverage, not insulation; `gtrack_2d_gen_insu_track` divides the contacts across the bin by those around it.
- A score track (shaman scores) as the source - the ratios need contact counts.
- One band for the triangle and the near-diagonal together (`band=(-2 * W, -min_diag)`) - it moves the edges of the windows by `min_diag` + 1 bp (see above).
- A single hardcoded scale - TAD sizes vary; multi-scale is the lab norm.
- Computing DI without normalizing by `(up + dn + 1)` - raw difference scales with chromosome-arm coverage.
- Calling borders directly from `ins < threshold` without the local-min constraint - every bin in a deep valley qualifies, inflating border counts.

## 4. Sequence and PWM (motif) tracks

**Goal.** Extract genome sequence under intervals, score PSSMs on the fly via vtracks, and persist motif energies as tracks when reuse warrants it.

**Before writing string-level sequence code, check `gseq_*`.** pymisha ships a sequence-manipulation family - `gseq_extract`, `gseq_rev`, `gseq_comp`, `gseq_revcomp` (reverse / complement / both), `gseq_kmer` / `gseq_kmer_dist` (kmer counting / distance), `gseq_shuffle` (shuffles keeping exact k-mer counts), `gseq_pwm` / `gseq_pwm_edits` (direct PWM scoring on character strings), and motif file readers (see "Motif file readers" below). Reach for these before hand-rolling reverse complement / kmer scans / PWM scoring in plain Python.

**Extract sequence.**

```python
seqs = pm.gseq_extract(intervals)
# List of strings, one DNA string per row. Reverse-complements when
# intervals["strand"] == -1; positive strand if `strand` is absent.
```

For 2D intervals frames, returns paired sequences (one per axis).

**Sequence-content vtracks.** Built-in `seq.GC500_bin20`, `seq.CG_500_mean`, etc. For custom windows, build `kmer.frac` / `kmer.count` vtracks. The `kmer` argument is a **single** k-mer string (e.g. `"G"`, `"CG"`, `"GATC"`); to count two or more, build one vtrack per k-mer and combine in the expression:

```python
pm.gvtrack_create("g_frac", None, "kmer.frac", kmer="G", sshift=-250, eshift=250)
pm.gvtrack_create("c_frac", None, "kmer.frac", kmer="C", sshift=-250, eshift=250)
pm.gextract("g_frac + c_frac", intervals=peaks, iterator=peaks, colnames=["gc_w"])

# Palindromic / strand-explicit k-mer: pass strand=1 (or -1) to avoid double-counting.
pm.gvtrack_create("cg_frac", None, "kmer.frac", kmer="CG", strand=1)
```

`src=None` selects the genome sequence as the source. Optional kwargs: `strand` (0 = both, default; 1 / -1 = stranded), `extend` (True by default, scan past iterator bin edges so a k-mer straddling the boundary still gets counted). `kmer.frac` divides by the anchors whose k-mer fits: all L of an interval of length L with `extend=True`, L-k+1 with `extend=False` (twice that with `strand=0`).

For ephemeral analyses, the two-vtrack-plus-expression form above is fine; for tracks you'll reuse, materialize via `gtrack_create` over a kmer vtrack.

**Motif file readers.** pymisha can read PSSMs from HOMER, JASPAR, and MEME motif files - useful when you don't have a separate motif-database package installed: `pm.gseq_read_homer(file)`, `pm.gseq_read_jaspar(file)`, `pm.gseq_read_meme(file)`. Each returns a dict of motif id -> probability matrix (a DataFrame with columns `A`, `C`, `G`, `T`), and each matrix plugs straight into the `pssm=` kwarg of `gvtrack_create`.

**PWM kwargs - direct or as a dict.** pymisha takes PWM / kmer parameters as **direct keyword arguments** on `gvtrack_create`: `pssm=`, `prior=`, `bidirect=`, `strand=`, `extend=`, `score_thresh=`, `max_edits=`, `max_indels=`, `direction=`, `score_min=`, `score_max=`, `kmer=`. Since 0.15.0 they can also go in a `params` dict, as R misha's `params = list(pssm = ..., prior = ...)`, but not both ways in one call (an error).

**PWM vtrack semantics.** A PWM vtrack scans the source sequence with sliding windows of width `nrow(pssm)`. Per-window score = log-likelihood under the PSSM relative to a uniform background (modulated by `prior`). Different funcs aggregate the per-window scores differently:

| `func` | What it returns per iterator bin | Aggregation across windows |
|---|---|---|
| `"pwm"`     | log-sum-exp of all window scores in the iterator interval | LSE (soft sum) |
| `"pwm.max"` | the maximum window score in the iterator interval. Under `bidirect=True` each window's score is itself the LSE over the two strands - see the bidirect table below | best-window |
| `"pwm.max.pos"` | the **1-based** position of the best-scoring window's first base, measured in bp from the start of the scanned region. **Sign carries strand** when `bidirect=True`: `+pos` = best window is on the forward strand, `-pos` = reverse strand. With `bidirect=False` the value is always positive. | argmax |
| `"pwm.count"` | number of windows with score ≥ `score_thresh` (**required** - see below) | count above threshold |
| `"pwm.edit_distance"` | min #edits to raise (`direction="above"`) or disrupt (`direction="below"`) the best-window score across `score.thresh` | search over edit budget |
| `"pwm.edit_distance.lse"` | same but LSE of windows, not the max | LSE-based |
| `"pwm.edit_distance.pos"` / `"pwm.edit_distance.lse.pos"` | 1-based position of an edit in the optimal edit set; exactly "the most impactful single edit" only when one edit suffices. Same sign-by-strand convention as `pwm.max.pos` when `bidirect=True` | argmax over edit positions |
| `"pwm.n_mutations"` | number of single-base substitutions that each *independently* bring a window across `score_thresh`; `0` if already met, `NaN` if no single edit suffices | max across windows |

**`score_thresh` is mandatory for `pwm.count`** (and for `gseq_pwm(mode="count")`), with no default. A PWM score is a log-likelihood, so its usable range depends entirely on the PSSM, the `prior` and any spatial weights - a threshold of 0 counts nothing for any realistic matrix, and a threshold far below the matrix's minimum counts every window. Calibrate first: run the same scan with `pwm.max` (or `gseq_pwm(mode="max")`) over the intervals you care about, look at the score range, and pick a threshold inside it.

**Edit-distance knobs.** `direction="above"` (default) finds the minimum edits to *raise* the score across `score_thresh` - "how close is this site to becoming a hit". `direction="below"` finds the minimum edits to *disrupt* an existing hit - "how robust is this site"; with `bidirect=True` both readings of a window must end up below the threshold and one substitution changes both, so the search runs over the two readings at once (and gseq_pwm_edits reports the window as its forward reading). `max_edits` caps the total budget (exhaustive search for `max_edits <= 2`, greedy heuristic for `max_edits >= 3`). `max_indels` allows insertions / deletions in addition to substitutions. `score_min` / `score_max` clip the per-window score range before the edit search to keep the optimization bounded. With `bidirect=True`, an edit's effect is evaluated against both strands and the better orientation is kept.

The iterator-bin width and the **PSSM width** interact. With `iterator=20` and a 12bp PSSM, every 20bp bin contains 9 candidate windows (offsets 0..8 within the bin). With `iterator=1`, each bin contains a single window.

For a score at every base, extract the region extended by `len(pssm) - 1` (clipped at the chromosome end) as `iv_ext`: the first `n` elements (`n` = region length) of `pm.gseq_pwm([...], pssm, mode="scores")[0]` are the same values as the `pwm` vtrack at `iterator=1` over the region, and it is 3x (both strands) to 6x (one strand) faster than `gextract()`. Use `[0][:n]`; the trailing elements are NaN (no full window fits).

**`extend`** (bool, default `True`): when `True`, the scan window is extended by `nrow(pssm) - 1` bp past the *end* of the iterator interval, so a motif whose anchor sits just before the boundary still gets scored without being clipped. (No extension on the start side; the engine only walks anchors forward.) Set `False` only if you specifically want to drop boundary-straddling motifs.

**`bidirect` and `strand` - which strand(s) get scanned.**

The two params interact, and which one wins depends on `bidirect`:

| `bidirect` | `strand` | What the engine actually scans |
|---|---|---|
| `True` *(default)* | *(ignored)* | Both strands at every window position. For `pwm`, `pwm.count` **and `pwm.max`** the per-window score is the LSE of the forward and reverse-complement matches; `pwm.max` then takes the max over those per-window LSEs. A hit in a palindromic window therefore reads `single-strand max + log 2`. Only the `*.pos` funcs take the per-window max instead of the LSE - they have to pick one strand to report in the sign. |
| `False` | `+1` *(default)* | Forward strand only. |
| `False` | `-1` | Reverse-complement strand only. (Positions are remapped back to the original strand's coordinates, so values stay positive and comparable to the forward-strand walk.) |

So `strand` is a no-op while `bidirect=True`. To get strand-resolved hits, you must set `bidirect=False` explicitly. Note also that there is **no `strand=0`** for PWM (that's the kmer convention); the PWM equivalent of "both strands" is `bidirect=True`.

```python
# bidirect=True (default): both strands at every position, LSE-combined
# into the pwm.max score. The .pos value instead picks the better strand and
# carries it in the sign: +pos = forward hit, -pos = reverse hit.
pm.gvtrack_create("ctcf_max", src=None, func="pwm.max",
                  pssm=ctcf_pssm, prior=0.01, bidirect=True)

# Strand-specific: pair two vtracks, strand=+1 / -1, bidirect=False.
# Each .pos is always positive; you know the strand from which vtrack it came from.
pm.gvtrack_create("ctcf_fwd", src=None, func="pwm.max",
                  pssm=ctcf_pssm, prior=0.01, strand=+1, bidirect=False)
pm.gvtrack_create("ctcf_rev", src=None, func="pwm.max",
                  pssm=ctcf_pssm, prior=0.01, strand=-1, bidirect=False)
```

**Position semantics (`pwm.max.pos`, `pwm.edit_distance.pos`).** All `*.pos` values are **1-based** bp offsets *relative to the iterator interval* (after any `gvtrack_iterator()` `sshift` / `eshift` shifts), pointing at the first base of the best window **in forward-strand orientation** - on either strand and under either `bidirect` setting. `pos = 1` means the best window starts at the very first base of the (possibly shifted) iterator interval; the motif occupies `pos .. pos + nrow(pssm) - 1` in forward coordinates in every case. The sign convention above only applies under `bidirect=True`, where it says *which strand won*, not which end you are pointed at; under `bidirect=False` the value is always positive regardless of `strand`. Note the consequence of the LSE/max split above: the window `pwm.max.pos` points at is **not** guaranteed to be the window that produced the `pwm.max` score - `*.pos` is the argmax of the per-position max, `pwm.max` is the max of the per-position LSE, and they diverge whenever the reverse strand contributes enough at a neighbouring position to flip which window wins the LSE. Do not treat `pwm.max` as "the score at `pwm.max.pos`".

Ties break by scan order, which is strand-dependent: `strand=1` (and `bidirect=True`) keeps the most 5' tied anchor and the forward strand wins a tie at the same coordinate, but `bidirect=False, strand=-1` scans a reverse-complemented buffer and so keeps the most 3' tied anchor in forward coordinates. Only windows whose computed (single-precision) scores are equal tie, such as windows of the same bases; two different windows with equal scores in exact arithmetic can differ in the last bits, and then the larger computed score wins wherever it lies.

> **Version caveat.** That uniform convention holds from pymisha 0.12.0. Earlier builds returned a position one less than the 1-based forward start for `strand=-1`, reverse-complemented target coordinates from `pwm.edit_distance.pos`, and a mirrored position from `pwm.edit_distance.lse.pos`. Reading positions off an older build: verify the offset on a planted motif before building spans from it.

`prior` controls the strength of the uniform-background regularizer (smaller = sharper PWM; typical range 0.001-0.05). Tune by AUC on labelled data.

**Materialize a PWM energy track when reuse is warranted.** Preferred path: feed a `pwm` vtrack into `gtrack_create` - composes cleanly with any aggregator and lets you control `iterator`, `prior`, `bidirect`, etc. in one place:

```python
pm.gvtrack_create("ctcf_lse", src=None, func="pwm",
                  pssm=ctcf_pssm, prior=0.01)

pm.gtrack_create("motifs.ctcf",
                 description="CTCF PWM energy (mm10)",
                 expr="ctcf_lse",
                 iterator=20)
```

Standard recipe: **materialize a dense PWM track at 20bp with the `pwm` (LSE) func**, then aggregate over arbitrary regions with `func="lse"` vtracks on top - log-sum-exp composes correctly across bins. There's also a one-shot `pm.gtrack_create_pwm_energy(track, description, pssmset, pssmid, prior, iterator)` for PSSMs stored under `<GROOT>/pssms/`, but the vtrack-then-`gtrack_create` route is more flexible (custom PSSM in `params`, control of `bidirect` / `strand` / `prior`, no `pssms/` directory required) and is the recommended form.

```python
# Re-aggregate a stored LSE track over arbitrary windows:
pm.gvtrack_create("ctcf_region",
                  src="motifs.ctcf",
                  func="lse",
                  sshift=-250, eshift=250)
```

**Background calibration.** `pm.gintervals_random(size, n, chromosomes=..., mask=..., seed=...)` draws `n` fixed-width random intervals - feed to `gseq_extract` for de-novo PSSM training, or score with a PWM vtrack for empirical-quantile calibration.

**Avoid:**
- Aggregating a stored `pwm` (LSE) track with `func="sum"` - LSE doesn't compose under summation. Use `func="lse"`.
- `bidirect=True` when downstream code cares about motif orientation - use paired `strand=+1` / `strand=-1` vtracks.
- Manually reverse-complementing strings from `gseq_extract` to score the opposite strand - the PWM engine handles strand internally.
- Picking `iterator=1` "to be safe" - for most motifs `iterator=10` or `20` with `extend=True` gives the same hits with 10-20× less storage.

## 5. Bulk import and export

**Goal.** Get external data into the pymisha track DB and round-trip tracks back out to standard formats for browser viewing, deposition, sharing.

For the deep version (format chooser across all import paths, pre-import validation for concatenated inputs, post-import sanity protocol, failure-mode lookup) read [`skills/importing-tracks/SKILL.md`](skills/importing-tracks/SKILL.md). The recipes below are the everyday shorthand.

**bigWig / WIG / TSV → dense fixed-bin track.**

```python
pm.gtrack_import("epi.k27me3.es",
                 description="K27me3 ES bigWig (ENCODE ENCSR...)",
                 file="k27me3_es.bw",
                 binsize=20,
                 defval=float("nan"))
```

`gtrack_import` auto-dispatches on extension (`.bw`, `.wig`, `.bed`, `.txt` / `.tsv`) and on the PAR1 magic of a Parquet file (one value column; use `pm.gtrack_import_parquet()` for several).

**Model predictions (or any values computed chromosome by chromosome) → Dense tracks.** `gtrack_writer` takes one `write()` per chromosome, with a column per track, so only one chromosome is in memory. The tracks appear together when the block ends; if it raises, nothing is created and tracks being overwritten stay as they were. Values that do not follow the track's bins are averaged by overlap; Inf is written as NaN; a chromosome never written is NaN. `values` may be a torch tensor on any device (GPU predictions): it is copied to the host one column at a time, so do not `.cpu()` the whole genome yourself.

```python
with pm.gtrack_writer(["pred.atac", "pred.rna"], binsize=32, overwrite=True,
                      attrs={"model": "run12"}) as w:
    for chrom, starts, preds in predict_by_chrom():      # preds: (n_bins, 2)
        w.write(chrom, starts, starts + 32, preds)
```

Across processes or nodes (a Slurm array, `torchrun`), give each process `rank=`, `world_size=` and the same `staging=` directory and let it write the chromosomes it chooses, each chromosome by one process only; then call `pm.gtrack_writer_finish(staging)` once. It refuses to publish until every rank has ended its block with the same arguments, refuses a chromosome written by two ranks, and creates all the tracks or none. A failed or killed rank is run again alone. `gtrack_create_from_model` takes the same three arguments, with `gtrack_create_from_model_finish`.

**BED-style read intervals (Python DataFrame) → pileup track in one call.** `gtrack_create_dense(..., func="coverage")`: bin value = `sum(value_i * overlap_i / binsize)` = average per-base signal in the bin. With `values=np.ones(len(reads))`, this is a ChIP-seq-style pileup in a single call:

```python
import numpy as np

pm.gtrack_create_dense("atac.es",
                       description="ATAC ES pileup",
                       intervals=read_intervals,
                       values=np.ones(len(read_intervals)),
                       binsize=20,
                       defval=0,
                       func="coverage")
```

Preferred path for any read-intervals-in-Python source.

**10x scATAC fragments + a cell table → one cut-site track per cell type / metacell.** One pass over the file, no per-group temporary files; the file must be sorted by chromosome (10x files are), no tabix index needed. Same values as the lab's mcATAC recipe: cut sites at `start-1` and `end-1`, counted per bin, no smoothing, no normalization. Tracks are `<prefix>.<group>_cutsite` plus `<prefix>.pooled_cutsite`; group names are lowercased and sanitized.

```python
res = pm.gtrack_import_fragments("atac.pbmc", "atac_fragments.tsv.gz",
                                 cells[["barcode", "cell_type"]], binsize=20)
res["groups"]   # group, track, n_cells, cells_found, n_fragments, n_cut_sites
# normalize at read time: track / n_cut_sites (also stored as a track attribute)
```

`signal="midpoint"` counts one point per fragment, `floor((start-1 + end-1) / 2)`; `signal="fragment"` uses the whole span `[start-1, end)`, as the mean number of fragments over the bases of each bin (`fragment_value="coverage"`, the same values as `gtrack_import_mappedseq(paired=True)`) or the number of fragments touching the bin (`fragment_value="count"`). `length_breaks=[120, 150, 250]` splits every group by fragment length `end - start` into `_lt120`, `_120_150`, `_150_250`, `_ge250` tracks (attributes `min_length`, `max_length`; column `length_class` in `res["groups"]`):

```python
pm.gtrack_import_fragments("atac.pbmc", "atac_fragments.tsv.gz", cells[["barcode", "cell_type"]],
                           signal="fragment", length_breaks=[120, 150, 250])
# atac.pbmc.t_cell_fragment_lt120, ..., atac.pbmc.pooled_fragment_ge250
```

Barcodes must be spelled as in the file (`AAAC...-1`); `skipped_barcode` and `cells_found` in the result show a bad join. Several libraries: one call per file with its own prefix, then sum with a track expression.

**Mapped reads from a BAM, SAM, or tab-delimited file.**

```python
pm.gtrack_import_mappedseq("atac.es",
                           description="ATAC ES read coverage",
                           file="atac_es.bam",   # BAM auto-detected; SAM / .txt.gz also accepted
                           pileup=200,
                           binsize=20,
                           remove_dups=True)
```

BAM files are auto-detected by bgzip magic bytes and read by pymisha itself - `samtools` is not needed, and a truncated or corrupt BAM is an error. For SAM or gzipped SAM inputs, pass `cols_order=None` explicitly. For tab-delimited inputs, pass `cols_order=(seq_col, chrom_col, coord_col, strand_col)` (1-based). Chromosome names are matched through the alias chain (`chr1` ↔ `1`, `M` ↔ `MT`), as in R misha. SAM / BAM `POS` is 1-based and each read is placed at its 0-based 5' base (a reverse read at its rightmost aligned base, from the CIGAR); unmapped, secondary, QC-failed and supplementary records are skipped, and `min_mapq` drops low-MAPQ records. `paired=True` with a `binsize` imports paired-end fragments: from the proper pairs of a SAM / BAM (`cols_order=None`), or from a fragment file (chrom, start, end in columns 1-3, e.g. a 10x `fragments.tsv.gz`). `file` may also be a named pipe carrying SAM or text.

**Per-fragment 2D contacts → 2D track.**

```python
pm.gtrack_2d_import_contacts("hic.cell_a",
                             description="Cell A Hi-C",
                             contacts="contacts.txt",
                             fends="redb.fends",
                             allow_duplicates=False)
```

**Export a track to bigWig / bedGraph.** For UCSC browser uploads, GEO depositions, sharing with collaborators on non-misha stacks:

```python
pm.gtrack_export_bigwig("epi.k27me3.es",
                        file="k27me3_es.bw",
                        intervals=pm.gintervals_all(),
                        iterator=20)

pm.gtrack_export_bedgraph("epi.k27me3.es",
                          file="k27me3_es.bg",
                          intervals=peaks,                       # subset to a region set
                          iterator=20,
                          name="K27me3 ES (peaks only)")         # track header line
```

Many tracks to bigWig: pass the list and a directory (or a list of paths, needed for expressions). `workers=` exports that many at a time, each in a forked process; one call per track in a loop runs them one after another. The files are the ones single calls write; a track that fails does not stop the others, and the call then raises a `RuntimeError` naming each failed track.

```python
pm.gtrack_export_bigwig(pm.gtrack_ls("^pred\\."), "bigwigs/", workers=8)   # bigwigs/<track>.bw
```

**Export a 2D contact track to cooler (`.cool` / `.mcool`).** For HiGlass, cooltools, or a collaborator's cooler pipeline; needs h5py (`pip install "pymisha[cool]"`):

```python
pm.gtrack_2d_export_cool("hic.es", "hic_es.cool", 10_000)                 # one bin size
pm.gtrack_2d_export_cool(["hic.es.rep1", "hic.es.rep2"], "hic_es.mcool",  # tracks summed
                         [1000, 2000, 5000, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000])
```

A pixel is the sum of the point values in it (a `weighted.sum`), whole genome, cis and trans, upper triangle only: each contact of a `gtrack_2d_import_contacts` track counts once. Counts are int32 when every value is a whole number, float64 otherwise. `func=` gives the pixels another 2D virtual track function: `"area"` (the number of contacts, whatever their values), `"avg"`, `"min"`, `"max"`, `"exists"`. A `.mcool` name gets HiGlass's `resolutions/<binsize>` layout; every bin size must be a multiple of the smallest. Balancing weights are not computed: run `cooler balance` on the result.

**Import a contact matrix from cooler.** One rectangle per non-zero pixel, cis and trans, both triangles; a 2D rectangles track, not points:

```python
pm.gtrack_2d_import_cool("hic.es_10k", "ES Hi-C, 10 kb", "hic_es.mcool", binsize=10_000)            # counts
pm.gtrack_2d_import_cool("hic.es_10k_bal", "ES Hi-C, 10 kb, balanced", "hic_es.mcool", binsize=10_000,
                         balance=True)                # count x weight x weight; the weights are cooler balance's
```

`avg` over a pixel is its count. `weighted.sum` weights by area: divide it by `binsize ** 2` for the sum of the counts. Chromosomes the database does not have are an error unless `skip_unknown_chroms=True`. `gpileup` and `gtrack_2d_export_cool` need points: when the read pairs are available, import the `.pairs` file with `gtrack_2d_import_contacts` instead.

**Persist provenance at import.** Pass `attrs={"source": ..., "date": ...}` to `gtrack_import` (or `pm.gtrack_attr_set` post-import) so the track survives someone trying to reproduce your analysis a year later.

**Copy a track between databases.** `pm.gtrack_copy(src, dest=None, db=None, overwrite=False)` copies a track from the *active* trackdb to `db` (another trackdb on disk), preserving indexed-format files, attributes, and metadata. `dest=None` keeps the same name in the destination; pass a list of `src` names with `dest` as a namespace prefix to copy many at once. Useful for staging tracks from a personal trackdb to a shared one, or for promoting a derived track from a project-local trackdb (attached via `gdataset_load`) into the main `<GROOT>`. Distinct from `gsetroot` (which only switches which DB is *active*) and `gdataset_load` (which *attaches* a secondary DB read-only).

**Avoid:**
- `gtrack_import` without `binsize` for a continuous-signal source - resulting bin grid may not align with the rest of your trackdb.
- `gtrack_import_mappedseq` without `remove_dups=True` for ChIP / ATAC - PCR duplicates inflate per-bin counts.
- Pre-converting BAM to SAM manually before calling `gtrack_import_mappedseq` - BAM is auto-detected and read directly.
- Per-chromosome `multiprocessing` + `pd.concat` + `gtrack_create_sparse` to build a coverage track from a BAM - `gtrack_create_dense(..., func="coverage")` does it in one call.

## 6. Training data for sequence models (`pymisha.ml`)

`pm.gsplit_chroms` and `pm.gsample_*` give chromosome splits and window samplers; `from pymisha import ml` gives a batch-level dataset on top of `gextract_windows`. No torch needed except for `ml.torch_loader`. Do not write your own per-window `Dataset.__getitem__` around `gextract_windows`: a call has a fixed cost (about 7 ms + 0.3 ms per track and chromosome touched), so one window per call gives about 100 windows/s where batched calls give thousands.

```python
from pymisha import ml

split = pm.gsplit_chroms(val=["chr8", "chr10"], test=["chr9", "chr18"])   # or folds=8 (balanced by bp)
split.train, split.val, split.test, split.to_dict()                       # ChromSplit.from_dict() restores

tiles = pm.gsample_tiles(524_288, stride=174_762, chroms=split.train, exclude=gaps, max_n_frac=0.1)
rand = pm.gsample_random(50_000, 2048, chroms=split.train, exclude=blacklist, seed=60427)
neg = pm.gsample_matched(peaks, n_per=1, bins=20, chroms=split.train, exclude=blacklist)  # GC-matched; + gc column

ds = ml.WindowDataset({"peak": peaks, "neg": neg}, tracks={"atac": "atac_sum"},
                      width=2048, binsize=32, batch_size=64, shuffle=True, split=split)
x, y, meta = ds[0]      # one item = one batch: x (64, 4, 2048) uint8, y (64, T, 64) float32, meta DataFrame
ds.set_epoch(3)         # order of the windows = f(seed, epoch); same batches in any process
ds.spec.to_json("run/data_spec.json")   # records the definitions of the virtual tracks too
ds = ml.WindowDataset.from_spec("run/data_spec.json", windows)   # creates them and rebuilds the dataset

loader = ml.torch_loader(ds, num_workers=4)   # DataLoader(batch_size=None), forked workers
for x, y, meta in loader: ...
```

| Function | Returns | Notes |
|---|---|---|
| `pm.gsplit_chroms(val, test, folds, seed, chroms)` | `ChromSplit(train, val, test, folds)` | Default chromosomes: no underscore in the name (`_random`, `_alt`, `_fix`, `chrUn_`), not `Un*`, not `chrM`/`MT`. With `folds=k`, `val`/`test` are fold numbers (default 1 and 0). |
| `pm.gsample_tiles(width, stride, chroms, exclude, max_n_frac)` | intervals | Whole windows from 0; `max_n_frac` reads every tile's sequence (hg38: 16,607 tiles of 524 kb in about 40 s, 1.43M tiles of 2 kb in 14 s). |
| `pm.gsample_random(n, width, chroms, exclude, seed)` | intervals | `gintervals_random` up to the chromosome ends, seeded on any genome. |
| `pm.gsample_matched(intervals, n_per, match="gc", bins, chroms, exclude, seed, max_n_frac=0.1)` | intervals + `gc` | Equal-width input; background does not overlap the input, is drawn with replacement, and is at most `max_n_frac` N. hg38, 10,000 windows of 2 kb: 1.5 s. |
| `ml.WindowDataset(intervals, tracks, width, binsize, signal_width, batch_size, shuffle, seed, drop_last, prefetch, split, *, targets, samples_per_region, pad, shift_max, reverse_complement, strand_pairs, shift_tracks, rank, world_size)` | `ds[i] -> (x, y, meta)` | `ds.intervals`, `ds.dropped`, `ds.spec`, `len(ds)` batches. `ml.WindowDataset.from_spec(spec, intervals, **overrides)` rebuilds one from a saved spec. |
| `ml.torch_loader(ds, num_workers, **kw)` | `torch.utils.data.DataLoader` | Tensors for `x`, `y`; `meta` stays a DataFrame. |

Things to know:

- **Windows are snapped to the bin grid.** With tracks, each window's centre moves left by less than `binsize` so the signal window starts on a multiple of `binsize` (sequence window moves with it). `meta[["chrom", "start", "end"]]` is what was read; `pm.gextract_windows(meta[["chrom","start","end"]], ...)` reproduces the batch.
- **Off-chromosome windows are dropped at construction** (`ds.dropped`), not per batch, so every batch but the last is full.
- **Augmentation is the dataset's**: `samples_per_region` (random crops of each region each epoch), `shift_max` (the sequence moves, the signal stays), `reverse_complement` (half the windows flipped), `pad` (keep chromosome overhangs: zero bases, NaN bins). The draws are f(seed, epoch, window), the same in every worker; call `set_epoch`. Variants are not applied. Strand -1 rows are reverse complemented as in `gextract_windows`, and with every flip the two tracks of each `strand_pairs` pair are swapped.
- **A bin size per track**: `binsize={"atac": 32, "cage": 1}` reads each track at its own bin size and `y` is then a dict of one array per bin size (`y[32]`, `y[1]`); `shift_tracks` names the tracks whose signal window moves with the sequence shift, for labels that follow the bases.
- **Several ranks**: `rank=`/`world_size=` give each process of a data-parallel run a disjoint share of each epoch, the whole epoch between them (batch counts differ by at most one). `drop_last=True` gives every rank the same number of batches: each reads `n // world_size` windows, the last `n % world_size` of the epoch's order left out, as `DistributedSampler(drop_last=True)` does.
- **Multitasking is turned off around each extraction** by the dataset itself (and restored), so it is safe in any fork pool; `torch_loader` workers also set it off.
- **Order with workers**: batches are the same for any `num_workers`, their order is not (batches of one `prefetch` group stay in one worker). `num_workers=0` gives the plain order.
- **`set_epoch` before iterating; no `persistent_workers=True`** (workers are forked per pass and would keep the old epoch).
- **`gdb_init` and `gvtrack_create` before `torch_loader`**: workers inherit them by fork. Expressions cannot use Python variables of the caller.
- **Cold files dominate the first epoch on NFS**: each batch asks the kernel for all its pages at once (about 2 ms per window and track in one process, 13 ms without), but an epoch over many windows is faster after `pm.gtrack_prefetch(tracks)` (or `pm.gtrack_prefetch(tracks, pm.gintervals(split.train))`), or from a local `pm.gdb_subset`. hg38, 5 tracks of 400 MB not read lately, 16,384 windows, 16 workers: epoch 17 s, or 4 s prefetch + 2 s epoch.
- hg38, 2 kb, 5 tracks, batch 64, warm: `torch_loader` gave 6,064 windows/s with no workers, 13,424 with 4 and 25,670 with 16, on a shared node (`dev/benchmarks/results/ml_hg38.json`).
- Genome-wide tiles with many tracks: write the targets once with `pm.gextract_to_npy` and pass the directory as `targets=`; `tracks` then names its columns, and for a float32 export of the same expressions the batches equal those read from the tracks (bins the chromosome covers in part are NaN). The `.npy` directory only, not a `.zarr` group. With several bin sizes (`binsize` dict), pass one export per bin size (`targets=["run/t32", "run/t1"]`, `tracks` required); `shift_tracks` come from targets only at bin size 1.
- Contact maps (Hi-C) as targets: `contacts="run/contacts"` (a `gextract_2d_to_npy` directory) adds a 4th item, `x, y, meta, maps = ds[i]`, the `(B, n, n)` float32 map of each sequence window (`n = width // bin_size`, which must divide `width`). Windows are moved so the sequence window starts on the contact bins and the signal window on the track grid (error if both cannot hold); flips reverse both axes; a shift moves the map by the shift rounded to whole bins (half a bin or less: no move). NaN beyond the export's band and for bins partly or wholly off the chromosome.
- `ds.spec` holds each virtual track's `gvtrack_info` definition (a model or function source: name only, with no definition), so `from_spec` needs no code to recreate them; specs from 0.36 and earlier still load, without virtual tracks.

## 6b. Values and batches on a GPU (torch)

`pm.gextract_torch(expr, intervals, iterator, device=..., dtype=..., cache_dir=..., threads=...)` returns a dict of tensors (`chrom` as an index into `gintervals_all()`, `start`, `end`, `intervalID`, one float64 tensor per expression) in gextract's row order; `pm.gextract(..., device="cuda")` returns gextract's DataFrame. `pm.GpuWindows(targets, binsize, seq="uint8"|"2bit"|None, dtype, device, cache_dir, threads)` serves `(x, y)` training batches from `.batches(intervals, batch_size, shift, rc, crop, strand_pairs, seed, epoch, mask)`; `.extract()` is `gextract_torch` on its device.

- torch is imported on the first call only; `import pymisha` stays torch-free.
- Supported: Dense, Sparse and Array tracks; vtracks avg/sum/min/max/nearest/stddev/quantile/exists/size/first/last/lse/sample/weighted.sum, the `*.pos.abs`/`*.pos.relative` positions (max, min, first, last, sample), global.percentile(.min/.max) on Dense tracks, `gvtrack_array_slice` slices, intervals-source vtracks distance/distance.center/distance.edge/coverage/neighbor.count, all with shifts and filters; the sequence vtracks pwm/pwm.max/pwm.max.pos/pwm.count (with `spat_*`), kmer.count/kmer.frac, masked.count/masked.frac and potts/potts.max/potts.max.pos/potts.count with shifts (no filter); numpy functions in expressions. Anything else (2D, `dim`, the pwm edit-distance family, potts.max `max_edits > 1`, an intervals source with a value column, `band`) raises; fall back to `gextract`. Distance ties with different answers, and filtered nearest on Sparse/Array windows without an unmasked value, are computed on the CPU.
- pwm, pwm.max, potts and the two-strand potts.max and potts.count agree with gextract within float rounding; pwm.count, pwm.max.pos, potts.max.pos and the one-strand potts.max and potts.count are exact. lse is exact on Dense tracks; on Sparse and Array tracks it differs more the more values a window holds (about 3e-6 relative at 3,000 values, 3e-5 at 12,800): gextract adds them one at a time in single precision, as R misha does, the device in double.
- The same `device=` on `gscreen`, `gsummary`, `gquantiles`, `gdist`, `gcor`, `glookup`, `gpartition`, `gtrack_create`, `gextract_matrix` and `gextract_windows`: values are computed and reduced on the device, the return value is the CPU one. `gextract(device=)` also takes `file=`, `intervals_set_out=` and `intervals_join=`. `vars` may hold only numbers; variables of the caller are not read (so gpartition, gcor, glookup and gtrack_create, which have no `vars`, cannot use any). `START`/`END` work, `CHROM` raises. `gsegment` has no `device=`.
- Differences from the CPU: sums (gsummary's Sum/Mean/Std dev, gcor) agree within float64 rounding; gquantiles and gcor "spearman" are exact (all values held and sorted on the device: about 32 bytes per value for gquantiles, 40 per pair for gcor, at the peak), where the CPU samples beyond `CONFIG['max_data_size']`. Otherwise `CONFIG['max_data_size']` limits results as on the CPU.
- Tracks stay in device memory between calls and are re-read when their files change. A track is loaded whole (all chromosomes, whatever the scope): a 1 bp Dense track of hg38 is 12 GB in float32. When a new track does not fit, the tracks kept from earlier calls are dropped first; `pm.gpu_clear()` frees them all.
- `gsynth_sample(device=)` samples one position of every window per step: fast for many short windows, far slower than the CPU for long ones (10 windows of 1 Mb: 213 s on an A10 against 0.3 s). `gseq_extract_edited` on a device needs about 23 bytes per output base (800 M bases fit in 24 GB): split larger calls by rows.
- `dtype="float16"` refuses tracks with values past 65504; use `"bfloat16"` or `"float32"`. It keeps about 3 digits, and values below about 3e-8 become 0.
- On CUDA: numpy functions in expressions and divisions can differ from the CPU in the last bit; min/max over a window with both 0 and -0 can return either zero; avg/sum over many values can differ from the CPU in the last bit, and under a filter also between runs. On either device the numpy functions that are not exactly rounded (`np.exp`, `np.log`, `np.sin`, `np.tanh`, `np.power`, `**` and the like) can differ from numpy's in the last bits of a double, and on torch's CPU device so can `np.sqrt` and `** 0.5` (torch does not round them exactly there).
- `GpuWindows` windows: one width, a multiple of `binsize`, starting on the bin grid (targets are precomputed genome-wide at `binsize`). The shift moves the sequence only.
- `.batches(..., mask=held_out)` reads the bases inside those intervals as N in every batch (also after shift and rc); targets are not masked. `gseq_onehot(mask=)` and `gseq_extract(mask=)` do the same on the CPU.
- One genome copy per device: `GpuWindows(seq="uint8")`, `gseq_extract_edited` and pwm vtracks of `gextract_torch` share it; `seq="2bit"` keeps its own (shared among 2bit GpuWindows).
- quantile is exact here; gextract samples windows of more than `CONFIG['max_data_size']` values, so the two can differ there.

## 6c. Edited sequences for model interpretation (torch)

`pm.gseq_extract_edited(intervals, edits, anchor="left", maps=False, onehot=False, pad=False, mask=None, device=...)` returns windows with edits applied as a tensor: `(n, L)` uint8 codes (A=0, C=1, G=2, T=3, other 4), or float32 `(n, 4, L)` with `onehot=True`. Edits are DataFrames (one edit per row, column `row` = output row), joined with `pd.concat`:

```python
ed = pd.concat([pm.gseq_edit_implant(1, pos, "TGACTCA"),        # write over the bases (substitution, motif)
                pm.gseq_edit_insert(2, pos, "ACGT"),            # insert before pos
                pm.gseq_edit_delete(3, pos, pos + 10),
                pm.gseq_edit_transplant(4, pos, pos + 20, src),  # copy of other intervals; strand -1 = reverse complement
                pm.gseq_edit_revcomp(5, pos, pos + 20),
                pm.gseq_edit_shuffle(6, pos, pos + 20, k=2, seed=60427)])
x = pm.gseq_extract_edited(window.iloc[[0] * 7], ed, onehot=True, device="cuda")    # row 0 is unedited

ism = pm.gseq_edit_ism(windows, 352, 672)        # 3 substitutions per position, one output row each
x = pm.gseq_extract_edited(windows.iloc[ism["window"]], ism, device="cuda")
```

- One window per output row: repeat a window (`iloc`) once per variant. `gseq_edit_ism` returns the `window` column for that.
- Positions are chromosome coordinates for interval windows, offsets for windows given as strings or `(n, L)` codes.
- Edits of one row must not overlap (raises). An insertion at the start of another edit is allowed; insertions at one position apply in the order of the DataFrame.
- The window length is fixed. With insertions, deletions or transplants of another length, `anchor` (`"left"`, `"right"`, `"center"` or a position per row) is the position that stays in place; `maps=True` returns `ref_pos` and `edit_id` (0-based position in the edits DataFrame) per output base.
- A `strand` of -1 or "-" in the windows reverse complements the row after editing; edit positions, implanted sequences and the anchor names stay genomic (plus strand). Windows must lie inside their chromosomes, or pass `pad=True` for N past the ends (tiles at a chromosome's edges).
- `mask=` (intervals) reads those genome bases as N, for held-out regions a model must not see. It covers every base taken from the genome (windows, transplant sources, revcomp and shuffle spans), not sequences you give. Pass the same `mask=` to `gseq_edit_ism`, whose substitutions would otherwise reveal the hidden base.
- Payloads are strings: a consensus, `pm.gseq_pwm_sample(pssm, n)`, `pm.gsynth_sample(model, intervals=...)` (Markov background), `pm.gseq_shuffle`. `pm.gsynth_sample(..., device=)` samples whole windows with torch and returns codes on the device; keep sites with `mask_copy=` (the gaps between them are sampled, any length), and a `bin_merge` mapping every bin of each dimension to one bin (`[{"from": (-np.inf, np.inf), "to": value}]`) samples every window from that cell.
- Batches of a long table: slice the DataFrame and renumber `row` from 0 (`e.assign(row=e["row"] - lo)`).
- For whole-genome FASTA edits use `ggenome_implant` / `ggenome_transplant`.
- Score the codes on the device: `pm.gseq_pwm(x, pssm, mode=...)`, `pm.gseq_kmer(x, kmer)`, `pm.gseq_potts(x, model)` take an `(n, L)` tensor of codes (not the one-hot) and return tensors on its device, equal to the same call on the decoded strings (code 4 = N). `mode="scores"` gives an `(n, L)` float32 tensor; `return_strand=True` gives `(pos, strand)` tensors. Strings with `device=` are scored on the device too (gaps with `skip_gaps` raise).

## 6d. Models and functions as virtual tracks

`gvtrack_create` takes a sequence model or a plain function as `src`. A model is run on the windows the query needs, at query time, so its predictions sit next to stored tracks in one `gextract`, `gscreen`, `gsummary`, `gquantiles`, `gdist`, `gtrack_create` or `gextract_variants`, with no prediction track written first. pymisha imports no model code and no torch; it reads a few attributes and calls `score`.

A model is any object with:

| Attribute | Meaning |
|---|---|
| `seq_len` | input window in bp |
| `bin_size` | bp per output bin |
| `track_names` | head names, the last axis of the output |
| `score(codes)` | `(n, seq_len)` int8 numpy codes (0..3 = A, C, G, T; 4 = N or past a chromosome end, as `gseq_extract_edited`) to `(n, bins, len(track_names))` floats for the central `bins * bin_size` bp; or a dict by head name, `(n, bins)` for a profile head and `(n,)` for a head with one value per window (every output bin of the window carries it) |
| `stride` | optional: bp between the output spans of successive windows; default the whole output span |
| `offset` | optional: bp where the first output span starts on each chromosome on a fixed-bin iterator (tgseq2f's `tile_offset`); default 0 |
| `bins` | optional: the number of output bins, a positive integer; `score` is then never called to learn it, and an output with another count is an error. A head with one value per window, shape `(n,)`, says nothing about the count and is repeated over the declared bins, so a wrong count is not noticed there. |
| `batch_size` | optional: most windows per `score` call; default 64 |
| `cache_key` | optional: any hashable value; with it the outputs are kept in memory for the session (see the cache, below) |

If `score` has a parameter named `heads` that can be passed by keyword (not positional-only, and `**kwargs` alone does not count), it gets the names of the heads the query reads: an array return must hold exactly those, in that order; a dict must hold them and may hold others, which are ignored. Without `bins` (or with None), one call learns the bin count, on an all-N window, once per model object; it asks for every head. Reverse-complement averaging, and anything else inference does per window, is the model's job inside `score`: pymisha scores each window once.

```python
class Scorer:                         # wraps a trained network
    seq_len, bin_size = 524_288, 32
    track_names = ["CTCF_ES", "ATAC_ES"]
    stride = 32_768
    batch_size = 8

    def score(self, codes, heads):
        ...                           # codes -> network (fwd + rc averaged) -> (n, bins, len(heads))

model = Scorer()
pm.gvtrack_create("ctcf_obs", "chip.ctcf.es", func="sum")
pm.gvtrack_create("ctcf_pred", model, func="sum", head="CTCF_ES")
pm.gvtrack_create("atac_pred", model, func="sum", head="ATAC_ES")
res = pm.gextract(["ctcf_obs", "ctcf_pred", "atac_pred"], peaks, iterator=peaks)  # the same windows serve both heads

# Centre-two-bins readout at the summits (64 bp centred on a 1 bp interval); other shifts,
# so its windows are not those of ctcf_pred
pm.gvtrack_create("ctcf_summit", model, func="avg", head="CTCF_ES", sshift=-32, eshift=31)
pm.gextract("ctcf_summit", summits, iterator=summits)

# Genome-wide prediction track: the values whole-genome inference would write
pm.gtrack_create("seq.IQ.borzoi.mm10.rf524k_CTCF_ES", "Borzoi CTCF ES prediction", "ctcf_pred", iterator=32)

# Variant effects from a VCF (single-base substitutions only)
snv = pm.gintervals_import_vcf("eqtl.vcf")
acgt = ["A", "C", "G", "T"]
snv = snv[snv["ref"].str.upper().isin(acgt) & snv["alt"].str.upper().isin(acgt)]   # N, "." and multi-allelic rows are refused
eff = pm.gextract_variants("ctcf_pred", peaks, variants=snv, iterator=peaks)    # None when no variant falls in a peak's windows
if eff is not None:
    eff["delta"] = eff["ctcf_pred.alt"] - eff["ctcf_pred.ref"]
```

Where the windows go:

- **Fixed-bin iterator (or none; a model alone iterates its `bin_size`).** Output spans start at the chromosome origin and step by `stride`, as whole-genome inference places them, so a bin gets the same value whatever the query's scope. With `stride` smaller than the span, a bin covered by several windows takes the one whose centre is nearest. Only the windows the scope needs are run. `offset=` (default: the model's `offset`, else 0) starts the first span at that position instead, as inference with tgseq2f's `tile_offset` (a multiple of `bin_size` smaller than the stride); the bins before it have no value, as the last bin cut by the chromosome end. `gtrack_create_from_model` takes the same `offset=`.
- **Intervals iterator.** Each interval (after the shifts) gets one window centred on it if it is no longer than `stride`, else several stepping by `stride` symmetrically about its centre. Bins are counted from the centre. `offset` is not used.
- `func` and `sshift` / `eshift` then read the bins as for any value source: `sum` over a peak, `avg` over the centre bins. `avg` of a log head is the mean of the logs (the model's `value_scale` is not read).
- `head=` picks one name of `track_names` (required with more than one head); `stride=` overrides the model's stride for one virtual track (a multiple of `bin_size`, no larger than the output span).
- Virtual tracks on the same model object, with the same stride, shifts and offset, share its windows in a query: each window is scored once (in batches of `batch_size`) for all their heads. Create one virtual track per head, not one model per head. A row longer than `stride` gets several windows.

Things to know:

- **N is 4**, as in `gseq_extract_edited`, so one `score` serves both. `np.eye(4)[codes]` fails on it; `np.eye(5)[codes][..., :4]` gives N an all-zero column.
- **Size.** A query that needs more than 20,000,000 output bins of one head runs in pieces of at most that many, with the values of one run: `gextract` (also with `file=`), `gscreen`, `gsummary`, `gquantiles`, `gdist`, `gtrack_create` and the functions built on `gextract` (`gintervals_summary`, `gintervals_quantiles`, `gbins_summary`, `gbins_quantiles`, `gpartition`, `gsample`, `gcor`, `glookup`, `gtrack_lookup`, `gintervals_mapply`, `gextract_matrix`, `gextract_to_npy`). In pieces, `gsummary`'s Sum, Mean and Std dev agree with one run to float64 rounding; `gquantiles` is exact while the values (not NaN) number at most `CONFIG['max_data_size']`, beyond that a sample with a warning. Refused over the cap instead: `device=`, `gtrack_smooth`, a virtual track with a filter, iterator intervals that overlap after the shifts, and one iterator interval (or one bin of the iterator) that alone needs more than the cap. `gextract` without `file=` holds its whole result: for a genome-wide 32 bp model (about 97 million bins on hg38) read many times or shared, write a track with `gtrack_create` once and read that.
- **Overlapping iterator intervals** (after the shifts) are evaluated in Python in one process; a model's `func` is then one of avg, mean, sum, min, max, nearest, stddev, std, first, last, exists and size, and a model takes no filter there (a function source does).
- **Statistics over rows in an expression** (`np.mean(START)`, `np.max(m)`) are over the batch of rows evaluated at once, not the query (A14f); a query in pieces starts new batches at each piece.
- **`device=`** and `gextract_torch` take model sources. Codes still reach `score` as numpy; a torch tensor that `score` returns on the query's device is used there without a copy.
- **The cache of model outputs.** A model with a `cache_key` attribute has its outputs kept in host memory for the session, per window and head, by the window's base codes. A later query scores only windows whose sequence was not scored before for the heads it reads: another `func`, shifts or iterator, or one more `edits=` table over the same loci, costs forward passes only for what is new. Only the heads a query reads are stored, so the first query of another head scores the windows again. With a `cache_key` the outputs go to host memory (and with `device=` back to the device), so a model that returns CUDA tensors keeps them on the device only without one. Give every wrapped network one: `cache_key = (checkpoint_path, rc_average, precision)`. It must change whenever the output for given codes would change, including weights changed in place (fine-tuning the same object); otherwise stale values come back with no error. Models with equal `cache_key`, `seq_len`, `bin_size` and number of output bins share entries. A model without `cache_key` is not cached. `pm.CONFIG["model_cache_size"]` is approximately the memory it may take, in bytes: the arrays held plus an estimate of 450 bytes per window and head for keys and bookkeeping (default 1 GB; a whole number, `1e9` is accepted; least recently used first out; a lower value applies from the next query of a model; 0 switches it off and empties it). `pm.gvtrack_cache_clear()` empties it. Queries run in pieces (over the bin cap) neither read nor fill it.
- **Function sources**: `f(intervals)` gets `chrom`, `start`, `end` (after the shifts) and returns one float per row, in row order (1D array, Series or one-column DataFrame); `func` must be omitted or `"avg"`. It may be called several times per query on subsets of the rows, so a row's value must not depend on the other rows.

`gextract_variants` with a model source:

- **Explicit `variants=`** (`chrom`, 0-based `start`, `ref`, `alt`, each one of A, C, G, T; `gintervals_import_vcf` output after keeping those rows): each row is scored on the windows its interval gets as an intervals iterator, `.ref` unedited and `.alt` with the substitution, so the difference is the variant's effect alone. Unless the expression has other sequence virtual tracks, a row pairs with the variants inside its input windows.
- **`variants=None`** is in-silico saturation mutagenesis of the row itself: every alternative base at every base of the row's interval after the shifts. With a sequence virtual track (a PWM, a k-mer count) in the same expression, the bases are those that track reaches instead, which can lie past the model's row. Each substitution is scored on all the row's windows, about `3 x L x L / stride` window evaluations for a row of `L` bp, so keep rows about one stride long (`iterator=<stride>`).
- A function source needs a parameter named `variants` with a default that can be passed by keyword: it is called as `f(rows)` for `.ref` and `f(rows, variants=df)` for `.alt`, `df` row-aligned with `rows` and holding `chrom`, `start`, `ref`, `alt`.
- A row's windows that do not hold the substitution are taken from the reference run, and with a `cache_key` the windows scored earlier in the session are not scored again.
- A virtual track created with `edits=` (§6e) is refused by `gextract_variants`.

## 6e. Virtual tracks on edited sequence (`edits=`)

`gvtrack_create(..., edits=table, anchor="center")` makes a virtual track read the genome with edits applied. It works for the sequence virtual tracks (`src=None`: the pwm, edit distance, kmer, masked and potts functions) and for models (§6d), so one `gextract` holds observed signal, a prediction, the prediction on an edited genome and their difference. No torch is needed except for shuffle edits.

```python
ko = pm.gseq_edit_shuffle(sites, k=2, seed=60427)         # intervals in, a table with chrom out

pm.gvtrack_create("pred",    model, func="sum", head="ATAC_ES")
pm.gvtrack_create("pred_ko", model, func="sum", head="ATAC_ES", edits=ko)
pm.gvtrack_create("ctcf_ko", None, "pwm.max", pssm=ctcf, edits=ko)
res = pm.gextract(["atac.es", "pred", "pred_ko", "pred_ko - pred", "ctcf_ko"], peaks, iterator=peaks)
```

The table comes from the `gseq_edit_*` functions (§6c), joined with `pd.concat`. Called with intervals (`gseq_edit_implant(sites, seqs)`, `gseq_edit_insert(sites, seqs)`, `gseq_edit_delete(sites)`, `gseq_edit_transplant(sites, source)`, `gseq_edit_revcomp(sites)`, `gseq_edit_shuffle(sites, k=2)`) they return a table with `chrom`: edits of the genome.

- Positions are chromosome coordinates on the plus strand. Edits of one chromosome must not overlap (an insertion at the start of another edit is allowed).
- The bases an edit writes are A, C, G, T or N (either case); anything else is a `ValueError`.
- The table is turned into bases when the virtual track is created: transplant sources are read and shuffles are drawn once, so every window and every query sees the same bases. To redraw, create the virtual track again. A shuffle without a seed is drawn anew by each `gvtrack_create` (with a warning): two virtual tracks made from one unseeded table, such as two heads of the knock-out, read different bases. Give `seed=` whenever a table goes to more than one virtual track. A seeded shuffle equals the one `gseq_extract_edited` makes from the same table only with `device="cpu"`.
- An edit that keeps the length writes each base in the case of the reference base it replaces (so `masked.*` see the same mask); bases of a length-changing edit are upper case.
- **Cost.** Only what touches an edit is computed again. For a model, `pred_ko` next to `pred` costs the reference windows plus about `(seq_len + edit length) / stride` windows per isolated edit. A sequence virtual track is scanned as without edits.
- **Function sources** (§6d) apply the edits themselves, because pymisha cannot know what a function reads. The function needs a parameter named `edits` with a default (else `ValueError` at `gvtrack_create`) and is called as `f(intervals, edits=df)`: `df` has `row`, `chrom`, `start`, `end`, `op` (`"seq"`), `seq`: for each interval of that call (`row` is its 0-based position) the edits that meet or touch it (and, for an interval that meets a deletion, the edits within reach of the bases removed, which the deletion brings into it), as the bases written in place of `[start, end)` (transplants read and shuffles drawn already); an edit that meets several intervals appears once per interval. `anchor=` is passed only if the function has an `anchor` parameter. The table is what `gseq_extract_edited` takes: `pm.gseq_extract_edited(intervals, edits, anchor=anchor)` gives the edited codes when the intervals have one length (its windows must); a function called on intervals of several lengths makes its own windows and sets `row` itself. Without `edits=` the function is called as before. With a `row` table (below) each interval of a call gets the edits of its iterator row; `row` in `df` is still the position in that call.
- **Refused:** `edits=` on a function without an `edits` parameter or on a source that does not read sequence (track, intervals, value table); `anchor=` without `edits=`; `gextract_variants` over a virtual track with edits; `device=` / `gextract_torch` with a sequence virtual track with edits (`NotImplementedError`). A model virtual track with edits works with `device=`.

**Edits that change the length (`anchor`).** `anchor` is `"center"` (default), `"left"`, `"right"` or `None`. Note that `gseq_extract_edited` defaults to `"left"`. With a name, the rule of `gseq_extract_edited` is applied to each piece of sequence the virtual track reads: one input window for a model; for the other sequence virtual tracks the iterator interval after the shifts plus what the function reads past its ends. The anchor is that piece's left end, right end or middle. So:

- A piece that touches no edit reads the reference, wherever the edits are. An insertion upstream does not shift it.
- Values are reported by position in the piece: a model bin or a `pwm.max.pos` is at the coordinates the same column has without edits. On the anchor's side of the edit those are reference positions; beyond it the bases have moved by the length change.
- Neighbouring pieces each anchor on themselves, so on a bin-size iterator the values near a length-changing edit do not come from one coordinate system. For one consistent picture of a locus, read it as one interval (one window for a model).
- `anchor=None`: nothing moves. An edit replacing `[s, e)` by `m` bases writes over `[s, s + max(e - s, m))`: an insertion of `k` bases overwrites the `k` bases after it, a deletion of `k` bases is filled by the `k` bases that follow. The widened spans must not overlap.

**Libraries (a table with `row`).** For many edited versions of each locus, repeat the iterator rows and give each row its own edits:

```python
lib = pm.gintervals_repeat(peaks, 20)                              # 20 rows per peak; lib["window"] is the peak
spans = lib.assign(start=lib.start + 100, end=lib.start + 120)     # the span to shuffle in each row
ed = pm.gseq_edit_shuffle(spans, row=lib.index, k=2)               # a table with row, no chrom
pm.gvtrack_create("pred_lib", model, func="sum", head="ATAC_ES", edits=ed)
res = pm.gextract(["pred", "pred_lib", "pred_lib - pred"], lib, iterator=lib)
```

- `row` is the 0-based position of a row of the iterator, as the builders number rows. `intervalID` in the result is 1-based: the edits of row `r` are in the rows with `intervalID == r + 1`.
- A row is read with its own edits only; positions are coordinates on the row's chromosome.
- Guards, checked at each query: the iterator must be an intervals DataFrame and the query's intervals must be that same DataFrame (`gextract(expr, lib, iterator=lib)`) or one with the same rows in the same order; every `row` must index it. Only `gextract` applies a row table, and not with `device=`: every other function raises `ValueError` (`gsummary`, `gquantiles`, `gdist`, `gscreen`, `gextract_matrix`, `gtrack_create`, ...).
- The table is turned into bases at each query (a row's chromosome is known only then), so bad bases and overlapping edits of a row are reported at the query. The seed of an unseeded shuffle is fixed when the virtual track is created and the bases are drawn from it at each query, so the same iterator always gives the same bases; another virtual track made from the same unseeded table gets another seed.
- A model virtual track with a row table is evaluated per row in Python in one process, also when the rows do not overlap, with the `func` list and the no-filter rule of overlapping iterator intervals (§6d). The windows of repeated rows that touch no edit are scored once, with or without a `cache_key`.
- Edits far from the row they address give a warning (they usually mean rows numbered wrongly): check the row numbering. A row with a deletion gets no such warning, as the deletion can bring far edits into what the row reads.
- A file written with `file=` has no `intervalID`; its rows are in the order of the result returned without `file=`.

**All bins of windows you place (`gseq_model_score`).** A model virtual track centres its windows on what the query reads and gives one value per row. When the window itself is the unit (a library of edited sequences for training a student model, or reading a bin that is not at the centre), use `out = pm.gseq_model_score(model, windows, edits=None, anchor="center", heads=None)`: `windows` are intervals exactly `model.seq_len` long (past a chromosome end they read as N; strand -1 is refused), and `out` is a host numpy array `(len(windows), bins, len(heads))` with every output bin of every head (`heads=None`: all of `model.track_names`, else the names given, in that order). `edits` is a `gseq_edit_*` table: with `row` (`pm.gseq_edit_implant(sites, seqs, row=...)`) row `r` edits `windows.iloc[r]`, so repeat a window (`pm.gintervals_repeat`) for several versions of it; with `chrom` it edits the genome under every window. Overlap, case, shuffle and `anchor` rules are those above, with the anchor taken on each window. Windows are scored in batches of `model.batch_size`, and a model with a `cache_key` reads windows scored before from the cache (§6d). Do not compute the output's coordinates by hand: `iv = pm.gseq_model_intervals(model, windows)` gives them, one interval per window in the same order, and `pm.gextract_matrix(track, iv, iterator=model.bin_size)` the track in the same bins (`pad=True` if a window may pass a chromosome end; the intervals are not cut). `per_bin=True` gives one interval per bin with `window_idx` and `bin_idx`, and `pm.gseq_model_info(model)` a dict of `seq_len`, `bins`, `bin_size`, `output_span`, `left_crop`, `right_crop`, `track_names`. `pm.gseq_model_observed(model, windows, tracks, pad=False)` returns tracks in the model's bins as `(len(windows), bins, n_tracks)`, and `pm.gseq_model_to_intervals(model, windows, values, heads=names)` turns such an array, or predictions, into the per-bin table with one column per name (nothing is saved).

Without windows or a database: `pm.gseq_model_score(model, sequences=seqs)` takes a list of `model.seq_len` DNA strings or an `(n, seq_len)` int8/uint8 code array. For a stream that should not be held in memory, `for out in pm.gseq_model_score_iter(model, iterable, heads=None)` takes strings or 1D code rows (not both), and yields `(batch, bins, heads)` per `model.batch_size` rows in input order; errors, also about the model, are raised at iteration.

## 7. Side topics (pointers)

These have full conventions outside this guide.

**Methylation tracks (WGBS / PBAT / RRBS).** The lab convention is a four-suffix family per sample - `<sample>.cov`, `.meth`, `.unmeth`, `.avg`. For per-region methylation, the rule is `sum(meth) / sum(cov)` from the *count* tracks - **never** `mean(.avg)`, which is biased by low-coverage CpGs and undefined where `cov = 0`. The `.avg` track is for per-CpG views (heatmaps, scatter plots), not region-level aggregation.

The hand-rolled equivalent is one `func="sum"` vtrack per `.meth` and `.cov`, then `pm.gextract(["meth_v / cov_v", "cov_v"], ...)` and an explicit NaN-fill on `.cov`. The full bismark `.cov.gz` → quartet recipe is documented in [`skills/importing-tracks/SKILL.md`](skills/importing-tracks/SKILL.md).

**New genome bootstrap.** Three layers, from low-level to convenience:

- `pm.gdb_create(groot, fasta, db_format="indexed")` - write directory structure and index chromosomes from a FASTA. It creates no annotation: `genes_file=`, `annots_file=` and `annots_names=` are accepted, as in R, but ignored without a warning. Add gene sets with `gdb_install_intervals`, or from a file of your own with `gintervals_import_genes` + `gintervals_save`.
- `pm.gdb_install_intervals(groot, source, sets=..., prefix=..., ...)` - install / refresh annotation interval sets into an existing groot from an upstream source. Only `ucsc`, `ucsc-hub` (UCSC GenArk hub) and `ncbi` recipes provide annotations: `local` and `s3` recipes raise `ValueError`, `manual` raises `NotImplementedError`. `sets=` is a whitelist (default `("genes", "rmsk", "cgi", "cytoband")`); `prefix` lets you namespace alternative versions.
- `pm.gdb_build_genome(name, path=..., registry=..., sets=..., ...)` - top-level convenience: builds an assembly end-to-end from a registry entry (sequence from `ucsc`, `ucsc-hub`, `ncbi`, `s3`, `manual` or `local`), then runs `gdb_install_intervals` when `sets=` is given. The bundled registry builds hg19, hg38, mm9, mm10, mm39, rn6, rn7, dm6, ce11, sacCer3 and danRer11 from UCSC's whole-genome `<asm>.fa.gz`, keeping every contig (`_random`, `chrUn_`, alt) under its UCSC name. For hg19/hg38/mm9/mm10/mm39, `pm.gdb_create_genome(name)` downloads a prebuilt database instead and is faster.

**Cold track files on a file server.** Scans ask the kernel ahead (`WILLNEED`) for the pages each buffer reads of Dense tracks, `sum`/`avg` vtracks of them (intervals or fixed-bin iterator) and the sequence (`gseq_extract`, `gseq_onehot`, `gextract_windows`): about 2 ms per interval and track cold on NFS instead of 13 to 17 ms, about 0.5 µs per interval and track when cached; scans along a chromosome are left to the kernel; 2D tracks are read ahead a 160 KB chunk of the file at a time, further along when all of a region is scanned; `PYMISHA_DISABLE_READAHEAD=1` turns it off. `pm.gtrack_prefetch(tracks, intervals=None, threads=32)` reads whole files of tracks (Dense, Sparse, Array, 2D; per-chromosome or indexed) into the machine's page cache with parallel reads (about 1 s per 400 MB) and returns the bytes read; it holds no data. With `intervals`: Dense tracks in the overlapped bins (4 MB blocks), Sparse/Array in the touched chromosomes, 2D in the pairs of 2D intervals or every pair of 1D intervals' chromosomes. Use it before a scan along whole chromosomes or work that reads more than a few hundred intervals per track, on tracks not read lately (hg38, 5 x 400 MB: single-process `gextract` of the genome 83 s cold vs 5 s + 1 s; with multitasking 12 s vs 5 s + 0.7 s). The cache is per machine: run it on the node that does the work.

**Shipping part of a database.** `pm.gdb_subset(path, tracks=..., intervals=..., chroms=..., link=False)` writes a self-contained database (same format as the current one) with the chosen tracks, interval sets and chromosomes, sequence included, and returns its path. Use it to rsync a slice to a node that cannot see the lab file server, e.g. `pm.gdb_subset("/scratch/hg38_slice", tracks=["atac.*", "tn5bias"], chroms=["chr21", "chr22"])`, then `pm.gdb_init("/scratch/hg38_slice")` there. `tracks` / `intervals` take names or shell-style patterns. With `chroms`, Dense, Sparse and Array tracks are cut to the kept chromosomes; a 2D track raises `ValueError` (keep all chromosomes to copy one). `path` must not exist or be empty.

- `pm.gdb_install_intervals(..., naming="tgdb")` stores the sets under the Tanay lab database names (`intervs.global.tss`, `.exon`, `.utr3`, `.utr5`, `.rmsk`, `.rmsk_line` and the other classes, `.cgi`, `.cytoband`); only the names change, not the columns. As in R misha, `cgi` has `name`, `length`, `cpgNum`, `perCpg`, `perGc` and `obsExp` after the coordinates, and `cytoband` has `name` (the band) and `stain`. In both namings the RepeatMasker sets are named as in R misha: `<prefix>rmsk` and one `<prefix>rmsk_<class>` per class of the file, the class in lower case and a trailing `?` written as `_qmark` (`rmsk_line`, `rmsk_dna_qmark`), with the columns `strand` (1 / -1), `name`, `class` and `family` (missing when the class has no family) after the coordinates. `sets=(..., "blacklist")` adds the ENCODE blacklist (not in the default sets) as `<prefix>blacklist`, or `ENCODE.blacklist` with `naming="tgdb"`: from `blacklist=<BED path or URL>`, else downloaded from Boyle-Lab/Blacklist for `ucsc` recipes of hg19, hg38, mm10, dm3, dm6, ce10, ce11.
- `pm.gdb_install_gc_track(groot, track="seq.G_or_C")` (or `gdb_build_genome(..., gc_track=True)`) - builds the per-base G-or-C track from the sequence, no download. It is Sparse like the lab's: a 1 bp interval of value 1 at each G or C, so use the `sum` virtual track function for the G+C count of a window. About 25 GB for hg38.
- `pm.gdb_install_redb(groot, re_seq, mapab_track=None, redb_dir=None, *, overwrite=False)` - the restriction fragments of one enzyme, given by its palindromic site (`"GATC"`): the lab's old redb text files in `<groot>/seq/redb` (`GATC.fends` is the `fends=` of `gtrack_2d_import_contacts`) and the tracks `redb.<RE>_{flen,gc,map}` and `redb.fe<RE>_{flen,gc,map}`. Without `mapab_track` there are no `_map` files and tracks. Fend ids follow the chromosome order of the database: never combine a `.fends` file with fend contact files made with another one.
- `pm.gdb_init_genome("hg38")` - `gdb_init` by genome name, the counterpart of misha.ext's `gset_genome`. Reads the same YAML (`genome:` mapping of name to path) from `params_yaml=`, else `./.misha.yaml`, else `~/.misha.yaml`, else `$MISHA_GENOMES`; then `local` entries of the genome registry. An unknown name raises `KeyError` listing the known names.

Registry / discovery helpers: `pm.gdb_list_genomes(registry)` shows what's available; `pm.gdb_genome_info("hg38")` returns the registry entry (the recipe dict: `source`, its `assembly` / `accession` / `name` / `path`, and `_layer`, the registry file it came from). The default registry chain points at canonical UCSC / NCBI sources; override with a project-local YAML registry for custom assemblies.

For multi-contig / fragmented assemblies (Zoonomia primates, draft genomes), use chrom-alias matching to map source-track chromosome names onto the new genome's contigs: `target_chroms`, `match_by_length`, `min_coverage` arguments on `gdb_install_intervals` / `gdb_build_genome` control the heuristic. Pair with `pm.gdb_convert_to_indexed()` after build so the resulting trackdb scales.

Parallelize over many species with `multiprocessing.Pool` (set `pm.CONFIG["multitasking"] = False` inside the worker - see §2 in pymisha-core).

**Cross-assembly liftover.** `pm.gintervals_load_chain(file)` + `pm.gintervals_liftover(intervs, chain)`; always follow with `pm.gintervals_force_range()` (lifted intervals can extend past chromosome ends) and `pm.gintervals_canonic()` (lifted intervals may overlap).

**Reentrant genome swap.** When a script must temporarily switch genomes:

```python
prev = pm.gdb_info()["path"]
try:
    pm.gsetroot("/path/to/other_db")
    # ... analysis ...
finally:
    pm.gsetroot(prev)
```

Without the `finally` restore, a partially-completed run leaves the session pointing at the wrong DB and subsequent `gintervals_load` calls silently load against the wrong reference.

**Synthetic genomes via `gsynth`.** Train a k-th-order Markov sequence model on a real genome (optionally stratified by tracks such as GC content / CpG fraction), then sample synthetic sequence with matched per-base composition. Useful for ML background-distribution work.

- `pm.gsynth_train(*dim_specs, mask=None, intervals=None, iterator=None, k=5, prior="marginal", ...)` - fit a k-th-order Markov model. `*dim_specs` takes zero or more stratification spec dicts (each `{"expr": ..., "breaks": ..., "bin_merge": ...}` over an existing vtrack) so the model has per-stratum transition tables. With no specs, fits a single global model. `mask=` is an intervals frame whose positions are skipped (e.g. repeats).
- `pm.gsynth_save(model, path, compress=False)` / `pm.gsynth_load(path)` - canonical persistence (writes a `.gsm` directory, or a zip with `compress=True`).
- `pm.gsynth_score(model, track, description=None, intervals=None, mask=None, resolution=None, ...)` - materialize the model's per-bin log-probability as a dense pymisha track (`track=` is the new track name; `resolution=` defaults to the model's training iterator). Always pass `description=` / `intervals=` by name - they're kw-only.
- `pm.gsynth_cell_merge(model, cell_merge, bin_merge=None)` - merge specified stratification cells *within* a single stratified model (not a multi-model combiner). `cell_merge` is a list of `{"from": [...], "to": [...]}` mappings.
- `pm.gsynth_forbid_kmer(model, pattern, check=True)` - zero out transitions that would produce `pattern` (e.g. `"CG"` for a CpG-depleted background). `pattern` must be at most `k + 1` bases.
- `pm.gsynth_sample(model, output, output_format="misha", intervals=None, n_samples=1, preserve_n=True, seed=None, ...)` - emit synthetic sequence. Length is determined by `intervals` (defaults to the whole genome). `output_format="fasta"` writes FASTA + `.fai` at `output`; `"misha"` writes a `.seq` binary at `output` (it does NOT create a named track in the current trackdb - load it separately if you need one); `"vector"` returns a list of strings. `device="cuda"` (intervals of one length) samples with torch and returns a `(n, L)` uint8 code tensor; same seed, same draws on one device, but not the C++ sampler's draws.

**Synthetic perturbation genomes (`ggenome_*`).** Build a derived FASTA by editing the source genome at chosen intervals, then optionally bootstrap a new trackdb on top of it for downstream extraction.

- `pm.ggenome_implant(intervals, donor, output, *, create_trackdb=False, trackdb_path=None, overwrite=False)` - replace `intervals` in the source genome with the corresponding donor sequences (one per row). Used for CRE-destroy / motif-shuffle ablations.
- `pm.ggenome_transplant(intervals, source_genome, output, *, target_genome=None, create_trackdb=False, ...)` - splice intervals from one assembly into another at matched positions (cross-species transplants).

Typical workflow: load the source genome, write the derived FASTA via `ggenome_implant`, point `gdb_create` or `gdb_build_genome` at it to make a new trackdb, then run your usual extract / vtrack analysis against the perturbed genome.
