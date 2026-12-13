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

`min_band_idx` / `max_band_idx` restrict to a diagonal band - `1, len(sites)` is "off-diagonal cis only", `1, 1` is "near-diagonal", `0, 0` is "diagonal only". Give both as integers or neither (`None` or `np.inf` for one of them is an error). **Constraint:** band-index filtering requires `intervals2=None`. For an explicit pair of two different intervals sets (`sites_x` × `sites_y`), pass `intervals2=sites_y` and omit `min_band_idx` / `max_band_idx` - the band filter is unavailable in that mode.

**Aggregate contacts in the 2D window per pair.**

```python
pm.gvtrack_create("obs", src="hic.es.score", func="area")

pair_mat = pm.gextract("obs", intervals=it, iterator=it,
                       band=(-100_000_000, -1000))   # exclude near-diagonal trivial contacts
```

`band=(-1e8, -1e3)` keeps only contacts at least 1kb off-diagonal. The `band=` arg is a 2D-specific feature of `gextract` / `gscreen` / `gdist`.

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

**Materialize a 2D track from a contacts text file.**

```python
pm.gtrack_2d_import_contacts("hic.cell_a", "Cell A Hi-C contacts",
                             contacts="/path/to/contacts.txt",
                             fends="/path/to/redb.fends",
                             allow_duplicates=False)
```

For pre-scored rectangle outputs (shaman `.score` files), `contacts=` accepts a list of file paths.

**`gtrack_2d_create` for sparse rectangles from Python.**

```python
rects_with_value = rects.assign(value=rects["obs"])
pm.gtrack_2d_create("hic.derived", "Per-rectangle scores",
                    intervals=rects_with_value, values=rects_with_value["value"])
```

**Avoid:**
- 2D iterator without `min_band_idx` / `max_band_idx` when you only care about cis - the implicit "everything" scope is much slower.
- `gtrack_2d_create` with overlapping rectangles - 2D tracks expect non-overlapping cells.
- Forgetting `band=(-X, -Y)` on cis extracts - the near-diagonal dominates the signal numerically.
- Per-axis offsets from `distance.center` vtracks on the sites - NaN for every grid bin whose center lies outside a site. Note that `distance` measures to the nearest center, which near clustered sites can be a neighbor's.

## 3. Insulation, directionality index, domain borders

**Goal.** From a 2D contact track, build 1D per-bin scores capturing local TAD structure - *insulation* (low across a TAD border, high inside) and *directionality index* (asymmetry between upstream and downstream contact counts) - then call borders from local minima.

**Insulation via paired 2D vtracks.** Define a square 2D window on the diagonal:

```python
W = 100_000
pm.gvtrack_create("obs_ins", src="hic.es.score", func="weighted.sum")
pm.gvtrack_iterator_2d("obs_ins",
                       sshift1=-W, eshift1=W,
                       sshift2=-W, eshift2=W)

ins = pm.gextract("obs_ins",
                  intervals=pm.gintervals_all(),
                  iterator=20_000)            # 20kb diagonal iterator
```

The engine sweeps the diagonal when you pass an integer `iterator` against a 2D track.

**Directionality index** - same shape, two asymmetric windows:

```python
pm.gvtrack_create("obs_up", src="hic.es.score", func="weighted.sum")
pm.gvtrack_iterator_2d("obs_up",
                       sshift1=-W, eshift1=0,
                       sshift2=0,  eshift2=W)
pm.gvtrack_create("obs_dn", src="hic.es.score", func="weighted.sum")
pm.gvtrack_iterator_2d("obs_dn",
                       sshift1=0,  eshift1=W,
                       sshift2=-W, eshift2=0)

di = pm.gextract("(obs_up - obs_dn) / (obs_up + obs_dn + 1)",
                 intervals=pm.gintervals_all(), iterator=20_000,
                 colnames=["di"])
```

**Persist as a track.**

```python
pm.gtrack_create("hic.es.ins_1e5",
                 description="Insulation, 100kb window, 20kb diagonal",
                 expr="obs_ins",
                 iterator=20_000)
```

**Call borders from local-min of insulation.**

```python
pm.gvtrack_create("ins_min",
                  src="hic.es.ins_1e5",
                  func="min",
                  sshift=-W, eshift=W)

borders = pm.gscreen("hic.es.ins_1e5 == ins_min & hic.es.ins_1e5 < threshold",
                     intervals=pm.gintervals_all(),
                     iterator=20_000)
```

Pick `threshold` with `pm.gquantiles("hic.es.ins_1e5", percentiles=0.1, ...)`.

**Multi-scale insulation.** Loop the same recipe over a list of window sizes:

```python
for W in (50_000, 100_000, 200_000, 500_000):
    track_nm = f"hic.es.ins_{W:g}"
    if pm.gtrack_exists(track_nm):
        continue
    pm.gvtrack_create("obs_ins", src="hic.es.score", func="weighted.sum")
    pm.gvtrack_iterator_2d("obs_ins",
                           sshift1=-W, eshift1=W,
                           sshift2=-W, eshift2=W)
    pm.gtrack_create(track_nm, f"Insulation, {W}bp window",
                     expr="obs_ins", iterator=20_000)
```

**Avoid:**
- A single hardcoded `W = 1e5` window - TAD sizes vary; multi-scale is the lab norm.
- Picking `func="sum"` over `"weighted.sum"` - for 2D contact tracks where rectangles vary in width, `weighted.sum` is correct.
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

**Edit-distance knobs.** `direction="above"` (default) finds the minimum edits to *raise* the score across `score_thresh` - "how close is this site to becoming a hit". `direction="below"` finds the minimum edits to *disrupt* an existing hit - "how robust is this site". `max_edits` caps the total budget (exhaustive search for `max_edits <= 2`, greedy heuristic for `max_edits >= 3`). `max_indels` allows insertions / deletions in addition to substitutions. `score_min` / `score_max` clip the per-window score range before the edit search to keep the optimization bounded. With `bidirect=True`, an edit's effect is evaluated against both strands and the better orientation is kept.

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

Ties break by scan order, which is strand-dependent: `strand=1` (and `bidirect=True`) keeps the most 5' tied anchor and the forward strand wins a tie at the same coordinate, but `bidirect=False, strand=-1` scans a reverse-complemented buffer and so keeps the most 3' tied anchor in forward coordinates.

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
ds.spec.to_json("run/data_spec.json")

loader = ml.torch_loader(ds, num_workers=4)   # DataLoader(batch_size=None), forked workers
for x, y, meta in loader: ...
```

| Function | Returns | Notes |
|---|---|---|
| `pm.gsplit_chroms(val, test, folds, seed, chroms)` | `ChromSplit(train, val, test, folds)` | Default chromosomes: no underscore in the name (`_random`, `_alt`, `_fix`, `chrUn_`), not `Un*`, not `chrM`/`MT`. With `folds=k`, `val`/`test` are fold numbers (default 1 and 0). |
| `pm.gsample_tiles(width, stride, chroms, exclude, max_n_frac)` | intervals | Whole windows from 0; `max_n_frac` reads every tile's sequence (hg38: 16,607 tiles of 524 kb in about 40 s, 1.43M tiles of 2 kb in 14 s). |
| `pm.gsample_random(n, width, chroms, exclude, seed)` | intervals | `gintervals_random` up to the chromosome ends, seeded on any genome. |
| `pm.gsample_matched(intervals, n_per, match="gc", bins, chroms, exclude, seed)` | intervals + `gc` | Equal-width input; background does not overlap the input. hg38, 10,000 windows of 2 kb: 1.5 s. |
| `ml.WindowDataset(intervals, tracks, width, binsize, signal_width, batch_size, shuffle, seed, drop_last, prefetch, split)` | `ds[i] -> (x, y, meta)` | `ds.intervals`, `ds.dropped`, `ds.spec`, `len(ds)` batches. |
| `ml.torch_loader(ds, num_workers, **kw)` | `torch.utils.data.DataLoader` | Tensors for `x`, `y`; `meta` stays a DataFrame. |

Things to know:

- **Windows are snapped to the bin grid.** With tracks, each window's centre moves left by less than `binsize` so the signal window starts on a multiple of `binsize` (sequence window moves with it). `meta[["chrom", "start", "end"]]` is what was read; `pm.gextract_windows(meta[["chrom","start","end"]], ...)` reproduces the batch.
- **Off-chromosome windows are dropped at construction** (`ds.dropped`), not per batch, so every batch but the last is full.
- **No augmentation**: no random reverse complement, shift or variants. Do it on the batch. Strand -1 rows are reverse complemented as in `gextract_windows`.
- **Multitasking is turned off around each extraction** by the dataset itself (and restored), so it is safe in any fork pool; `torch_loader` workers also set it off.
- **Order with workers**: batches are the same for any `num_workers`, their order is not (batches of one `prefetch` group stay in one worker). `num_workers=0` gives the plain order.
- **`set_epoch` before iterating; no `persistent_workers=True`** (workers are forked per pass and would keep the old epoch).
- **`gdb_init` and `gvtrack_create` before `torch_loader`**: workers inherit them by fork. Expressions cannot use Python variables of the caller.
- **Cold files dominate the first epoch on NFS**: about 20 ms per window and track until the track files are in the page cache. Pre-read them (`cat <track>.track/chr* > /dev/null`) or work from a local `pm.gdb_subset`.
- hg38, 2 kb, 5 tracks, batch 64, warm: `torch_loader` gave 6,064 windows/s with no workers, 13,424 with 4 and 25,670 with 16, on a shared node (`dev/benchmarks/results/ml_hg38.json`).
- Genome-wide tiles with many tracks: write the targets once with `pm.gextract_to_npy` and memory-map them; `WindowDataset` does not read that cache (take `x` from `pm.gseq_onehot(meta)` and slice `y` yourself).

## 6b. Values and batches on a GPU (torch)

`pm.gextract_torch(expr, intervals, iterator, device=..., dtype=..., cache_dir=..., threads=...)` returns a dict of tensors (`chrom` as an index into `gintervals_all()`, `start`, `end`, `intervalID`, one float64 tensor per expression) in gextract's row order; `pm.gextract(..., device="cuda")` returns gextract's DataFrame. `pm.GpuWindows(targets, binsize, seq="uint8"|"2bit"|None, dtype, device, cache_dir, threads)` serves `(x, y)` training batches from `.batches(intervals, batch_size, shift, rc, crop, strand_pairs, seed, epoch, mask)`; `.extract()` is `gextract_torch` on its device.

- torch is imported on the first call only; `import pymisha` stays torch-free.
- Supported: Dense, Sparse and Array tracks; vtracks avg/sum/min/max/nearest/stddev/quantile/exists/size/first/last/lse/sample/weighted.sum, the `*.pos.abs`/`*.pos.relative` positions (max, min, first, last, sample), global.percentile(.min/.max) on Dense tracks, `gvtrack_array_slice` slices, intervals-source vtracks distance/distance.center/distance.edge/coverage/neighbor.count, all with shifts and filters; the sequence vtracks pwm/pwm.max/pwm.max.pos/pwm.count (with `spat_*`), kmer.count/kmer.frac, masked.count/masked.frac and potts/potts.max/potts.max.pos/potts.count with shifts (no filter); numpy functions in expressions. Anything else (2D, `dim`, the pwm edit-distance family, potts.max `max_edits`, an intervals source with a value column, `band`) raises; fall back to `gextract`. Distance ties with different answers, and filtered nearest on Sparse/Array windows without an unmasked value, are computed on the CPU.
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
- quantile is exact here; gextract samples windows of more than 10000 values, so the two can differ there.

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

## 7. Side topics (pointers)

These have full conventions outside this guide.

**Methylation tracks (WGBS / PBAT / RRBS).** The lab convention is a four-suffix family per sample - `<sample>.cov`, `.meth`, `.unmeth`, `.avg`. For per-region methylation, the rule is `sum(meth) / sum(cov)` from the *count* tracks - **never** `mean(.avg)`, which is biased by low-coverage CpGs and undefined where `cov = 0`. The `.avg` track is for per-CpG views (heatmaps, scatter plots), not region-level aggregation.

The hand-rolled equivalent is one `func="sum"` vtrack per `.meth` and `.cov`, then `pm.gextract(["meth_v / cov_v", "cov_v"], ...)` and an explicit NaN-fill on `.cov`. The full bismark `.cov.gz` → quartet recipe is documented in [`skills/importing-tracks/SKILL.md`](skills/importing-tracks/SKILL.md).

**New genome bootstrap.** Three layers, from low-level to convenience:

- `pm.gdb_create(groot, fasta, genes_file=None, annots_file=None, annots_names=None)` - write directory structure, index chromosomes from a FASTA, optionally seed annotation tracks from files you provide.
- `pm.gdb_install_intervals(groot, source, sets=..., prefix=..., ...)` - install / refresh annotation interval sets into an existing groot from an upstream source. Only `ucsc`, `ucsc-hub` (UCSC GenArk hub) and `ncbi` recipes provide annotations: `local` and `s3` recipes raise `ValueError`, `manual` raises `NotImplementedError`. `sets=` is a whitelist (default `("genes", "rmsk", "cgi", "cytoband")`); `prefix` lets you namespace alternative versions.
- `pm.gdb_build_genome(name, path=..., registry=..., sets=..., ...)` - top-level convenience: builds an assembly end-to-end from a registry entry (sequence from `ucsc`, `ucsc-hub`, `ncbi`, `s3`, `manual` or `local`), then runs `gdb_install_intervals` when `sets=` is given. The bundled registry builds hg19, hg38, mm9, mm10, mm39, rn6, rn7, dm6, ce11, sacCer3 and danRer11 from UCSC's whole-genome `<asm>.fa.gz`, keeping every contig (`_random`, `chrUn_`, alt) under its UCSC name. For hg19/hg38/mm9/mm10/mm39, `pm.gdb_create_genome(name)` downloads a prebuilt database instead and is faster.

**Shipping part of a database.** `pm.gdb_subset(path, tracks=..., intervals=..., chroms=..., link=False)` writes a self-contained database (same format as the current one) with the chosen tracks, interval sets and chromosomes, sequence included, and returns its path. Use it to rsync a slice to a node that cannot see the lab file server, e.g. `pm.gdb_subset("/scratch/hg38_slice", tracks=["atac.*", "tn5bias"], chroms=["chr21", "chr22"])`, then `pm.gdb_init("/scratch/hg38_slice")` there. `tracks` / `intervals` take names or shell-style patterns. With `chroms`, Dense, Sparse and Array tracks are cut to the kept chromosomes; a 2D track raises `ValueError` (keep all chromosomes to copy one). `path` must not exist or be empty.

- `pm.gdb_install_intervals(..., naming="tgdb")` stores the sets under the Tanay lab database names (`intervs.global.tss`, `.exon`, `.utr3`, `.utr5`, `.rmsk`, `.rmsk_line` and the other classes, `.cgi`, `.cytoband`); only the names change, not the columns. In both namings the RepeatMasker sets are named as in R misha: `<prefix>rmsk` and one `<prefix>rmsk_<class>` per class of the file, the class in lower case and a trailing `?` written as `_qmark` (`rmsk_line`, `rmsk_dna_qmark`), with the columns `strand` (1 / -1), `name`, `class` and `family` (missing when the class has no family) after the coordinates. `sets=(..., "blacklist")` adds the ENCODE blacklist (not in the default sets) as `<prefix>blacklist`, or `ENCODE.blacklist` with `naming="tgdb"`: from `blacklist=<BED path or URL>`, else downloaded from Boyle-Lab/Blacklist for `ucsc` recipes of hg19, hg38, mm10, dm3, dm6, ce10, ce11.
- `pm.gdb_install_gc_track(groot, track="seq.G_or_C")` (or `gdb_build_genome(..., gc_track=True)`) - builds the per-base G-or-C track from the sequence, no download. It is Sparse like the lab's: a 1 bp interval of value 1 at each G or C, so use the `sum` virtual track function for the G+C count of a window. About 25 GB for hg38.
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
