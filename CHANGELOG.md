# Changelog

## v0.41.0 (2026-12-28)

### New features

* `gchrom_names(labels, unknown="raise")` returns the database's names for chromosome labels, resolving aliases. With `unknown="none"` an unknown label gives `None` instead of an error.
* `gseq_model_to_intervals(..., include_indices=False)` leaves out the `window_idx` and `bin_idx` columns; a head may then have either name.

### Bug fixes

* A chromosome name with a NUL character inside is an error; it was read up to the NUL.

## v0.40.0 (2026-12-27)

### New features

* `gseq_onehot(..., codes=True)` returns `(N, L)` int8 base codes for genomic intervals or DNA strings, instead of the `(N, 4, L)` one-hot.
* `gseq_onehot` of no intervals returns an empty array, as it already did for no sequences, instead of refusing them.
* `gseq_model_score(model, sequences=...)` scores DNA strings or arrays of base codes without an open database, with a model that has no `bin_size`.
* `gseq_model_score_iter(model, sequences)` scores a stream of DNA strings or code rows, yielding one array per batch of `model.batch_size`.
* `gseq_model_intervals(model, windows, per_bin=False)` returns the genomic intervals a sequence model's output covers on the windows of `gseq_model_score`, one per window or one per output bin, to read tracks in the same bins with `gextract_matrix`. It takes a live model or the dictionary of `gseq_model_info`, which needs no model and no database.
* `gseq_model_observed(model, windows, tracks)` returns track values in a model's output bins, as `(windows, bins, tracks)`.
* `gseq_model_to_intervals(model, windows, values, heads=...)` returns a table of a model's output bins with one column of values per head.
* `gseq_model_info(model)` returns the sizes of a model's input and output: `seq_len`, `bins`, `bin_size`, `output_span`, `left_crop`, `right_crop` and `track_names`.
* A sequence model may declare its number of output bins as `bins`; its `score` is then not called on an all-N window to learn it. A `bins` attribute a model already had is now read as this count, and a value that is not a positive integer (or None) is an error.

## v0.39.0 (2026-12-25)

### Performance

Results and files are unchanged, except where a line says so. Times are of hg38, before and after.

Small calls and metadata:

* A call that ends before its first progress report draws no progress bar; a longer one shows it as before, about 3 seconds into a scan. With `CONFIG['progress']` on, as by default, `gsummary` of one interval takes 0.4 ms instead of 1.5 ms.
* `gextract` of one interval takes 0.7 ms instead of 3.4 ms, and of 100 intervals 2.7 ms instead of 6.8 ms.
* `gintervals` of a few intervals takes 0.2 ms instead of 0.7 ms, and the other interval constructors are 1.4 to 3 times faster; many intervals are made 5 to 11 times faster.
* `gtrack_ls()` of 68,000 tracks takes 0.2 ms instead of 14 ms, and `gtrack_info` of a track kept as one file per chromosome 1.3 ms instead of 5 ms.
* `gdb_reload`, and a `gdb_init` or `gsetroot` that has to scan the database, list the directories of the tracks on several threads: several times faster on a network file system.
* `gtrack_attr_export`, and `gtrack_ls` with attribute filters, read the attributes of many tracks on several threads: over 10 times faster on a network file system for tracks not read before.
* `gtrack_attr_set`, `gtrack_var_set`, `gintervals_attr_set` and `gseq_extract` of one interval make fewer calls to the file server.

Scans:

* `gextract`, `gscreen`, `glookup` and `gpartition` put their result together without copies: `gextract` of 64 million rows takes 1.0 s instead of 1.9 s, and `glookup` of 3.4 million 0.14 s instead of 0.53 s.
* A track expression of arithmetic, comparisons, `&`, `|`, `~`, `np.where`, `np.isnan`, `np.isinf`, `np.isfinite` and `np.nan_to_num` is evaluated in C++ in one process too, as it was in several: `gsummary("track > 1")` in one process takes 1.4 s instead of 3.4 s.
* `gsummary`, `gquantiles`, `gcor`, `gpartition`, `gscreen` and `gintervals_summary` in one process are 1.2 to 2 times faster: they check for Ctrl-C once a buffer of values, not at every value.
* `gextract` with a DataFrame iterator is 1.6 to 2 times faster for 300,000 intervals, and so is `gextract_matrix`.
* `gbins_summary` and `gbins_quantiles` are twice as fast in one process and 1.6 times in several.
* `gextract(file=)` of a tab-delimited file takes 40% less CPU time.

Virtual tracks:

* `min` and `max` of a dense track with windows wider than the iterator's step are computed from the previous window: 7 to 8 times faster for a 10 kb window over 20 bp bins.
* `pwm.edit_distance.lse` and `pwm.edit_distance.lse.pos` are 6 to 15 times faster on 20 bp bins and 80 times on 200 bp intervals with `max_edits=2`, and `pwm.edit_distance` with `direction="below"` and `bidirect=True` is 1.1 to 2 times faster.
* `kmer.count` and `kmer.frac` are 3 to 8 times faster; `masked.count` and `masked.frac` are faster too.
* The sequence virtual tracks of a call (pwm, edit distance, potts, kmer, masked) read each interval of the genome once, not once per virtual track.
* Virtual tracks that share one mask (`gvtrack_filter`) convert and canonicalize it once, not once each: small calls with 30 filtered virtual tracks are over 10 times faster. `gvtrack_info` returns a copy of the mask.
* `gvtrack_create` with a large DataFrame source is about 1.4 times faster.

Sequences:

* `gseq_kmer_dist` is 7 to 16 times faster (1 million intervals of 200 bp: 2.1 s instead of 22 s; twice for `k=10`), and holds one sequence in memory instead of all of them.
* `gseq_pwm` is 7 to 13 times faster, and 50 to 100 times with `start_pos`, `end_pos`, `extend`, gap characters or `neutral_chars_policy="na"`, with the same scores to the last bit (but see Behavior changes for `"na"`).
* `gsynth_train` is 4 to 9 times faster (chr1: 0.8 s instead of 7.4 s), `gsynth_sample` and `gsynth_random` 3 to 5 times with the same sequences for a seed, and `gsynth_replace_kmer` 40 times.
* `gseq_revcomp` and `gseq_comp` of a list are nearly 3 times faster, `gseq_kmer` of strings 1.4 to 1.7 times, and `gseq_extract(pad=True)` 1.4 times.

Interval sets:

* `gintervals_load` and `gintervals_save` are 3 to 7 times faster, most for sets with string columns: 5.5 million repeat-masker intervals load in 1.8 s instead of 8.7 s, with less memory.
* `gintervals_neighbors`, its upstream, downstream and directional forms, and `gintervals_annotate` are 1.7 to 3.6 times faster on large sets, and take less memory.
* `gintervals_union`, `gintervals_intersect`, `gintervals_diff`, `gintervals_canonic`, `gintervals_covered_bp` and `gintervals_mark_overlaps` are 1.2 to 2 times faster on large sets, `gintervals_force_range` 5 times and `gintervals_normalize` 13 times.
* `gintervals_liftover` is 2 to 2.7 times faster, and `gintervals_import_bed`, `gintervals_import_gff` and `gintervals_import_vcf` 1.3 times on large files.

Creating, copying and exporting tracks:

* `gtrack_lookup` writes a Dense track as it scans the genome, in several processes: a 20 bp track takes seconds instead of minutes and 0.25 GB instead of 30 GB, and no longer depends on `CONFIG['max_data_size']`.
* `gtrack_create`, `gtrack_lookup` and `gtrack_copy` handle the files of a track kept as one file per chromosome several at a time and ask the file server for less.
* `gtrack_writer` and `gtrack_create_from_model` write the tracks of an indexed database in its format at once, instead of converting them after, and prepare and sync many tracks on several threads.
* `gtrack_export_bedgraph` formats its lines on several threads (up to 8, within `CONFIG['max_processes']`): 2 to 2.5 times faster where the disk is not the limit. A `.gz` file is compressed at level 6, the default of `gzip` and of R, instead of 9: over 3 times faster, the file about 2% larger, its content unchanged.

2D tracks:

* `gdist`, `gscreen`, `gpartition` and `glookup` of a 2D track, and `gextract(file=)` of an expression of 2D tracks, read the track a part at a time instead of holding all its contacts: `gdist` of 52 million contacts takes 3.3 s and 0.3 GB instead of 10.4 s and 9.7 GB.
* `gextract`, `gscreen` and `glookup` hold their result once instead of twice and build it 2 to 3 times faster; a `gextract` of a small 2D interval takes 2.6 ms instead of 6.7 ms.
* 2D virtual tracks over a grid of cells are 1.2 to 2 times faster, and `gextract_2d_to_npy` is faster too; `exists` and `size` of a points track are read from its statistics.
* `gtrack_2d_create` checks its rectangles for overlaps in C++: 6.8 million rectangles take 29 s instead of 5.8 minutes.
* `gtrack_2d_export_cool` takes about a quarter of the memory.

On a GPU:

* `GpuWindows` over the genome is set up in 5.7 s instead of 14.5 s, and counting k-mers takes a quarter of the memory.
* `gtrack_create_from_model` writes each scored batch while the next one is scored: for 110 tracks of one chromosome, 2.5 s outside the model instead of 15 to 20 s. It holds a batch in memory instead of a chromosome, for a model that returns float32 NumPy arrays, without `intervals`, `staging` or another `binsize`.

### Behavior changes

* `gdir_rm(recursive=True)` of a directory that holds tracks or interval sets needs `force=True`, as in R misha.
* `gsegment` segments each interval of the scope on its own, so a scope of many short intervals, such as the result of `gscreen`, gives at least one segment for each; it gave a few that covered the gaps too (see the fix below).
* `gseq_pwm(neutral_chars_policy="na")` gives NaN for a window with a neutral character anywhere in it. After a character that cannot be scored it was not seen: with `neutral_chars=["N"]`, `RAN` scored -inf and `NAR` NaN. Only calls with this policy on sequences that also hold other characters than A, C, G and T change; the default and the policies `"average"` and `"log_quarter"` do not.
* `gsynth_random`, `gsynth_replace_kmer` and `gsynth_sample` return sequences in memory (no `output`, `output_format="vector"`, or `device=`) in the order of the rows of `intervals`. Calls with unsorted intervals return another order than before (genome order). For a seed each interval keeps its sequence, and files stay in genome order.
* `gsynth_replace_kmer` keeps the case of the bases it does not replace, as R misha does; it returned and wrote everything in upper case. The replacement is in upper case as before.
* `gtrack_var_get` returns a matrix or array that R misha stored as an array of the same shape, `x[i, j]` being R's `x[i + 1, j + 1]`; it was a flat array of the values, column after column (R's `x[i + 1, j + 1]` at `i + j * nrow`). `dimnames` are not kept, as before.
* The average of a 2D track, and `avg` and `sum` virtual tracks of a sparse track, are rounded to single precision, as in R misha, on a device too.
* `gintervals_liftover` returns its rows in R misha's order: source chromosomes in the order the chain names them (they were sorted by name), and with `canonic=True` target chromosomes in the database's order and missing ids first. `gtrack_liftover` of a 2D track with `multi_target_agg="first"`, `"last"` or `"nth"` takes them in the order a chain given as a DataFrame names them; it went by where their blocks lie.
* `avg` and `sum` of a sliding window over a dense track are 1 to 4% slower, for the fix below.
* The conversions of tracks and interval sets to the indexed format leave small hidden lock files in the directories.
* Now an error:
  * A WIG or bedGraph file with NUL bytes or more than four fields in a line, and a tab-delimited file with a row of too few fields or a coordinate that is not a whole number, in `gtrack_import`. It dropped or misread those records without a message.
  * A value or coordinate of a tab-delimited file that is `NA` or other text pandas takes for missing (`null`, `None`, `n/a`), in `gtrack_import`, as in R misha: it dropped the row without a message. The error names the file and the line. A value that is empty or `NaN` is still a missing value.
  * An output of `ggenome_implant` or `ggenome_transplant` that is a file they read or a file of the current database.
  * A seed of `gsynth_sample` or `gsynth_random` that is not a whole number or does not fit 64 bits (it was ignored), and `nuc_probs` that are negative, infinite or all zero.
  * Floats for a column of integers in `gintervals_update` of a big interval set: R could no longer load the set.
  * An interval that is not valid or is past the end of its chromosome in `gintervals_normalize`.
  * An empty attribute name in `gtrack_attr_set`: it made the track's attributes unreadable.
  * `nan` and `inf` in the motif files of `gseq_read_meme`, `gseq_read_jaspar` and `gseq_read_homer`.
  * A track whose `track.idx` is damaged: `gtrack_info` said it was sparse, and `gtrack_copy` copied it.

### Fixes

Wrong results and lost data, with what to run again:

* **Edit distances:** `pwm.edit_distance`, `pwm.edit_distance.pos` and `pwm.max.edit_distance` with `max_edits` of 5 or more gave NaN for most windows that need 5 or more substitutions, and without `max_edits` too small counts for motifs of about 85 columns and more. Run such calls again; calls with `max_indels` were right.
* **Modified tracks:** `gtrack_modify` over several chromosomes of a track in an indexed database changed only the first of adjacent chromosomes, without its last bins, with no error. Run such modifications again.
* **Two calls on one track:** of two `gtrack_modify` calls at once on a track of an indexed database one could be lost. Now the second waits for the first.
* **Missing values in saved sets:** `gintervals_save`, and `gintervals_update` in all the rows it rewrites, turned a missing value of nullable integers into -9.2e18 and one of strings or categories into the text `<NA>` or `nan`; also in sets loaded from R misha and saved again. They are written as R's `NA`. Save such sets again from their source.
* **BED imports:** with pandas 3, `gtrack_import` and `gtrack_import_set` of a BED file put the records whose chromosome field is empty or a word that pandas reads as missing (`NA`, `N/A`, `null`, `None`, `nan`) on another chromosome of the file. They are skipped, like any unknown name. Import again the tracks that 0.38.0 or 0.38.1 on pandas 3 made of a BED file with such records; other formats and pandas 2 did not misplace records.
* **Strand of windows:** `gextract_windows` of a list or dict of interval sets of which some have a `strand` column and some do not (such as stranded peaks with the background of `gsample_matched`) read the minus-strand rows as plus strand, in both `x` and `y`. Extract again what such calls gave: models trained on it saw the minus-strand windows unreversed. `ml.WindowDataset` was not affected.
* **Signals of shifted windows:** `ml.WindowDataset.read` of a table of windows with a nonzero `shift`, on a dataset made without `shift_max` (such as the windows of a training dataset read by a validation dataset), returned every track moved by the shift from the table's `signal_start`. Read them again. Reading by sample index and iterating were not affected. With `targets`, a shift that moves `shift_tracks` by part of a bin is now an error; it returned the bins of a nearby position.
* **Values at a break** are always counted in the bin that ends at it, `(x1, x2]`. With evenly spaced breaks that have fractional steps or a fractional first break (0.1, 0.2, ..., 1; `np.linspace(0, 1, 11)`), `gdist`, `gpartition`, `glookup`, `gtrack_lookup`, `gbins_summary`, `gbins_quantiles`, `gcis_decay` and `global.percentile` virtual tracks could count such a value in the next bin. With far outer breaks at equal distances (-1e9, 0.1, 1e9) a value next to a break could fall on the wrong side of it. Run such calls again on tracks of rounded values; other values, whole-number breaks and unevenly spaced breaks were right.
* **Segments:** `gsegment` over several intervals of a chromosome stretched a segment over the gap to the next interval when that interval had no boundary in it: scope intervals 0-1000 and 5000-6000 could give one segment 0-6000. Run it again for such scopes.
* **Filtered quantiles:** a `quantile` virtual track with a filter did not weigh all the unmasked values the same when a part of the window held more than `CONFIG['max_data_size']` of them. Run such calls again.
* **Synthetic genomes:** `gsynth_train` on a sparse track without `iterator=` counted the bases between the track's intervals as well. Train such models again. `gsynth_score` ignored a `mask` that names chromosomes by an alias, such as `1` for `chr1`, and `gsynth_sample` of a model trained with `pseudocount=0` drew uniformly from a bin with one unseen context: score and sample again. `gsynth_random` and `gsynth_sample` drew, about once in 30 million bases, a T whose probability is 0; for a seed only that base changes (in `gsynth_sample` also the bases drawn with it in their context).
* **Implanted sequences:** `ggenome_implant` and `ggenome_transplant` honour a `strand` column for a donor that is a database or a FASTA file, as R misha does: rows of strand -1 are reverse complemented. The column was ignored. Make again the genomes of such calls.
* **Contacts by distance:** `gcis_decay` with 1D `intervals` on an indexed 2D track returned zeros. Run it again.
* **Sliding windows:** `avg` and `sum` virtual tracks of a dense track stayed wrong to the end of the chromosome after a value over 10^12 times larger than the others left the window.
* **Infinite values:** `gtrack_smooth` of an expression with an infinite value, such as `log2` of 0, made NaN many bins outside its window, and `gtrack_2d_gen_insu_track` lost every later bin of a chromosome after a contact of infinite value. Make such tracks again.
* **Rows of the "tracks" strategy:** `gextract` with `CONFIG['multitasking_strategy'] = 'tracks'` and no iterator could put values on the wrong rows when the expressions have different iterators.
* **Killed processes:** a process of a multitasking call that is killed is an error also in a session that ignores `SIGCHLD` or whose other threads reap child processes. There `gextract` and `gcor` returned wrong values, and `gtrack_create` and `gtrack_smooth` left a cut track.
* **Many bins:** `gdist` counts all the values when its table has more than 2^31 bins, and breaks whose bins do not fit 64 bits are an error; counts were lost.
* `pwm.edit_distance.lse` and `pwm.edit_distance.lse.pos` with `direction="below"` returned NaN or too few edits when the threshold is far below the score (about 30 log units or more, or a sharp PSSM with `prior=0`).
* A `score_thresh` equal to the motif's best possible score (its lowest, with `direction="below"`) asks for the best base in every column, in the `pwm.edit_distance` virtual tracks, `pwm.n_mutations` and `gseq_pwm_edits`. Rounding decided before: many windows were NaN, and others with than without `max_edits`.
* `pwm.max.edit_distance` with a filter was NaN where the first unmasked part of an interval is shorter than the motif, in an expression evaluated in Python.
* `^` of a negative number and an infinite exponent, and of -Inf and an exponent that is not whole, is NaN as in R.
* `ggenome_implant` stops on a FASTA record whose header has no name (`> chr1`) or on bases before the first record; their bases were added to the record after them, which moved every coordinate of that chromosome.
* `gsynth_train` counts only the bases that a chromosome's sequence file holds, when the file is shorter than `chrom_sizes.txt` says; it read past the end of its buffer. It sorts unsorted `breaks`.
* `gsample_tiles` and `gsample_matched` keep a window whose fraction of N is exactly `max_n_frac`; some such windows were dropped.
* `gtrack_liftover` of a 2D track whose file was cut short is an error; it made a track of a part of the contacts. So is a read error in the middle of an input file of `gtrack_2d_import` or `gtrack_2d_import_contacts`, which was taken for the end of the file.

Files that were deleted, damaged or left partial:

* Conversions to the indexed format take turns, also with those of R misha for a genome's sequence. Two at once of one database, track or interval set, with the old files removed, could lose its sequence, values or intervals. The second waits for the first: without a limit for a track, whose conversion also waits for `gtrack_modify`, and up to a minute for a sequence or an interval set.
* Processes that update different chromosomes of one big interval set at once with `gintervals_update` all keep their rows; `gintervals_load` could leave out those of one of them.
* `gdir_rm` of a symbolic link removes the link; it deleted the directory the link leads to, with its tracks.
* `ggenome_implant` and `ggenome_transplant` with an output that is their reference emptied and then deleted it; this is refused.
* `gtrack_import_set` never removes a track that was there before the call: when a worker process was killed, those named like its files were deleted. `gtrack_create_pwm_energy` that fails no longer deletes a loaded dataset's track of the same name.
* `gtrack_lookup` that fails because another session created a track of the same name meanwhile leaves that session's track; it deleted it. So do `gtrack_import_parquet`, `gtrack_import_figwig` and `gtrack_copy` that fail after their track was in place, and `gtrack_copy` without `overwrite=True`, which replaced that track.
* `gtrack_mv` is an error when another session creates the destination track meanwhile; the source ended up inside that track. A move to another file system that fails leaves no partial track.
* `gdb_install_intervals(overwrite=True)` keeps the existing sets when a downloaded file is cut short or is not what it should be, or the new sets cannot be saved.
* `ggenome_implant`, `gsynth_sample`, `gsynth_random`, `gsynth_replace_kmer`, `gsynth_save`, `gsynth_score(overwrite=True)`, `gtrack_export_bedgraph`, the motif writers and the calls with `file=` of tab-delimited text replace an existing file only once the new one is complete. A failed write (a full disk, a quota) is always an error, and the old file stays.
* A disk or quota error that the file system reports only when the data reaches the disk is an error of the call that creates the track; it could succeed and leave a track with wrong values.
* `gdataset_save` leaves no partial dataset when it fails, and `gdb_create_linked` no longer removes a directory that another process made meanwhile.
* The unfinished track of a process that still runs is no longer removed after 24 hours.
* `gtrack_attr_import(remove_others=True)` keeps an attribute whose cell in the table is missing, as documented, and changing an attribute of a track keeps the bytes of its other attributes that are not UTF-8.
* `gtrack_copy` keeps the attributes of a track that holds them in `.attributes.yaml` when the copy changes the format or the chromosome order.

Reading and importing:

* `gtrack_import`, `gtrack_import_mappedseq`, `gtrack_import_fragments` and the importers of BED, GFF and VCF intervals warn about a bgzipped file that does not end with the BGZF end-of-file block: it may be a copy cut short, which was imported without a message.
* Vectors that R misha saved after `sort()` or `as.character()` of numbers can be read, in interval sets and track variables.
* `gintervals_load` reads a set whose `strand` column holds labels such as `+`, and `gintervals_update` of a big set takes one with a character column or with missing integers.
* `gintervals_import_gff` reads GFF3 files with strand `?` (loaded as 0) and with sequences after a `##FASTA` line.
* `gintervals_from_bed` reads `.gz` files and skips `track` and `browser` lines, as `gintervals_import_bed` does.
* A Parquet import whose chromosome names are not UTF-8 takes them for unknown names; it ended with a `SystemError`.
* A malformed JASPAR file is a `ValueError` that says what is wrong; it was a `KeyError` or an `IndexError`.
* `gseq_onehot(seq=)` and the other `seq=` readers read a FASTA again when its `.fai` index changes, not only when the FASTA itself does.
* `gtrack_liftover` warns when the chain names none of the source track's chromosomes, and the empty track of a dense source kept as one file per chromosome is dense; it was sparse.
* `gdb_info` and `gdb_install_intervals` keep a contig named `NA` or `nan`; its name was read as a missing value.
* `gdataset_load` and `gdataset_info` see the tracks and interval sets below a linked directory of the dataset, so that a name the working database has too is refused.
* `gdb_export_fasta` gives its file the permissions of the umask; only the owner could read it.
* What is kept between calls about a track's files is dated by the file server's clock. Where that is ahead of the node's, a new track was listed and mapped anew at every call for as long; where it is behind, a change made just after a track was read could be missed.

Intervals:

* `gintervals_union` and `gintervals_diff` with an empty set, and `gintervals_intersect` of 2D intervals, save the result to `intervals_set_out`; they returned it instead. `gintervals_normalize` saves all the columns there.
* `gintervals_neighbors(na_if_notfound=True)` and `gintervals_annotate` keep a neighbor whose value in the first column of the second set is missing, and blank all the columns of a query without one also when that column holds integers. They take a missing string that is `None`, as pandas 2 keeps those of a loaded set, and a set with a boolean column (an error on pandas 3), which becomes pandas' nullable `boolean` and is saved as R's logical.
* `gintervals_window` takes arrays and Series: one center for several chromosomes was multiplied by their number.
* `gintervals_force_range` cuts an infinite end at the end of the chromosome and drops an interval with a missing start, which it took as 0.
* `gintervals`, `gintervals_2d` and `gintervals_window` take numpy scalars, as in `gintervals("chr1", np.int64(5), np.int64(10))`, and `giterator_intervals` no longer ignores `partial_bins` for an iterator that is one.
* A missing value in a chromosome column of categories is an invalid interval on pandas 2 too, not a chromosome named "nan".

Other errors and crashes:

* `gextract` of a 2D track given twice returns both columns, the second with a `_` as in 1D, and no two columns of a 2D result share memory.
* `gvtrack_create` checks the parameters of a pwm function whose name is in upper case, and `gvtrack_info` returns copies of the source and the PSSM.
* A very large `max_edits` in the edit distance virtual tracks (such as 1 billion) means no limit; it was an error.
* An expression that divides by zero among plain numbers, such as `"track + 1 / 0"`, is Python's error with several processes too; it gave infinity there.
* `gtrack_create_from_model` and the model virtual tracks no longer fail when a model returns NumPy arrays for some batches and tensors for others: a CUDA tensor after arrays lost the chromosome, and an array after any tensor ended the call.
* When a multitasking call stops, its processes end at once also in a session with a `SIGTERM` handler of its own (it took 10 seconds), and a Ctrl-C that the session ignores no longer ends them.
* Where the address space is limited (`ulimit -v`), calls use several processes: they ran in one without a word, or ended with a bare "Out of memory". A warning says when the limit bounds the results or keeps a call in one process, and errors name it.
* `gquantiles` and `gintervals_quantiles` of a sample raise their warning where warnings are errors; they failed with unrelated errors.
* These no longer crash Python: a result that memory cannot hold, a column name that is not valid Unicode text, `gtrack_liftover` of an indexed track whose `track.dat` was cut short, and a damaged 2D track file whose tree points back at itself. Each is an error.

## v0.38.1 (2026-12-24)

### Fixes

* `gseq_pwm_edits(direction="below")` counts the substitutions to a base the PSSM gives probability 0, which brings any window below the threshold: the counts were too high, or the window was reported as unreachable.
* `pwm.n_mutations`, `pwm.edit_distance.lse` and `pwm.edit_distance.lse.pos` are right for a PSSM that holds zeros with `prior=0`, in both directions: a window holding such a base scores minus infinity.
* A filtered virtual track of a DataFrame reads infinity and minus infinity as values: a window part holding both gave NaN for every function, and 0 for `size`. `min` of values that are all infinity is infinity, and `max` of values that are all minus infinity is minus infinity, with their positions.
* `gdb_install_intervals(overwrite=True)` removes the `rmsk_<class>` sets of classes the new file no longer has, and the `rmsk` sets of a file that leaves no interval.
* Under a memory limit of the job, memory that earlier calls freed no longer counts as held, so a call that fits is no longer refused.
* Ctrl-C ends `gdb_convert_to_indexed`; it was reported as the failure of one track and the conversion went on.
* Ctrl-C stops `gpileup(workers=)`, `gtrack_prefetch`, `gtrack_create_from_model` and `device=` genome reads at once, instead of when the work they wait for ends.

## v0.38.0 (2026-12-23)

Several results change; recompute anything that depends on them.

### Breaking

Results that change:

* `^` in a track expression is power, as in R: `"(t > 0) * 10^3"` is 0 or 1000. It was Python's exclusive or.
* A comparison with NaN is missing in a track expression, as in R: `"t > 0.1"` gives NaN where `t` is NaN (it gave 0), and `gscreen("~(t > 0.1)")` or `gscreen("t != 0.1")` no longer selects the bins without data. In arithmetic a comparison counts as 1 or 0, so `"(a > 0) + (b > 0)"` counts to 2.
* `neighbor.count` counts a source interval at exactly the given distance, as `gintervals_neighbors` does. A fractional distance is rounded down.
* A 2D iterator interval cut by a band ends one base earlier on the `d2` side, where it reached past the band. This changes the coordinates of cut intervals and the values of 2D virtual tracks with shifts.
* `exists`, `size`, `first`, `last` and `sample` of a 2D virtual track under a band leave out objects whose part inside the query is outside the band.
* `gwilcox` returns chromosome coordinates for a scope that does not start at 0 (they were counted from the start of the scope), and cuts its intervals at the end of the scope.
* `gsegment(onetailed=False)` runs a two-tailed test; the argument had no effect.
* `gintervals_import_genes` returns the UTRs of each transcript, from its coding region; every `utr5` and `utr3` interval was 1 bp.
* Quantiles that fall on an infinite value are that infinity, not NaN.
* `quantile` virtual tracks are exact up to `CONFIG["max_data_size"]` values; above 10,000 they were a random estimate that changed between calls.
* `global.percentile`, `.min` and `.max` of a track without stored percentiles use the table R misha would compute, so they no longer depend on whether R used the track before.
* `pwm.edit_distance` and `gseq_pwm_edits` with `direction="below"` and `bidirect=True` find the edits that lower both strands together; the count could be too small. `gseq_pwm_edits` reports them on the forward strand.
* `pwm.max.edit_distance` with `direction="below"` and `bidirect=True` ignores a strand that `score_min` or `score_max` leaves out.
* `gseq_kmer_dist` with a mask leaves out the right bases of minus-strand intervals; it left out their mirror image.
* `gsynth_sample` draws bases without a context (the first bases of an interval, or after an N) from the model's base composition instead of uniformly.
* `gintervals_random(seed=)` follows the seed on small genomes too.
* `ml.gsample_matched` leaves out windows with more than 10% N (`max_n_frac=`, `None` for no limit).
* The value column of a DataFrame virtual track is its first numeric one, never `strand` or a text column.
* `gtrack_lookup` writes a Dense track whenever its iterator is one of bins, as R.
* `gtrack_import` keeps the records of a tab-delimited file whose value is NaN, as intervals of a Sparse track.
* `gtrack_2d_import_contacts` skips the lines of `.pairs` files that `pairtools dedup --mark-dups` marked as duplicates (`DD`).

Calls that now raise, most of them as in R misha:

* An `iterator` of -1, NaN or infinity in every function, and 0 or a negative number in `gsample`, `gbins_summary`, `gbins_quantiles`, `gsegment` and `gwilcox`. For one row per scope interval, give the intervals as the iterator.
* No iterator for an expression over tracks of different formats (Dense with Sparse or Array) where some are read through virtual tracks; it took one value per scope interval, or the bins of the Dense track.
* Unsafe expressions in every function. `gcor`, `gsample`, `gpartition`, `glookup`, `gbins_summary`, `gbins_quantiles`, `gintervals_summary`, `gintervals_quantiles`, `gsegment`, `gwilcox`, `gtrack_create`, `gtrack_modify`, `gtrack_smooth` and `gtrack_lookup` evaluated any Python code. Numpy functions that call a function, such as `np.apply_along_axis`, and names of the form `__name__` are refused too. `CONFIG["validate_expressions"] = False` evaluates any Python code, as R does.
* A file with a quoted header (`"chrom"`, as R's `write.table()` writes by default) in `gtrack_import` and `gtrack_array_import`: write it with `quote = FALSE`.
* A Dense track given as an interval set or a scope; it is still an iterator.
* Zero-length or inverted intervals in `gintervals_neighbors` and the functions built on it.
* Overlapping or touching sources of a `distance` virtual track with a margin, and overlapping domains in `gcis_decay`.
* A filter on a virtual track of a 2D track; it was ignored.
* A PSSM of a pwm virtual track without the four columns A, C, G and T.
* An unknown chromosome in `gtrack_2d_create`; the row was dropped.
* A chain file whose blocks do not fill the span of their header, and an overlap policy or `min_score` given to a liftover with a chain that is already loaded.
* An Array track in `gtrack_liftover`; it wrote an empty track.
* `gsynth_train` with an explicit prior that is negative, not finite or has a row that sums to 0; `gsynth_bin_map` with a target that is not a bin or an entry without `from`.
* Codes that are not integers in `gseq_edit_ism`.
* `gintervals_summary` and `gintervals_quantiles` without intervals; they returned None.
* An invalid `max_processes`, `eval_buf_size`, `progress` or `multicontig_2d_mode` in `CONFIG`.

### Changes

* pymisha needs pandas 2.2.1 or newer.
* `pymisha.error` is a `ValueError`, so `except ValueError` catches it.
* Where the process may use only some of the node's CPUs (a batch job, `taskset`, a container), `CONFIG["max_processes"]` defaults to that number, at most 32. On a whole node it is still 70% of the cores. The default thread counts follow the same CPUs.
* In a job or container with a memory limit, `CONFIG["max_data_size"]` and `CONFIG["max_mem_usage"]` default to what the limit allows. A result that does not fit raises an error that says how much memory it needs, where the job was killed; `gquantiles` samples instead, with a warning.
* `gquantiles` with multitasking is exact up to `CONFIG["max_data_size"]` values, as in one process. Beyond it, quantiles among the 100,000 lowest or highest values are exact.
* `gdb_init` and `gsetroot` remove leftovers of interrupted writes only from a database whose `tracks` directory you own.
* A database with a directory under `tracks/` linked from another file system is scanned at every open; a change there could be missed when the clocks of the two disagree.
* `gtrack_create_dirs` applies `mode=`.
* `gsummary` and negated `gscreen` of a comparison are slower in one process, by up to about 40%, because missing values are now told apart; `gtrack_attr_set` takes about 3 ms instead of 1 ms on a network file system.
* Track and interval set directories can hold empty `.attributes.lock` and `.iattr.lock` files; tools that list these directories will see them.

### Features

Hi-C and other 2D tracks:

* `gtrack_2d_import_cool` imports a `.cool` or `.mcool` matrix, raw or balanced, and `gtrack_2d_export_cool` writes 2D points tracks to these formats. They need h5py (`pip install "pymisha[cool]"`).
* `gtrack_2d_gen_insu_track` computes an insulation track from contact tracks, for `gtrack_2d_get_insu_doms` and `gtrack_2d_get_insu_borders`.
* `gdb_install_redb` creates the restriction fragment files and tracks of an enzyme for any genome.
* `gtrack_2d_import_contacts(fends=)` takes `.pairs` files and places each read at its fragment end.
* `gextract_matrix` takes 2D intervals of one size with `iterator=(w, h)` and `band=`, and returns one matrix per interval.
* `gextract_2d_to_npy` writes a 2D expression, in square bins near the diagonal of every chromosome, as `.npy` arrays.
* `quantile` virtual tracks of 2D tracks.

Machine learning:

* `ml.WindowDataset(contacts=)` adds the contact map of each window, from a `gextract_2d_to_npy` directory.
* `ml.WindowDataset` serves training loops with their own sampler: `ds.windows(indices)` gives the windows of these samples, `ds.read(indices)` or `ds.read(windows)` reads them, and `ds.n_windows` is the number of samples in an epoch.
* `seq=` in `gseq_onehot`, `gextract_windows`, `ml.WindowDataset` and `gtrack_create_from_model` reads the bases from a FASTA or another database with the same chromosomes, and the tracks from the open one.
* `gtrack_create_from_model` takes `binsize=` for tracks of another bin size than the model's, `intervals=` to score part of the genome, and `heads=` as a dict of head to track name.
* `gtrack_writer` runs across processes and nodes, with `rank=`, `world_size=` and `staging=`; `gtrack_writer_finish(staging)` then creates all the tracks or none.
* Queries of model virtual tracks that need more than 20 million output bins run in pieces in `gextract`, `gsummary`, `gquantiles`, `gdist` and the functions built on them; they were refused.

Other:

* `gextract(keep_order=True)` returns the rows in the order of the input intervals.
* `gextract_matrix(pad=True)` takes windows that run past a chromosome end, with NaN there.
* `gtrack_export_bigwig` takes a list of tracks and exports `workers=` of them at a time.
* `ifelse()` in an expression takes a compound test, such as `ifelse(a > 0 & b > 0, x, y)`, and tests on `CHROM`.
* An expression that joins a virtual track of a track with one on the sequence or on intervals needs no iterator: the track gives it.
* `gtrack_var_set` stores DataFrames and numpy numbers. R misha reads the DataFrames, one-dimensional arrays and lists of strings it writes, and `gtrack_var_get` reads R variables compressed with bzip2 or xz.
* `gtrack_attr_import` removes an attribute given as an empty string, and takes a table with read-only attributes if they do not change, so the table of `gtrack_attr_export` can be edited and imported back.
* `gdb_install_intervals` keeps the annotation columns of the `cgi` and `cytoband` sets.
* Name patterns of the listing functions take POSIX classes such as `[[:digit:]]`.
* `CONFIG["permissions_umask"]` takes a string of octal digits (`"0007"`).
* `iterator=` takes `FixedRectPolicy` and `TrackRectsPolicy` objects.
* Errors in an expression name the missing track, or the Python spelling of an R function or operator. If the track is on disk but not listed, they say to call `gdb_reload()`.

### Performance

* Queries that iterate a 2D track read only the parts of it that the intervals reach, and `gextract(file=)`, `gquantiles`, `gsummary` and `gcis_decay` no longer hold all the contacts: the median of 339 million contacts takes 17 s and 2.9 GB instead of 308 s and 63 GB.
* `gpileup` is more than twice as fast.
* `gtrack_import` reads and writes a block at a time, so memory no longer grows with the file: 2.6 billion WIG records take 170 MB, where they needed over 300 GB.
* `gextract`, `gseq_extract`, `gseq_kmer_dist`, `gseq_pwm_edits`, `gintervals_summary` and `gintervals_quantiles` of intervals out of genome order are about as fast as of sorted ones: 21 ms instead of 488 ms for `gseq_extract` of 3,000 intervals.
* `gextract(file="x.parquet")` compresses and writes in several threads, up to 4 times faster.
* Expressions with `np.where`, `np.isnan`, `np.isinf`, `np.isfinite` and `np.nan_to_num` run in several processes.
* Creating virtual tracks and short calls with many of them are faster on tracks with a file per chromosome: `gextract` of 64 virtual tracks over one window takes 7 ms instead of 15 ms.
* Short `device=` calls are 2 to 4 times faster on such tracks.
* `gseq_onehot`, `gextract_windows` and `ml.WindowDataset` encode sequence up to 6 times faster, and the input of models is prepared about 10 times faster.
* `gtrack_writer` takes about a fifth less time for many tracks on a network file system.
* `gseq_kmer_dist` needs about a fifth of the memory on long intervals.

### Fixes

* `gtrack_import`, `gtrack_import_fragments`, `gtrack_array_import` and the readers of chromosome sizes and aliases take a `"` as any other character; rows between two of them were lost without a word.
* Ctrl-C stops `gextract(file=)`, `gquantiles`, `gsummary` and `gcis_decay` over a 2D track within a million rows. Other 2D scans in one process still run to their end first.
* `gintervals_update` changes only the given chromosome, refuses other columns than the set's, and updates large sets a file at a time.
* Attributes, and interval sets kept in one file, that several processes change at once keep every change. A failed or interrupted write of attributes, track variables, column names or an updated interval set leaves the old file, and reading them while another host replaces them no longer fails.
* `gtrack_attr_set` accepts a read-only attribute's present value, and a damaged attributes file raises an error instead of losing attributes.
* `gtrack_writer` refuses to write or finish in a forked process; the values were lost.
* `gtrack_create_from_model` across nodes:
    * a process started again no longer fails because its earlier run is still ending;
    * nodes that see the database at different paths work when `tracks/` is a link;
    * a track name taken by an interval set is refused before scoring, also with `overwrite=True`.
* `ml.WindowDataset(drop_last=True)` gives every rank the same number of batches; `from_spec` rebuilds a dataset with a Potts virtual track without couplings; stale `signal_start` and `signal_end` columns of the input are dropped in every mode.
* `gsynth_sample`, `gsynth_random` and `gsynth_replace_kmer` refuse an output path that is a file of the database; they overwrote it.
* `gdb_install_intervals` reads the blacklist file before anything is downloaded or installed, skips its header, `track` and `browser` lines, and refuses a file with a bad line.
* Chromosome aliases of `chrom_aliases.tsv` work in `gseq_extract_edited` and in the masks of `GpuWindows.batches`. The file is written with the database's permissions, and quoted fields over several lines and old Mac line ends are read.
* Opening a database:
    * links under `tracks/` that lead back into it no longer list tracks twice or keep the open from ending;
    * a lock left by a killed session is recognized when the clocks of the host and the file server disagree;
    * a corrupt `.db.cache` gives a rescan instead of "Out of memory".
* Hidden files under `tracks/` that are not leftovers of a track writer are no longer removed.
* `gvtrack_filter` with a list of sources, and `pandas.concat` of `gintervals_canonic` results, no longer raise.
* `gintervals_rm` keeps listing a set of the same name in a loaded dataset, and `gdataset_load(force=True)` counts names shared with other datasets as R does.
* `exists` and `size` of a 2D virtual track shifted off the chromosome are 0, not NaN, in an expression with a variable.
* `gtrack_array_extract` checks `intervals_set_out` before it extracts.
* Interval functions given the name of a set that does not exist say so; some raised `AttributeError`.
* `pymisha.__version__` in a source checkout is the checkout's version; it was that of another installed copy.
* Ctrl-C stops a call that runs forked workers (`gtrack_export_bigwig(workers=)`, `gtrack_import_set`, `gextract` by tracks, `gextract_2d_to_npy`) at once; it could wait for a worker to end, or be lost.
* `gextract_to_npy` interrupted on a network file system raises the interrupt and removes its temporary files.
* With `device=` and numpy older than 2.3, powers to 0.5 and 2 match numpy's.

### Docs and packaging

* Wheels and conda packages for Python 3.13 and 3.14. The conda packages work with every numpy from 1.26 to 2.x; each accepted one minor release.
* The manual has the language of track expressions, tables of every `CONFIG` key and environment variable, and the settings under a memory limit; the parity page lists the values that differ from R misha.
* The genomes tutorial shows how to import or compute a mappability track.
* The insulation, directionality index, pile-up and single-cell Hi-C pooling recipes of the agent guides were wrong and are corrected (the pooling recipe hung on macOS and on Python 3.14), and the code blocks of the guides run as written.

## v0.37.0 (2026-12-22)

### Features

* `gtrack_create_from_model` runs across nodes: each process launched with `rank=`, `world_size=` and a shared `staging=` directory scores its share of the chromosomes, and `gtrack_create_from_model_finish(staging)` creates the tracks once all have finished, all or none.
* `gvtrack_create` (model source) and `gtrack_create_from_model` take `offset=`: the model's windows start at that position on each chromosome instead of 0. The default is the model's `offset` attribute, else 0.
* `ml.WindowDataset` reads each track at its own bin size (`binsize={"atac": 32, "cage": 1}`; `y` is then a dict of one array per bin size), swaps paired strands on a reverse complement (`strand_pairs=`), moves chosen tracks with the sequence shift (`shift_tracks=`) and gives each process of a multi-GPU run its share of an epoch (`rank=`, `world_size=`).
* `ml.WindowDataset(targets=path)` reads `y` from the arrays `gextract_to_npy` wrote. `ds.spec` records the definition of each virtual track, and `ml.WindowDataset.from_spec(spec, intervals)` rebuilds the dataset.
* `gtrack_2d_import_contacts` reads 4DN `.pairs` files (plain, gzipped or bgzipped) directly; `min_mapq=` keeps the pairs whose two mapping qualities are at least that.
* Chromosome names are resolved through `<groot>/chrom_aliases.tsv`, as in R misha, in every function. `gdb_build_genome` writes the file for NCBI genomes and `gdb_install_intervals` extends it.
* `gtrack_prefetch(tracks, intervals=None)` reads track files into the page cache ahead of a scan or an ML epoch on a network file system.
* `gtrack_ls(pattern=)` and the `ignore_case`, `perl`, `fixed` and `use_bytes` options of the listing functions, `gtrack_info(validate=)`, `gintervals_rm(db=)`, `gtrack_array_extract(intervals_set_out=)` and `gdir_create(mode=)`, as in R misha.
* `gsynth_load` reads a model R misha saved with `saveRDS`.
* Wheels for Intel Macs, and for Python 3.10 on macOS.

### Performance

* `gdb_init` and `gsetroot` read track names from the database's `.db.cache`, shared with R misha, and rescan only when something changed: a warm open of a 160,000-track database takes 0.25 s instead of 5.5 s.
* Scans of Dense tracks and of `sum` and `avg` virtual tracks of them, and the sequence reads of `gseq_extract`, `gseq_onehot` and `gextract_windows`, ask for the pages of a buffer (at most 64 MB) before reading it: in one process, scattered reads that are not in the page cache are 5 to 8 times faster on NFS. `PYMISHA_DISABLE_READAHEAD=1` turns it off.

### Changes

* pymisha now needs numpy 1.26 or newer and pandas 2.2 or newer.
* An idle session releases the Dense track files it keeps mapped after 30 seconds, so another process can remove the tracks.
* `gextract(intervals_join="intervals")`, `gintervals_chrom_sizes`, the 2D `gintervals_intersect`, `gintervals_2d_union`, `gintervals_2d_band_intersect`, `gtrack_array_extract` and `gintervals_pwm_hits` return the database's chromosome names for an alias such as `1` for `chr1`, as R does.
* `gsynth_score` gives R misha's scores exactly; they could differ in the last float digit.

### Fixes

* 2D `gextract`, `gscreen`, `gsummary` and `gquantiles` give the same results, limits and errors with `CONFIG["multitasking"]` on as off; `gextract(file=)` holds a bounded number of rows; Ctrl-C raises `KeyboardInterrupt`, in one process only once the running scan has ended.
* `progress=False` prints nothing; C++ scans and multitasking calls printed `N%...` all the same.
* `ggenome_implant(create_trackdb=True)` refuses an existing `trackdb_path` unless `overwrite=True`; it deleted the directory.
* `gintervals_annotate(intervals_set_out=)` saves the annotated intervals; it saved an internal table.
* `gintervals_2d_intersect` and `gintervals_2d_union` accept intervals set names.
* `gsummary`, `gquantiles` and `gscreen` given R's positional `band` raise an error that names `band=`; `gscreen` no longer ignores an iterator passed third.
* Pickles written under numpy 1.x are read under numpy 2.

## v0.36.0 (2026-12-21)

### Features

* `gtrack_create_from_model` takes a list of models, one per device, and scores the genome on all of them. Each chromosome is batched on its own, so a model sees the same windows in the same batches however many devices ran.

### Fixes

* `gtrack_create_from_model` uses the model's `stride` attribute when `stride` is not given, as `gvtrack_create` does; since 0.34.0 it used the whole output span.
* `ml.WindowDataset` ignores `signal_start` and `signal_end` columns of its input, such as another dataset's `intervals`. With `pad=True` they could misalign the signal with the sequence.
* Chromosome files written by `gtrack_writer` take `CONFIG["permissions_umask"]`, like the other database files.

## v0.35.0 (2026-12-20)

### Features

* `ml.WindowDataset` can redraw crops each epoch with `samples_per_region`, shift sequences with `shift_max` and randomly reverse complement examples with `reverse_complement=True`. Use `pad=True` to keep chromosome overhangs with all-zero bases and NaN signal bins.

## v0.34.0 (2026-12-18)

### Features

* `gtrack_create_from_model(model, heads=None, prefix="", suffix="", stride=None)` writes a sequence model's output over the whole genome as Dense tracks, one per head, in a single pass of the model.

### Performance

* Extracting many `sum` or `avg` virtual tracks of Dense tracks with shifts is about 4 times faster through `gextract_matrix` and the `ml` datasets and loaders, and repeated `gextract` calls no longer list and map the same track files again. Values are unchanged.

## v0.33.0 (2026-12-16)

### Features

* `gextract` runs 2D tracks in several processes, one or more chromosome pairs each.

## v0.32.4 (2026-12-16)

### Fixes

* `masked.count` and `masked.frac` with `device=` and in `gextract_torch` are 0 at the end of a short sequence file, as on the CPU.

## v0.32.3 (2026-12-16)

### Fixes

* An edit elsewhere on a chromosome no longer changes `masked.frac` (and other per-base fractions) of a read past the end of a short sequence file.
* `masked.count` is 0 on a bin that starts at the end of a sequence file shorter than its chromosome, as past it and as in R misha (it was NaN).

## v0.32.2 (2026-12-16)

* Fix a test that failed with torch 2.15: its edits did not always change the motif score it checks.

## v0.32.1 (2026-12-15)

* Update the documentation and test NumPy integer overflow behavior across versions.

## v0.32.0 (2026-12-15)

### Features

* `gpileup` sums cis contacts of POINTS tracks on a grid centered on each anchor (or over all anchors), reading each track once per strip instead of one rectangle per anchor and cell. Pool replicate tracks and set `workers=` to process chromosomes in parallel.
* `gextract_variants` takes `device=`. Repeated single-strand Potts windows can reuse the original energy and score substitutions by their field and coupling differences.
* `potts.max` with `max_edits=1` runs on torch. Extended `potts.max` on 1 bp bins is scored on contiguous sequence there, much faster on long runs.
* Numeric expressions in `gextract`, `gscreen`, `gextract_torch` and `gextract_variants` accept R's `ifelse`, `plogis`, `pmax` and `pmin`, with R's handling of missing values.

### Fixes

* Length-changing edits near a short sequence file’s end pad missing bases with N. Unanchored insertions at the chromosome end now warn when dropped.
* GPU cache cleanup only removes abandoned PyMisha staging directories. Existing caches remain readable.
* `gdb_install_gc_track(overwrite=True)` keeps the previous track if building or publishing its replacement fails.
* Model predictions stay independent when a scorer reuses an output buffer. Modifying a `WindowDataset` batch in place leaves later reads unchanged.
* Sequence virtual tracks apply substitutions over missing bases in short sequence files. Unedited masked counts retain their behavior at the file boundary.
* Edit builders, edited tensor extraction and track writers reject fractional coordinates. Track writers and fragment imports require integer bin sizes. Variant positions outside the signed 64-bit range raise an error.
* Fragment imports preserve literal barcode names such as `NA` and `NULL`.

## v0.31.1 (2026-12-14)

### Fixes

* `WindowDataset` no longer refuses reads after `gdir_cd` back to its own directory when the path goes through a symbolic link (macOS `/var`).

## v0.31.0 (2026-12-14)

### Features

* `gvtrack_create` takes a model or a function as `src`. A model (an object with `seq_len`, `bin_size`, `track_names` and `score(codes)`, codes 0..3 = A, C, G, T and 4 = N or past a chromosome end, as in `gseq_extract_edited`) is run on the windows the query needs, placed as whole-genome inference places them with a bin size as the iterator and centred on each interval with an intervals iterator; a function gets the iterator intervals and returns one value per row. Both work in `gextract`, `gscreen`, `gsummary`, `gquantiles`, `gdist`, `gtrack_create`, `gtrack_smooth` and `gextract_variants`.
    * `head=` picks one of the model's outputs by name.
    * `stride=` sets the step between the model's windows for one virtual track.
    * A model may have an odd number of output bins, and `score` may return a dict by head name with heads of one value per window next to profile heads. If `score` has a parameter named `heads`, it gets the heads the query reads.
    * `gextract_variants` with `variants=None` and a model scores every substitution in the row itself; a function source takes the substitutions through a `variants` parameter.
    * `gtrack_create` and `gscreen` over a model or function source run in pieces, so genome-wide tracks can be written (not with `device=`, a filter, or iterator intervals that overlap after the shifts).
    * `device=` and `gextract_torch` take model and function sources; a model's output already on the device is used there without a copy.
* The `gseq_edit_*` builders take intervals as their first argument (`gseq_edit_shuffle(sites, k=2)`), one edit per interval, other columns kept; `row=` addresses edits by output row. `gintervals_repeat(intervals, n)` repeats each interval `n` times. The old `row, start, ...` form still works.
* `gvtrack_create(edits=, anchor=)`: sequence (pwm, edit distance, kmer, masked, potts) and model virtual tracks read the genome with edits applied, so `gextract(["pred", "pred_ko"], ...)` compares a prediction with and without a knockout.
    * A table with `chrom` edits the genome; a table with `row` gives each iterator row its own edits (`gextract` only, without `device=`).
    * `anchor` (`"center"`, `"left"`, `"right"`, or `None` to keep lengths) says what stays in place when an edit changes the length.
    * Shuffles need torch; give `seed=` when one table goes to several virtual tracks.
    * A function source with an `edits` parameter receives the edits that meet its intervals.
    * Not in `gextract_variants`; not with `device=` for sequence virtual tracks.
* A model with a `cache_key` attribute has its outputs cached for the session, so later queries score only new windows. `CONFIG["model_cache_size"]` sets the size (about 1 GB by default, 0 to disable); `gvtrack_cache_clear()` empties it.
* `gseq_model_score(model, windows, edits=None, anchor="center", heads=None)` scores windows you place yourself and returns a `(windows, bins, heads)` array.

### Changes

* `gtrack_writer`, `gintervals_save` and replacing an interval set lock the tracks directory while they publish: a second publication in the same session is refused, another process waits up to 60 s. `gtrack_writer` rolls back only the tracks it published.
* `gintervals_save` refuses the name of an existing track, as in R.
* `gextract_to_npy` refuses expressions that are not element-wise and sampling virtual tracks, and checks scope coordinates and chromosome names.
* `WindowDataset` drops its cache when virtual tracks or track contents change in the same session; a `gtrack_modify` in another process is not noticed.

### Fixes

* `MemQuadTree.h` builds with GCC 11 (a missing include).
* `gsample_matched` returns an empty table when no window fits; `gtrack_import_fragments` refuses fragments with start >= end.

## v0.30.2 (2026-12-13)

### Fixes

* A thread that calls pymisha in a loop no longer keeps other threads' calls waiting forever (seen on Python 3.10): the call lock is handed to a waiting thread.
* On Python 3.10, a module variable is hidden from an expression when an enclosing function has a local of that name, as on Python 3.11 and later.

## v0.30.1 (2026-12-13)

### Fixes

* Type annotations pass mypy under current and older numpy; no change in behaviour.

## v0.30.0 (2026-12-13)

### Features

* `gsetroot()` takes a FASTA with its `.fai` index: a genome without tracks, read by all sequence functions on the CPU and the GPU.
* `mask=` on `gseq_extract_edited`, `gseq_edit_ism`, `gseq_onehot`, `gseq_extract` and `GpuWindows.batches`: genome bases inside the given intervals read as N, for held-out regions.
* `gscreen`, `gsummary`, `gquantiles`, `gdist`, `gcor`, `glookup`, `gpartition`, `gtrack_create`, `gextract_matrix` and `gextract_windows` take `device=`: the expressions are evaluated and reduced with torch on that device, and the result is the one the CPU returns.
* Expressions on a device take more numpy functions: `np.square`, `np.rint`, `np.trunc`, `np.exp2`, `np.signbit`, the trigonometric and hyperbolic functions and their inverses, `np.arctan2`, `np.hypot`, `np.logaddexp`, `np.copysign`, `np.float_power`, `np.mod`, `np.fmod`, `np.floor_divide`, the arithmetic and comparison functions (`np.add`, `np.greater`, ...), `np.logical_xor`, `np.float32` and `np.float64`.
* `gpu_clear()` frees the tracks and the genome that calls with `device=` keep in device memory.
* `gextract(device=)` takes `file=`, `intervals_set_out=`, `intervals_join=` and `vars` (numbers).
* `gextract_torch` evaluates more virtual tracks: the position functions (`max.pos`, `min.pos`, `first.pos`, `last.pos`, `sample.pos`), `weighted.sum`, `global.percentile`, vtracks on an intervals source (`distance`, `distance.center`, `distance.edge`, `coverage`, `neighbor.count`), Array tracks with `gvtrack_array_slice`, and filters on `nearest`, `lse` and `sample`.
* `gextract_torch` evaluates the sequence virtual tracks `pwm.max.pos`, `pwm.count`, spatial PWM weights, `kmer.count`, `kmer.frac`, `masked.count`, `masked.frac` and the `potts` family.
* `gseq_pwm`, `gseq_kmer` and `gseq_potts` take tensors of base codes and `device=`, and score them with torch.
* `gsynth_sample(device=)` samples with torch on that device.
* `gtrack_writer.write()`, `gtrack_create_dense` and `gtrack_create_sparse` take torch tensors.
* On a device, expressions take `START` and `END`, `CONFIG['max_data_size']` limits results as on the CPU, and very long intervals and `GpuWindows` construction use less device memory.

### Fixes

* `gdb_create_genome` failed for every genome with the default `verify_checksum=True`, since no checksum files are published; it now warns and goes on.
* `gtrack_writer`: an interval that starts on a bin and runs to the chromosome end fills every bin it covers (only the first was written, the rest were NaN).
* `gpartition` and `gcor` with virtual tracks merge overlapping and touching scope intervals, as without virtual tracks; `gcor` gives each pair its own iterator, and a scope without values gives n = 0.
* `glookup` with virtual tracks puts a value that falls on a break in the bin that ends there, and evaluates all expressions over one iterator, as without virtual tracks.
* Equal-width breaks are binned as in the C++ on the Python paths of `gpartition`, `gdist`, `gbins_*` and `glookup`.
* A Sparse track named as the iterator no longer counts an interval twice when it spans two touching scope intervals.
* A virtual track parameter given as a one-element tuple or array is read as the number (it was ignored).
* `gextract(colnames=)` with a name "intervalID" raises a clear error.
* `gextract_torch` and `gextract(device=)`:
    * PWM scores: the prior is added after a count matrix is normalized, and the log table is the CPU's, so `pwm.count` at a threshold equal to a score matches.
    * An iterator of more than 16.8M intervals returned short interval IDs or raised.
    * An indexed track with no data on a chromosome could not be read.
    * `%` gives numpy's sign for a zero remainder.
    * Arithmetic follows numpy's result types: an integer result (a comparison times a number, `np.where(c, 1, 0)`, `START`) with a float is float64, not float32; `-`, `//` and `**` on comparisons no longer raise; a number divided by a track is the exact quotient.
    * `START` and `END` are integers, as on the CPU; an expression that fails raises `pymisha.error`, as on the CPU.
    * `gextract_torch(dtype=)` refuses a dtype that is not a float type.
    * `masked.count` and `masked.frac` with a shift past the chromosome end give NaN, not an IndexError; `dim` on a virtual track of a 1D source is ignored, as on the CPU.
    * `gseq_extract_edited` and `gseq_edit_ism` refuse non-ASCII strings (they shifted the rows after them) and float codes; `gseq_edit_shuffle` refuses a negative seed.
    * A track that does not fit in the device memory next to tracks kept from earlier calls is loaded after they are dropped.
    * `np.sign` of NaN, `np.minimum`/`np.maximum` of a comparison and a number, and arithmetic of a comparison with a number give numpy's values.
    * Repeated column names no longer mix columns.
    * Data kept on a device (a `GpuWindows`, for example) raises when used after switching to another database; it returned wrong values.
    * Per-chromosome sequence files named `chr<name>.seq`, a FASTA with one base per line, and the chromosome names M and MT are read.
* `gseq_extract_edited` and `gseq_edit_ism` read code values other than 0-3 as N.
* `gsetroot` on a FASTA symlink finds a `.fai` next to the link.
* `vars=`, or a virtual track evaluated in Python, no longer changes the result of `gsummary`, `gquantiles`, `gdist` and `gscreen` over an unsorted or overlapping scope (the scope is merged, as without them); `gscreen` keeps the rows where the expression is true and a virtual track is NaN; `gdist` returns float counts.
* A virtual track on an intervals source with no iterator raises R's error in `gsummary`, `gquantiles` and `gdist` (they iterated the scope intervals).
* A virtual track on a Sparse track, alone, with no iterator iterates the track's intervals, as R (it iterated the scope intervals).
* `gcor` raises R's error for a pair of expressions that cannot share an implicit iterator (two Sparse tracks, Dense tracks of different bin sizes) instead of pairing their values by position.
* A Sparse or Array track named as the iterator is no longer limited by `CONFIG['max_data_size']`.
* `gextract` with `vars=` and a virtual track iterates the virtual track's source, as without `vars=`.
* `giterator_intervals` merges an overlapping scope, as R (it returned duplicate and partial bins).
* An iterator of 0, a negative number (but -1) or a bool, and a DataFrame iterator with an empty, inverted or out-of-range interval or an unknown chromosome raise R's errors (they ran, or the bad intervals were dropped).
* `gvtrack_create(params=)` takes a 0-d array.
* With `device=`: an empty iterator DataFrame gives the CPU's result (it read the whole scope), and bad scope intervals raise `pymisha.error`, as on the CPU.
* Expressions on a device: comparisons (also chained), `&`, `|`, `^`, `~` and unary `-` follow numpy's result types, so numpy bool scalars and integers past int64 work as on the CPU (`START > 0.5` raised in a new process); an expression that gives a number has numpy's value and dtype (`"0.1"` was float32); `x ** 2` of a comparison, `np.round(x, d)` and `np.clip(x, None, None)` give numpy's values; `//` gives inf where the quotient overflows; a numpy function that torch lacks raises `NotImplementedError` when given track values, as do uint64 and long double values.
* `gextract`, `gscreen`, `gcor` and `gpartition` with `vars=` or a virtual track evaluated in Python return an empty result when no iterator interval falls in the scope (they raised).
* `CONFIG['max_data_size']` limits only the results of `gsummary`, `gquantiles`, `gdist`, `gscreen`, `gcor` and `gpartition` with `vars=` or virtual tracks, as without them; `gpartition` raises R's error when its result exceeds it.
* `gbins_summary` and `gbins_quantiles` merge an overlapping scope (bins were counted twice).
* `giterator_intervals` finds the implicit iterator of any track expression, not only of a track name.
* `gtrack_smooth` takes an expression of virtual tracks over Dense tracks; `gtrack_create` refuses an intervals-source virtual track without an iterator, as R.
* `gsummary` with `vars=` gives an infinite Mean for infinite values (it was NaN).
* FASTA genomes: the `.fai` is checked when opened, and a read whose index no longer matches the file raises (it returned line ends among the bases); a gzip file is refused whatever its name; a record of length 0 no longer breaks device functions; a forked child no longer removes its parent's genome at exit; `gtrack_create_dirs`, `gdb_install_gc_track`, `gdb_convert_to_indexed` and `gdb_subset` refuse a FASTA genome with the usual message.
* A database with a `seq/genome.fa` next to its own sequence files reads its own files.
* Device functions read the genome again after its files are rewritten.
* `GpuWindows.batches` reads strand -1 windows reverse complemented with their targets reversed, as `gseq_extract` (the strand column was ignored).
* `mask=` refuses a row with a NaN start or end (it masked from the chromosome start); an infinite end masks to the chromosome end (it masked nothing).
* `gtrack_array_create` writes the files R's `gtrack.array.create` writes: intervals without values are left out, overlapping intervals are refused, and the track is indexed on an indexed database.
* `gdb_subset`, and `gtrack_copy` between databases, keep an Array track's column names; `gdb_subset` copies `chrom_aliases.tsv` and `pssms/`.
* `gtrack_writer.write` refuses an interval that starts after its end (it was dropped).
* `gdb_build_genome` checks `naming`, `prefix`, `gene_sets` and the blacklist file before downloading.
* `gextract(colnames=)` and `gextract_torch(colnames=)` refuse a repeated name or the name of a column they add (`chrom`, `start`, `end`, `chrom1` ... `end2`, `intervalID`), as R misha does.
* `gscreen`, `gtrack_create` and `giterator_intervals` raise for `band` with 1D intervals, as the other functions do.
* `gdb_install_intervals` and `gdb_build_genome` install a RepeatMasker set for every class in the file, named with the class in lower case in every naming (`rmsk_line`, `rmsk_dna_qmark`), with the columns `strand`, `name`, `class` and `family`, as R misha does. This renames the default-naming sets earlier releases wrote (`rmsk_LINE` is now `rmsk_line`); with `overwrite=True` a set under the old name is removed.
* `gdb_build_genome` and `gdb_install_intervals` check `sets` before downloading: a string is one set, a name may be shortened to its start (`"cyto"`) as in R, `None` installs nothing, and unknown names or sets the source never provides are errors. RepeatMasker classes that differ only by case, or that make an invalid set name, are refused before any set is written.
* `gextract_torch` truncates a float iterator to an integer, as `gextract` does.
* Track expressions on a device: the smallest integer `//`, `%` or `np.fmod` by -1 no longer crashes the process; `np.clip` follows numpy for integer bounds outside the dtype and for a number as its first argument; `np.sign` of a float16 NaN is NaN; results that are not numbers (`1j`, `None`, strings) raise as on the CPU; comparisons with `None` or strings follow numpy; uint16 and uint32 results are computed, and comparisons with uint64 and long double values are exact; `vars` keep numpy bools and 0-d arrays as numpy types; numpy dtypes can be passed as arguments; integer `//`, `%` and `np.fmod` are faster.
* Empty scopes raise the errors R raises (tracks in different formats or bin sizes, unknown names) and otherwise give an empty result, the same with and without `vars=` and `device=`. An expression with no track and no iterator is refused, as in R.
* `device=` checks the strand column of every scope.
* `gsummary`, `gquantiles`, `gdist` and `gscreen` with `vars=` read the scope in pieces (about 7 times less memory on 10 million bins).
* `gquantiles` with `vars=`, `gbins_quantiles` and `gintervals_quantiles` give R's quantiles for infinite values.
* `CONFIG['max_data_size']`: with `intervals_set_out` it limits each chromosome of the saved set; `gbins_summary` and `gbins_quantiles` limit the number of bins; `gintervals_summary` and `gintervals_quantiles` limit the result rows; 2D results of `gextract`, `gscreen` and `giterator_intervals` are limited. All as R does.
* An empty result with `intervals_set_out` saves an empty set with its value columns, and `gbins_summary` of an empty scope gives 0 intervals per bin.
* `giterator_intervals` returns the rectangles of a 2D expression, checks the expression (without reading data) for every iterator R checks it with, and returns a frame with `intervalID` for an empty relative scope.
* `gscreen`, `gtrack_create` and `gtrack_smooth` refuse a Dense track with a virtual track of another bin size when no iterator is given.
* Expressions evaluated on the C++ path no longer print numpy warnings.
* Unknown keyword arguments of the query functions raise `TypeError` (`file=` on `gscreen`, `glookup` and `gpartition` was silently ignored).
* A DataFrame scope with no `chrom` or `chrom1` column, or a missing intervals set, gives the same error on every path.
* Device calls on a database with many contigs check only the sequence files they read (the per-call check had made them several times slower).
* `GpuWindows.batches` honours the strand of a saved intervals set.
* A `.fai` with blank lines, CRLF or lone-CR line ends is read the same way by `gsetroot`, CPU reads and device reads; errors about a FASTA genome name the FASTA and its `.fai`; `gsetroot` refuses a FASTA path with a line break.
* `gtrack_import_set`, `gtrack_create_pwm_energy`, `gdb_set_readonly_attrs` and `gdb_install_intervals` refuse a FASTA genome with the standard message.
* `gsynth_sample(mask_copy=)` on a device refuses the same intervals as the CPU.
* `gdb_subset` writes a cut `chrom_aliases.tsv` with LF line ends, as R.
* `gtrack_writer` creates its tracks when the block ends after a `gdir_cd` (it lost them on an indexed database), and refuses to write or finish while another database is set.
* Track expressions on a device refuse (`NotImplementedError`) what they cannot compute as numpy does: ufunc methods and other numpy reductions of a track value (also inside a list, tuple or dict), indexing a track value (except `x[...]` and `x[:]`), `in` a track value, builtin `min`/`max` of track values, uint64, long double and complex results, and a 0-d array result with `vars`.
* On a device, `np.clip` drops a Python int bound at the limit of the input's dtype as numpy does, a signed integer is compared with a uint64 exactly, and `np.where` and the logical functions take a condition that is not a number (`None`, a string).
* Expressions with `vars` can call `abs`, `min`, `max`, `round`, `float`, `int` and `bool` on the CPU.
* `gintervals_quantiles` gives NaN for intervals with no value when the expression has a virtual track, a band, 2D intervals or an intervals iterator (it raised IndexError).
* A scope that is not a DataFrame, a set name or a dict of columns raises "Invalid format of intervals argument" with `vars=` and `device=` too.
* A scope naming a chromosome both ways ("1" and "chr1") is no longer counted twice with `vars=`.
* `gsummary`, `gquantiles` and `gdist` accept `vars=` and caller variables with 2D scopes and `band`.
* `glookup` and `gsample` are limited by `CONFIG['max_data_size']` as in R.
* An empty percentiles list raises the same error on every path.
* FASTA genomes: kmer, masked, pwm and potts virtual tracks raise when the FASTA cannot be read, with `gseq_extract`'s error, instead of returning 0 or NaN.
* FASTA genomes: numbers in the `.fai` are digits only up to 2^63-1, and contig names must be UTF-8 without spaces or control characters; `gsetroot` on an unreadable FASTA raises `pymisha.error` naming it.
* Device reads never cross a chromosome boundary: a sequence file shorter than `chrom_sizes.txt` reads N past its end, and a FASTA changed since `gsetroot` is refused with a message to call `gsetroot` again.
* On a device, a missing `.seq` file fails only calls that read that chromosome, and a sequence file replaced by a rename that keeps its size and mtime is read again.
* With a bin size as the iterator, `gextract_torch` and the summary functions with `device=` no longer slow down with the number of contigs; with a DataFrame iterator, and in `gextract(device=)` and `gextract_windows(device=)`, the time still grows with it.
* `gdb_mark_cache_dirty()` does nothing on a FASTA genome, as in R.
* `&` and `|` inside a call's arguments no longer swallow the other arguments: `np.where((a > 0.1) & (a < 0.3), 1, 0)` works.
* With `vars=`, `gsummary`, `gquantiles`, `gdist`, `gscreen` and 2D extraction accept `abs`, `min`, `max`, `round`, `float`, `int` and `bool`, a result of the wrong length or shape raises the same error as without `vars`, errors in the expression are `pymisha.error`, and `np.add.outer(...)` no longer crashes Python.
* With `device=`, numpy's positional `out` argument and `nan_to_num(copy=False)` raise `NotImplementedError` instead of being ignored; `np.power(x, 0.5)` and powers to 2 or -1 are computed as numpy computes them; numpy names in set and dict literals compare as in numpy; `min([], default=x)` and `x[::1]` work.
* Expressions no longer see pymisha's internal variables. `glookup`, `gpartition`, `gintervals_summary`, `gintervals_quantiles`, `gbins_summary`, `gbins_quantiles` and `gsample` see the caller's variables and functions, also those local to the calling function; `gcor` sees none.
* A virtual track with a dimension projection refuses a 1D iterator, as in R: over a 2D scope, give a 2D iterator.
* A constant expression accepts an explicit 2D iterator; overlapping 2D scope intervals with an explicit 2D iterator raise, as in R.
* `gsample` accepts a track name, an intervals set or a DataFrame as the iterator, and samples virtual tracks over more iterator bins than `max_data_size`.
* Empty scopes: a set given by name is checked like the loaded set; `gbins_summary` and `gbins_quantiles` check the bin and value expressions together; `gcor` over an empty 2D scope returns NaN; an unknown iterator name raises; `gintervals_summary` and `gintervals_quantiles` save no intervals set; `gextract` over an empty scope is fast again.
* `gtrack_create` of an expression with no track and no iterator raises, as in R.
* `gintervals_summary` and `gintervals_quantiles` write the database's chromosome names.
* `gdb_install_intervals(sets=())` is an error, as in R; `sets=None` still installs nothing.
* Reading a FASTA shortened since `gsetroot` says to call `gsetroot` again, on the CPU as on the device; device errors name the FASTA, not the private temporary root.
* FASTA genomes with non-ASCII contig names or paths open under a non-UTF-8 locale (`LANG=C`).
* With a CUDA device, `x ** 1.0` and `np.power(x, 1.0)` return `x` exactly.
* Track expressions can no longer reach modules outside numpy through numpy attributes (`np.ctypeslib.ctypes`), nor numpy's file and introspection functions (`np.load`, `np.save*`, `np.loadtxt`, `np.genfromtxt`, `np.fromfile`, `np.memmap`, `.tofile`, `.dump`, `np.info`, `np.testing`, ...): they raise an "Unsafe expression" error.
* `gsample` returns NaN values, as R does, and counts overlapping scope intervals once for virtual tracks.
* A virtual track with a dimension projection next to a 2D track needs an explicit iterator, as in R.
* FASTA genomes at paths that are not UTF-8 read on the device, and errors that name such a path are `pymisha.error`, not Unicode errors.
* Track expressions also refuse numpy's test runners (`np.test`), `np.lib.add_newdoc`, and `tofile` / `dump` reached through any numpy object.
* Expressions see the calling function's local variables, including the variables of enclosing functions that it uses itself, then its module's variables; an expression in a class body or a generator expression inside a function sees that function's variables. Otherwise a variable of an enclosing function that the calling function does not use is an error: use it in the function or pass it with `vars=`.
* `abs`, `min`, `max`, `round`, `float`, `int` and `bool` in an expression always mean the builtins, also when the caller has a variable of that name.
* pymisha calls made from several threads run one at a time instead of crashing; a process forked while another thread is inside a call works, and Ctrl-C while waiting raises KeyboardInterrupt.
* A sequence virtual track (kmer, masked, pwm and the others) on a database without the `.seq` file of a chromosome no longer crashes: every row of that chromosome gives 0 for k-mer counts and NaN for the others.
* Text imports (bedGraph, WIG, BED, GFF, VCF, fragments, chain files, 2D imports) treat a chromosome name that is not UTF-8 as an unknown chromosome instead of raising UnicodeDecodeError.
* FASTA genomes: a contig named `NA` or with a double quote in its name is refused, as in R.
* Track expressions take numpy attributes only from numpy modules (`np.log2`, `np.linalg.norm`) and from ufuncs (`np.add.reduce`). An attribute of any other numpy object (`np.str_.format`, `np.float32.max`) raises an "Unsafe expression" error, as do numpy's process-wide setters (`np.seterr`, `np.set_printoptions`) and `np.lib.stride_tricks.as_strided`. This holds for the functions that validate expressions (`gextract`, `gscreen`, `gsummary`, `gquantiles`, `gdist`); some others, such as `gpartition` and `glookup`, do not validate theirs yet.
* pymisha calls no longer cancel the user's `signal.alarm` or `setitimer` timer, and `CONFIG['max_data_size']` is no longer left as None when several threads call pymisha.
* `gintervals_from_bed` and `gtrack_array_import` read files holding bytes that are not UTF-8 instead of raising UnicodeDecodeError.
* Calls with a DataFrame iterator, and progress bars, no longer change `CONFIG` while they run, so threads cannot leave `CONFIG["multitasking"]` off.
* A Ctrl-C during a scan that evaluates Python expressions is no longer lost: the call stops with "Command interrupted!", and the caller's numpy error state (`np.seterr`) is no longer left at "ignore".
* `gintervals_save` refuses a chain whose source chromosome names include one that is not UTF-8.

## v0.29.1 (2026-12-11)

### Features

* `gseq_extract_edited(pad=True)` accepts windows that run past a chromosome end, with N there, as `gseq_onehot(pad=True)`.

### Docs

* The README and docs home page start with installing the pymisha plugin for Claude Code or Codex; the `using-pymisha` skill covers installing pymisha and a genome.

## v0.29.0 (2026-12-10)

### Features

* `gextract_torch()` and `gextract(..., device=)`: evaluate track expressions on a GPU with torch; tracks stay in device memory between calls.
* `GpuWindows`: training batches of sequence and binned targets served from the GPU, with reverse complement, shift jitter and cropping.
* `gseq_extract_edited()` with `gseq_edit_implant()`, `gseq_edit_insert()`, `gseq_edit_delete()`, `gseq_edit_transplant()`, `gseq_edit_revcomp()`, `gseq_edit_shuffle()` and `gseq_edit_ism()`: batches of edited sequences on a GPU, for in-silico perturbation of sequence models.
* `gseq_pwm_sample()` draws sequences from a PWM; `gsynth_sample(device=)` returns samples on the GPU.

## v0.28.2 (2026-12-10)

### Fixes

* On macOS, the half-written track of a killed import process is removed at once, as on Linux, instead of after 24 hours.

## v0.28.1 (2026-12-10)

### Fixes

* Tests of the parallel `gtrack_import_set` no longer assume at least 4 cores, and a typing fix for Python 3.10. No change in behavior.

## v0.28.0 (2026-12-10)

### Features

* Training data for sequence models: `gsplit_chroms()` holds out whole chromosomes, by name or in folds balanced by length; `gsample_tiles()`, `gsample_random()` and `gsample_matched()` (GC-matched background) return windows as intervals; and in the submodule `pymisha.ml` (`from pymisha import ml`), `WindowDataset` serves batches of one-hot sequence and track signals `(x, y, meta)`, the same for a given seed and epoch in any process, and `torch_loader()` wraps it in a PyTorch `DataLoader`. torch is needed only for `torch_loader()`.
* `gtrack_import_fragments()`: creates one Dense ATAC track per group of cells (cell type, metacell) from a 10x-style fragments file and a barcode -> group table, in one pass over the file. The values match the lab's mcATAC recipe; the per-group totals are returned and stored as track attributes. Tracks count cut sites by default; `signal="fragment"` makes fragment coverage (or, with `fragment_value="count"`, the number of fragments per bin) and `signal="midpoint"` counts fragment midpoints; `length_breaks` splits each group into one track per class of fragment length.
* `gtrack_writer()` creates Dense tracks one chromosome at a time, for values computed per chromosome such as the predictions of a sequence model with one column per output. Publication starts when the `with` block ends. Other sessions can observe individual track renames during publication. A failed write rolls back tracks published by the writer and restores the tracks it replaced.
* `gdb_subset()`: writes a self-contained database with chosen tracks, interval sets and chromosomes (and their sequence) of the current one, to copy to a machine that cannot see the source. Tracks are picked by name or shell-style pattern; with `chroms`, Dense, Sparse and Array tracks are cut to the kept chromosomes. The result opens in pymisha and in R misha.
* `gextract_to_npy()`: writes track expression values in fixed bins, genome-wide, to one `.npy` file per chromosome of shape `(n_bins, n_tracks)` plus a `metadata.json`, for training code to memory-map. Values are extracted in pieces, so memory stays bounded however many tracks or chromosomes are written. A path ending in `.zarr` writes a zarr group instead.
* `gtrack_import_set()` imports its files in several processes (up to `CONFIG['max_processes']`, when `CONFIG['multitasking']` is on): 24 bigWig files of a 260 Mb genome in 1.5 s with 8 processes, 11.2 s with one. The tracks are those of a one-process import.
* The `pymisha.multitasking` logger records, at level INFO, a call that could have used several processes and ran in one, with the reason (for example an expression with a numpy function, which Python evaluates). It is silent unless enabled: `logging.getLogger("pymisha.multitasking").setLevel(logging.INFO)`. The manual lists the usual reasons and the rewrites that multitask.
* `gwith_config()`, `gwith_vtracks()` and `gwith_db()`: context managers that undo, on leaving a `with` block, the `CONFIG` values, virtual tracks or current database set inside it.
* `gdb_init_genome("hg38")` opens a database by genome name. It reads the same configuration as `gset_genome` of the R package misha.ext (`./.misha.yaml`, `~/.misha.yaml` or the file named by `MISHA_GENOMES`), so an existing setup works unchanged.
* `gdb_install_intervals(naming="tgdb")` stores the annotation sets under the Tanay lab database names (`intervs.global.tss`, `intervs.global.exon`, `intervs.global.rmsk_line`, ...). The default names are unchanged.
* `gdb_install_intervals(sets=(..., "blacklist"))` installs the ENCODE blacklist, from a local BED file (`blacklist=`) or downloaded for hg19, hg38, mm10, dm3, dm6, ce10 and ce11. It is not installed by default.
* `gdb_install_gc_track()` and `gdb_build_genome(gc_track=True)` create the `seq.G_or_C` track (value 1 at every G or C base) from the database's sequence.

### Documentation

* The agent guides are installed with the package; `gagent_guides_path()` returns their directory.
* The repository is a Claude Code and Codex plugin marketplace: `claude plugin marketplace add tanaylab/pymisha`, then `claude plugin install pymisha@pymisha`, adds the `using-pymisha` skill (Codex: `codex plugin marketplace add tanaylab/pymisha`, then `codex plugin add pymisha@pymisha`).
* The docs site serves `llms.txt` and `llms-full.txt`.
* The anti-patterns guide adds worker processes and the session state (A3b) and `avg` on Sparse tracks (A18b).

### Fixes

* A virtual track whose source is the name of a saved intervals set (`distance`, `distance.center`, `distance.edge`, `coverage`, `neighbor.count`) is now evaluated; queries stopped with "expects intervals as source". As in R misha, a name that is neither a track nor an intervals set, or that of a big intervals set, is an error in `gvtrack_create`.
* `gtrack_copy(db=...)` into an indexed database that is not the loaded one no longer leaves the per-chromosome files next to `track.dat` and `track.idx`, which doubled the size of the copy. The track directory now holds what R misha leaves.

## v0.27.0 (2026-12-04)

### Features

* `gdb_build_genome()` builds the bundled UCSC genomes (hg19, hg38, mm9, mm10, mm39, rn6, rn7, dm6, ce11, sacCer3, danRer11) and any registry recipe with `source: ucsc`; these raised `NotImplementedError` before. The build downloads the whole-genome `<assembly>.fa.gz` from the UCSC Golden Path and keeps every contig under its UCSC name (as R misha's `gdb.build_genome`).

### Documentation

* The genomes tutorial covers `gdb_build_genome`, custom registries and `gdb_install_intervals`; the API reference lists `gdb_build_genome` and `gdb_install_intervals`.
* The advanced agent guide no longer says `gdb_install_intervals` accepts local or S3 sources; only `ucsc`, `ucsc-hub` and `ncbi` recipes provide annotations.

## v0.26.1 (2026-12-02)

### Performance

* Faster `pwm`, `pwm.max`, `pwm.max.pos` and `pwm.count` virtual tracks (about 2.7x on typical scans); results are unchanged.
* Faster `pwm` virtual tracks with `strand=-1` and `bidirect=False` over bins wider than one base; results are unchanged.

## v0.26.0 (2026-12-01)

### Features

* `gseq_pwm()` gains `mode="scores"`, the score of every window of a sequence: the same values as a `pwm` virtual track at `iterator=1`, 3x to 6x faster than `gextract()` there (as R misha's `gseq.pwm(mode = "scores")`).

## v0.25.1 (2026-11-30)

### Performance

* Faster `gextract` on dense tracks and their virtual tracks, and on PWM virtual tracks over coarse bins, at any number of processes; results are unchanged (as in R misha 5.21.2).
* The check that warns about an overlapping intervals iterator runs in one pass instead of once per chromosome: `gextract` of four dense tracks over intervals on a 20,000-contig database 10.1 s -> 0.9 s.

### Fixes

* Reading an indexed dense track on an empty contig that follows a populated one returns NaN, not the previous contig's values (as R misha 5.10.3).
* `gtrack_modify` over an empty contig of an indexed track raises an error; it used to silently overwrite another chromosome's values.

## v0.25.0 (2026-11-27)

### Features

* New `gintervals_promoters`: strand-aware promoter windows around the 5' end of intervals, such as a TSS set. Strand 0 covers both directions.
* New `gintervals_expand` widens intervals on both sides; new `gintervals_remove_overlaps` keeps one interval per overlap group. Both follow the R misha functions of the same names.

### Documentation

* The documentation site now links the guides for LLM coding agents, which were only in the README.

## v0.24.2 (2026-11-27)

### Fixes

* `gdb_install_intervals` gene sets (`tss`, `exons`, `utr3`, `utr5`) now have a `strand` column, and overlapping features merge as in R misha, with strand `0` where their strands differ. A transcript with strand `.` gets no TSS. Rebuild existing gene sets with `overwrite=True`. Thanks to Vova Mindel (@vmindel) for the report.

## v0.24.1 (2026-11-25)

### Fixes

* `gtrack_export_bigwig` stops on Ctrl-C while it writes and indexes the file; it used to finish the current step first.
* `gtrack_export_bigwig` writes to a temporary file and renames it into place when done, so an export that fails or is interrupted leaves a file already at the path unchanged.
* `gtrack_import_mappedseq` reports a BAM header that lists more references than the file holds as corrupt, instead of "Out of memory".

## v0.24.0 (2026-11-25)

### Features

* New `gextract_windows` returns fixed-width windows around loci as arrays for sequence models: one-hot DNA `(N, 4, L)` uint8 and track values `(N, T, L')` float32, with jitter margins, strand-aware reverse complement, exclusion intervals and count filters. `gseq_onehot` one-hot encodes intervals (read in C++ straight from the sequence files) or strings.
* New `gseq_pwm_hits` and `gintervals_pwm_hits` return the position, strand and score of every motif window that passes a threshold, as R misha's `gseq.pwm_hits` and `gintervals.pwm_hits`.
* New `gseq_write_meme`, `gseq_write_jaspar` and `gseq_write_homer` write motifs in the formats the `gseq_read_*` functions read, so motifs round-trip with their metadata (JASPAR counts are rounded to whole numbers unless `round_counts=False`); the files are byte-identical to R misha's `gseq.write_*`.
* New `gseq_shuffle` shuffles sequences keeping their exact k-mer (default dinucleotide) counts, drawn uniformly; the same seed gives the same sequences as R misha's `gseq.shuffle`.
* New `gtrack_import_figwig` and `gtrack_export_figwig` read and write figwig (`.fw`) multi-track files. Requires `pip install "pymisha[figwig]"`.
* `gtrack_export_bigwig` writes bigWig files directly; UCSC `bedGraphToBigWig` is no longer needed.

### Performance

* `gtrack_import_mappedseq` reads BAM files directly and no longer needs `samtools`. Results are unchanged and the import is over 10x faster.
* `pwm.count`, `pwm.max` and `pwm.max.pos` virtual tracks and `gseq_pwm`'s C++ path (`"count"`, `"max"`) skip windows that cannot reach the threshold or the best score so far: several times faster, with identical results.

### Fixes

* `gtrack_import_mappedseq` rejects a truncated BAM (no end-of-file block) instead of importing part of it.
* `gsegment` and `gwilcox` without scipy installed find the same segments and windows as R misha: the p-value threshold is now R's `qnorm` exactly, not an approximation off by about 1e-4.

## v0.23.0 (2026-11-22)

### Breaking

* `gscreen` of an expression whose result is not logical raises R misha's error, `Expression "..." does not produce a logical result`, in 1D and 2D, multitasked or not. A number, such as `"dense_track * 2"`, `"(dense_track)"` or `"1"`, screened the bins where it was nonzero; only a bare track or virtual track name was an error. A 2D `gextract` of a logical expression over a computed track returns booleans, as over other tracks, not 0 and 1.

### Performance

* `gtrack_smooth` multitasks as R misha's `gtrack.smooth`: each process smooths whole chromosomes into their files, the same bytes one process and R write. hg38 on 128 cores, `tn5bias_mean200bp` in its 20 bp bins with a 5 kb window: 4.3 s -> 0.4 s (R 0.7 s).
* The processes of a multitasked `gextract` hand over their rows faster: they write their row count to shared memory every 65536 rows instead of every row, and reserve their rows up front. hg38 on 128 cores, 9.57 million 20 bp bins of `tn5bias_mean200bp`: 0.62 s -> 0.51 s with 2 processes, 0.48 s -> 0.44 s with 8, 0.44 s -> 0.43 s with 32 (one process 0.35 s; R 0.24 s in one process, 0.52 s, 0.34 s and 0.38 s with 2, 8 and 32).

### Fixes

* Multitasked calls report their progress, as R misha: every 3 s the mean of the processes' percentages, to the progress callback as `(pct, 100, pct)` or, without one, as text on stderr, and 100% at the end. They reported none, and the default progress bar never completed.
* `gdist` and `glookup` report their progress. They never called a progress callback, in one process either.
* The worker processes of a track-parallel `gextract`, of `gsynth` and of `gdb_create` no longer multitask, as R misha's workers: each forked processes of its own (368 from 16 workers).
* Multitasked `gcor` with `method="spearman.exact"` and several pairs of expressions applies `CONFIG["max_data_size"]` to each pair, as one process does: it applied it to all the pairs together and failed where one process succeeded. R misha's multitasked `gcor` still does.
* `CONFIG["max_processes"]`, `CONFIG["min_scope4process"]` and `CONFIG["eval_buf_size"]` may be a float or a numpy number, truncated as R misha does (8.7 is 8). Only a Python int was read, and otherwise the default applied: `max_processes = 8.0` ran one process.
* A multitasked call no longer makes a FIFO in `/tmp`, which nothing read: a killed session left it behind, and the call failed where `/tmp` could not be written to.
* A call no longer takes the exit status of the session's other child processes: a `subprocess.Popen` that ended before any pymisha call got 0 from `wait()`.

### Docs

* Each process of a multitasked call runs the session's `os.register_at_fork(after_in_child=...)` functions when it starts, though its scan does not call into Python. The notes of v0.22.0 said that the processes do not call into Python.
* Multitasked `gquantiles` samples at most `max_data_size` / (number of processes) values in each process, as R misha, so its quantiles can be approximate where one process's are exact. The notes of v0.22.0 said that multitasked values are those of one process except the sums of `gsummary` and `gcor`.

## v0.22.1 (2026-11-22)

### Tests

* The multitasking tests set the number of processes and the `max_data_size` they rely on, so they pass on hosts with few cores and little RAM, such as the CI runners. With R misha's defaults such a host runs these calls in one process, and the tests expected them to fork. The package itself is unchanged.

## v0.22.0 (2026-11-22)

### Breaking

* `CONFIG["min_intervs4process"]` and `CONFIG["min_processes"]` are removed; R misha has neither floor. `CONFIG["max_processes"]` defaults to R misha's `gmax.processes`, 70% of the cores between 1 and 32 (it was at least 4): a host of 5 cores or fewer forks fewer processes, and `max_processes = 1` means one process.

### Performance

* Multitasking works as in R misha, and whole-genome calls use it: the scope is split among up to `min(2 x cores, max_processes)` processes by chromosome, or, with a bin size as the iterator, into ranges of at least 500 kb and 50,000 bins; each process hands its result over in shared memory, and the rows come back in the order of one process. `CONFIG["min_scope4process"]` defaults to R's 10,000 bp (it was 1e9 bp per process, which kept every hg38 call in one process). The processes do not call into Python; they evaluate expressions of track and virtual track names, numbers, `+ - * /`, comparisons and `& |` themselves, and any other expression runs in one process. A DataFrame iterator no longer keeps `gsummary`, `gquantiles`, `gdist`, `gscreen`, `glookup` and the functions built on `gextract` in one process. Where the processes' shared memory cannot be mapped, the call runs in one process (R misha reports an error, except in `gextract` and `gscreen`). hg38 on 128 cores, 10.7 million 300 bp bins, a filtered `avg` virtual track: `gextract` 2.7 s -> 0.6 s (R 0.9 s), `gsummary` 2.1 s -> 0.2 s (R 0.5 s), with ±1 kb shifts `gextract` 6.0 s -> 0.7 s (R 1.6 s); `kmer.count` over chr1 and chr2 in 50 bp bins: `gextract` 5.9 s -> 0.7 s (R 0.9 s), `gsummary` 5.3 s -> 0.3 s (R 0.5 s). The rows and values are those of one process, except the sum, mean and standard deviation of `gsummary` and Pearson's `gcor`, merged across the processes in R's order (here `gsummary`'s now equal R's to the last digit).
* `gextract` builds its `chrom` column about 8 times faster (0.4 s less on 10.7 million rows).
* `gtrack_create` multitasks as R misha's `gtrack.create`: each process writes the files of whole chromosomes, which are the same bytes one process writes. pymisha does so on an indexed database too, whose track it converts after (R writes it in one process). hg38 on 128 cores: `tn5bias * 2` in 300 bp bins 1.6 s -> 0.18 s (R 0.4 s); with a DataFrame iterator of 500,000 intervals 0.6 s -> 0.44 s (R 0.4 s).
* A virtual track with a filter (`gvtrack_filter`) is computed in the C++ scanner, as R computes it: the mask is subtracted from each iterator interval after the shifts, and the function computed over the parts left. This holds for `gextract`, `gscreen`, `gsummary`, `gquantiles`, `gdist`, `gextract_variants`, the functions built on `gextract`, and `gtrack_create`, which refused such a virtual track. hg38, 10.7 million 300 bp bins under the 748,000 LTR intervals, `avg` of a dense track: `gextract` 13 s and 3.1 GB -> 2.8 s and 1.7 GB, `gsummary` 26 minutes -> 2 s; `kmer.count` over 9.8 million 50 bp bins: `gextract` 59 s -> 6 s, `gsummary` 26 minutes -> 6 s. The values are unchanged, except `lse` of a track, which merges the log-sum-exps of the unmasked parts as R does (a relative difference of up to 1e-7).

### Fixes

* `neighbor.count` of a virtual track with a filter counts each source interval once, as R misha. A source interval near several unmasked parts of an iterator interval was counted once per part.
* `gscreen` of a track or virtual track name raises R misha's error ("does not produce a logical result") instead of crashing Python.
* `gintervals_summary` and `gpartition` run in one process, as in R misha.

## v0.21.1 (2026-11-20)

### Tests

* The test that `pm_iterate` owns the `None` it returns for an empty result no longer fails on Python 3.10 under coverage, whose tracer holds references to `None`. The package itself is unchanged.

## v0.21.0 (2026-11-19)

### Breaking

* `CONFIG["max_data_size"]` defaults to R misha's `gmax.data.size`, set from the system memory and cores (70% of the RAM over 70% of the cores, at most 1e10 records; about 8.5e9 on a 1 TB, 128-core host) instead of 10,000,000. The same calls fail or sample (`gquantiles` and the like) as in R on the same host, and results that stopped with "exceeded the maximum allowed" now complete, using the memory they need. For the old limit, set `pm.CONFIG["max_data_size"] = 10_000_000`.

### Features

* New `gintervals_import_bigwig` reads the records of a bigWig over a set of intervals without importing a track, reading only the data blocks under them. The result works as a value-based virtual track source. As R misha.
* New `gextract_matrix` returns track expression values over equal-width intervals as an `(N, L)` float64 array, or `(N, L, E)` for several expressions, with bins counted from each interval's start, without building the long gextract table, as R misha's `gextract.matrix`.
* `gintervals_import_bed` reads bigBed files, with the extra fields named and typed by the file's autoSql, as R misha.
* `gintervals_import_bed` gains `keep_order` (keep the file's row order) and `format` (`"narrowPeak"` and `"broadPeak"` files get their `signalValue`, `pValue`, `qValue` and, for narrowPeak, `peak` columns; guessed from the file name), as R misha.

### Performance

* A virtual track on a DataFrame source (`coverage`, `distance`, `neighbor.count`, ... of intervals; `avg`, `sum`, `max`, ... of a value column, such as the records of a bigWig) is computed in the C++ scanner, as R computes it, by `gextract`, `gscreen`, `gsummary`, `gquantiles`, `gdist`, `gtrack_create` and the functions built on `gextract`; it was computed in Python over every iterator interval. hg38, 105.7 million 1 bp bins of 50,000 windows, `coverage` of 300,000 intervals: `gextract` 47 s and 18.9 GB -> 14 s and 13.3 GB, `gsummary` about 2 hours -> 3 s. `gsummary`, `gquantiles` and `gdist` of any virtual track the scanner computes no longer go through Python either. A virtual track with a filter, and an expression with Python variables, still do.
* The iterator intervals that the Python paths use (`giterator_intervals`; `gextract`, `gscreen`, `gsummary`, ... of an expression with a Python variable or a filtered virtual track) carry the chromosome as a code per row instead of a string: `gextract` over 105.7 million rows with a Python variable, 47 s -> 27 s.

### Fixes

* A value-based virtual track whose source has no rows gives NaN (0 for `size` and `exists`) instead of an error, as R misha.
* `neighbor.count` of a DataFrame source missed a source interval that a shorter one, ending before the window, follows in start order.
* `gscreen` of a virtual track on a DataFrame source returns the intervals in genome order, as for any other expression and as R; they came in the order of the scope.
* `gextract`, `gscreen`, `gdist`, `gsummary` and `gquantiles` of a virtual track computed in Python (such as `coverage` of an intervals source), `giterator_intervals` and `glookup` no longer leak about 80 MB per million iterator rows on every call.
* On Linux, the processes a multitasking call starts end when the Python session is killed. They used to run on, and most then waited forever.
* `gsynth_train` and `gsynth_sample` process their intervals in chunks of whole rows of at most `max_chunk_size` bases (iterator bins times the iterator), by default `CONFIG['max_data_size']` bins, one after the other or in parallel. A scope of more bins than `CONFIG['max_data_size']` no longer fails with "Result size exceeded the maximum allowed", with `allow_parallel=False` too. `max_chunk_size` used to be only a threshold for running in parallel (default 1e9 bases), with `num_cores` setting the number of chunks.
* A model `gsynth_train` built in parallel had float64 counts and a CDF that differed from the serial one by up to 3e-8 (and was not NaN for unseen contexts with `pseudocount=0`). Models are now the same however they are chunked.
* With several chunks, `gsynth_sample` draws each chunk from its own seed, drawn from `seed` (or numpy's generator), so the sequences no longer depend on `num_cores` or `allow_parallel`. With one chunk they are as before.

## v0.20.1 (2026-11-10)

### Fixes

* `gsynth_train`, `gsynth_sample` and `gsynth_score` bin values as R (`findInterval`): bins are `[b_i, b_{i+1})`, the last one closed. A value equal to the first break was dropped from training (e.g. every window with no CpG when the breaks start at 0), and a value on an interior break went to the bin below. Retrain models built on such data.
* `gsynth_score` on a model with 2 or more dimensions looked up the wrong bin for most positions.
* `gsynth_train(min_obs=)` now works as in R: bins with fewer k-mers are marked sparse (`model.sparse_bins`, `model.sparse_coords`) with a NaN CDF and a warning; `gsynth_sample` draws their bases uniformly and warns when it uses them, and warns when a `cell_merge` target is sparse. Unlike R, after `gsynth_forbid_kmer` they are sampled from their rebuilt CDF, so the forbidden k-mer stays out of them.
* A model trained with `bin_merge` lost the merge when saved and loaded, so `gsynth_sample` on the loaded model gave different sequences. `.gsm` files now hold `bin_map` 1-based, as R writes them, so such models load the same in R and pymisha; files written by older pymisha still load.

## v0.20.0 (2026-11-10)

Follows R misha 5.18.0. Several results change; recompute anything that depends on them.

### Breaking

* `src_overlap_policy="discard"` and `tgt_overlap_policy="discard"` (`gintervals_load_chain`, `gintervals_liftover`, `gtrack_liftover`) drop only the bases that more than one chain interval covers and keep the rest of each interval. They dropped whole intervals, and since 0.1.91 the source side missed overlaps between intervals that are not adjacent in source order, so some bases aligned twice were lifted to one place.
* `gintervals_liftover` and `gtrack_liftover` resolve the overlaps of a pre-loaded chain (source, then target, as `gintervals_load_chain`) by the policies it carries, or by the arguments for a chain that carries none, as R. A chain from `gintervals_as_chain` or a plain DataFrame was used as given, so all of its overlapping intervals mapped; with the default `src_overlap_policy="error"`, a plain DataFrame with source overlaps is now an error.
* `gtrack_liftover` of a sparse track: where lifted pieces overlap in the target, they are cut at their boundaries and each segment gets the `multi_target_agg` of the pieces that cover it, as `gintervals_liftover(value_col=)` gives and as R misha now does. The whole run of overlapping pieces was one interval with one value, so a position one piece covers got the values of the others too.
* `gintervals_liftover(value_col=)` and `gtrack_liftover` with `multi_target_agg="first"`, `"last"` or `"nth"` order the lifted pieces by where they lie, then by chain id (pieces that coincide, as on an overlap `"agg"` cut out or two source bins landing on one target bin, go by the lower chain id), as R misha 5.18.0. Pieces that both cover a segment or a bin were ordered by value, so `"first"` gave the larger value and `"last"` the smaller.
* 2D virtual tracks `avg`, `min`, `max` and `weighted.sum`, and a 2D track expression, skip NaN cells, as the 1D summarizers do and as R misha now does, and are NaN only when no cell with a value overlaps the interval; `avg` is the mean over the area that has a value, and `area` still counts NaN cells. `min` and `max` depended on where a NaN cell sat (and on the node statistics stored in the file), and `avg` and `weighted.sum` were NaN. Tracks already on disk are read right without rewriting them.
* `gtrack_liftover` of a dense track with `multi_target_agg="count"`: a bin nothing lands in is 0 on every chromosome, as on the chromosomes something lands on, and as R misha 5.18.0; it was NaN on a chromosome nothing lands on. With `min_n` above 0 it is NaN.
* `gseq_kmer` counts as the `kmer.count` and `kmer.frac` virtual tracks and R misha 5.18.0 do. With `strand=0` the two strands are summed (a palindromic k-mer counts twice per site, with the vtracks' warning) and `frac` divides by the starts of both; a start used to count once. `extend` lets a match run past `end_pos` only (`True` is k - 1 bases, an integer that many) and never moves the first start before `start_pos`; it widened the starts on both sides. With `skip_gaps`, `extend` counts non-gap bases.
* `gseq_pwm`: `extend` lets a window run past `end_pos` only (`True` is w - 1 bases, an integer that many; non-gap bases with `skip_gaps`), as the pwm virtual tracks and R misha 5.18.0 do, in every mode; it widened the starts on both sides, so a motif starting before `start_pos` was scored. `start_pos` and `end_pos` take one value per sequence, as R's.
* `pwm.count` and `gseq_pwm(mode="count")` give NaN where there is nothing to count, as the other pwm functions and R misha 5.18.0 do: a `pwm.count` interval at a chromosome end that leaves no room for the motif, and a sequence or ROI with no window (shorter than the motif, `start_pos` past `end_pos`, `spat_min` past the last start, fewer non-gap bases than the motif). They gave 0; an all-N sequence still counts 0. A None sequence gives NaN in every mode of `gseq_pwm`.

### Features

* New overlap policy `"discard_intervals"`, on both sides, drops every chain interval involved in an overlap.

### Fixes

* `tgt_overlap_policy="auto*"`: a minus-strand chain interval that wins an overlap comes back as one interval instead of several.

## v0.19.1 (2026-11-09)

### Fixes

* Multitasked `gextract` of 8 or more expressions (or with `multitasking_strategy="tracks"`) over a numeric or data-frame iterator could return the rows of an interval out of order, depending on the platform and numpy version (seen with numpy 2.2 on Linux and on macOS).

## v0.19.0 (2026-11-09)

Follows R misha 5.17.0. Several results change; recompute anything that depends on them.

### Breaking

* `gextract(file="*.parquet")` writes value columns as double; it wrote float32, which rounded values and positions past 2^24.
* `gextract` refuses `file=` together with `intervals_set_out`, as R; it wrote both.
* `gintervals_neighbors` breaks distance ties by the neighbor's coordinates (start, end; in 2D start1, end1, start2, end2), then by its row, whatever the input order; it kept whichever neighbor the search met first.
* `gintervals_annotate` of 2D intervals returns both distances, `dist1` and `dist2`, and `max_dist` limits `dist1 + dist2`; it returned only `dist1`, named `dist`.
* `gintervals_2d` sorts by chromosome pair only and keeps the given order within a pair, as R; it sorted by chrom1, start1, chrom2, start2.
* `gintervals_mapply` refuses an `intervals_set_out` that already exists, as R ("Intervals set X already exists"), before calling the function; it replaced the set.
* Random draws (`gsample`, "sample" and "quantile" virtual tracks, sampled quantiles, `gcor`, `gsynth_*` and `gintervals_random` without a seed) follow numpy's global generator, so `numpy.random.seed()` reproduces them as R's `set.seed()` does; the processes of a multitasked call draw different numbers. They were seeded from the clock, every process drew the same numbers, and `gintervals_random` on large genomes always used 60427.
* PSSMs are checked as R checks them (`gvtrack_create` pwm functions, `gseq_pwm`, `gseq_pwm_edits`): NaN/Inf, negative values (log-odds) or a row summing to 0 are errors; counts are accepted, and negatives within 1e-9 of the row maximum read as 0. They were scored as NaN or -inf.
* Flags take what R takes:
  * pwm virtual tracks take `bidirect` and `extend` as True or False (the edit-distance functions also take a non-negative whole number for `extend`), `strand` as 1 or -1 and `prior` in [0, 1];
  * kmer virtual tracks take `extend` as True or False and `strand` as -1, 0 or 1;
  * `gseq_potts` takes `extend` as True or False;
  * `gseq_pwm` refuses an NA or string `bidirect`, an NA `skip_gaps`, `extend=None` and a `prior` above 1;
  * `gseq_pwm_edits` requires `bidirect` True or False, `strand` 1 or -1 and `prior` in [0, 1], and refuses an NA `extend`.
* NaN, pd.NA or a list as a True/False argument is an error (`unify_touching_intervals`, `canonic`, `include_metadata`, `interval_relative`, `remove_dups`, `paired`, `allow_duplicates`, and the pwm and kmer flags above); it was read as True.
* `gvtrack_array_slice` keeps the virtual track's function, shifts and filter, as R, and stores the slice in `gvtrack_info(v)["slice"]`; it replaced them with an average of the slice.
* `gdb_create(db_format="per-chromosome")` names the contig of a single-record FASTA file after the file and writes chrom_sizes.txt in file order, as R; it used the header and sorted the names.
* `gsynth_sample`, `gsynth_random` and `gsynth_replace_kmer` return a chromosome's intervals sorted by start, as R; they followed the input order. `gsynth_replace_kmer` refuses a replacement identical to the target (ignoring case).
* `gseq_kmer_dist` and `gsynth_train` count a position covered by overlapping intervals once.
* A track another session creates shows up after `gdb_reload()`, as in R; creating a track in this session used to list it too.

### Features

* `gseq_extract(pad=True)` returns "N" for the part of an interval past either chromosome end, so each sequence is end - start long; the reverse strand is the reverse complement of the padded sequence.
* Virtual track function `weighted.sum` on dense, sparse, array and value-based tracks: each value times its bp inside the window (after the shifts, clipped to the chromosome); NaN when the window holds no value; with a filter, unmasked bp only.
* Track attributes travel through Parquet: `gextract(file="*.parquet")` writes the attributes of a column that is exactly a track name as Arrow field metadata, and `gtrack_import_parquet` and `gtrack_import` restore them (not created.by/date/user, type, binsize, or description unless the given one is empty). Suggested names for model predictions: `value.scale`, `model`, `checkpoint`, `heldout.chroms`.
* Multitasking calls warn once per session when the session holds so much memory in 4 KB pages that forking its processes will be slow.

### Fixes

* PWM edit distance (`pwm.edit_distance`, `.pos`, `pwm.max.edit_distance`, `pwm.n_mutations`, `pwm.edit_distance.lse(.pos)`) gives R misha 5.17.0's values:
  * an inserted base scores the column maximum or minimum;
  * 3+ indels are searched exactly;
  * `score_min`/`score_max` apply with indels;
  * below + bidirect is decided by the harder strand, and `pwm.n_mutations` counts substitutions that bring both strands below;
  * the LSE search for 3+ edits gets past local optima;
  * positions past 2^24 are exact;
  * with indels, short windows at a chromosome end are scanned.
  A filtered edit-distance vtrack with `direction="below"` scores below; it scored as "above".
* `gseq_pwm_edits` uses the virtual track's search and windows for every `extend`, ignores a strand column, and for below + bidirect reports the harder strand.
* Filtered virtual tracks:
  * `first`, `last` and their positions skip unmasked parts without a value; they returned NaN.
  * `sample` draws each unmasked value with the same chance.
  * `nearest` is the average of the unmasked values, else the nearest unmasked value.
  * value-based `size` is 0 and `exists` NaN where nothing is unmasked.
  * They work on array tracks, which raised "Track type 'array' not supported".
  * Quantile, stddev, and sparse and array `lse` round as R.
* Value-based (DataFrame) virtual tracks hold their values as floats and keep rows with a missing value, as R. Their source is checked at `gvtrack_create` with R's errors: a missing, infinite or out-of-range coordinate, a start not below its end, a negative start, an end past the chromosome, an unknown chromosome, overlapping values. A start not below its end was dropped, and the other errors came later or with other wording.
* Dense tracks of different bin sizes are read with an explicit iterator and give R's error without one; they were always refused. A stored -0 reads as +0 for the track, `avg` and `nearest`.
* A missing, infinite or out-of-range interval coordinate is "Invalid format of interval at index i" everywhere; it gave a 0-based "missing (NaN)" error, or an OverflowError in 2D.
* An iterator that names no track and no intervals set gives R's error ("... is neither a name of a track nor a name of an intervals set").
* The error for a result over `CONFIG['max_data_size']` gives the number of records and how to raise the limit (for `gextract`, first: write to a file). 2D `gintervals_neighbors` checks the limit, and candidates tied with the kept neighbors no longer count against it.
* `gintervals_rbind` gives each column the type R's rbind() gives it: categoricals with different categories become one categorical, a column of missing values takes the other columns' type, and a number bound to a string is an error.
* `gdataset_load` of a loaded dataset that is refused leaves it loaded. `gtrack_copy(overwrite=True)` that fails after another session's track took the name moves the replaced track to the trash. The end of a multitasking call no longer waits forever for a child process that other code already reaped.
* Every import format clips a record past the chromosome end and drops one that starts at or past it, with one warning naming the first such record; such a record was an error (a bigWig step record was clipped silently). `gtrack_array_import` of a file whose every record is past its chromosome end is an error. Dense values are binned in double (a value near the float limit came out NaN), and WIG records near 2^63 are dropped instead of overflowing.
* `gtrack_import` finds the format of a text file by reading it, as R (WIG/bedGraph whatever its name, otherwise tab-delimited); it went by the extension.
* `gtrack_export_bedgraph` writes values as R misha writes them (it wrote Python's repr); over intervals with no values it writes the header and warns once. `gtrack_export_bigwig` works when the chromosome order is not alphabetical (1, 2, 10).
* `gextract(file=)` with no rows writes the header, as R; it wrote no file.
* A parallel `gextract`, `gsynth_train`, `gsynth_sample` or indexed-format conversion whose worker process dies stops with an error; it waited forever.
* `gtrack_2d_import_contacts(fends=)` needs memory for the fends only; it needed memory for the largest fend id.
* `gtrack_create_sparse` works when a writer thread cannot be started.
* `gquantiles`, `gintervals_quantiles` and `gbins_quantiles` return 0 for a zero quantile; they could return -0.
* A sequence byte above 127 comes back from `gseq_extract`, `gsynth_*` and `gseq_pwm_edits` as a Latin-1 character (`.encode("latin-1")` gives R's bytes); it failed. `gseq_pwm`, `gseq_kmer`, `gseq_potts`, `gseq_pwm_edits` and `ggenome_implant`/`ggenome_transplant` read such a character as one base; they read it as two bytes.
* `gseq_kmer` takes a float `extend` and `strand=True`/`False`, and `gseq_pwm_edits` and `gseq_potts` take `strand=True` as 1, as R.
* `gseq_read_meme`, `gseq_read_jaspar` and `gseq_read_homer` de-duplicate IDs without collisions (ACGT, ACGT, ACGT.1 becomes ACGT.2, ACGT.3, ACGT.1), and each copy of a repeated ID keeps its own matrix; all copies got the last one's.
* gsynth:
  * `gsynth_train` leaves out every (k+1)-mer that overlaps the mask, and without an iterator stores the bin size its expressions imply.
  * `gsynth_sample` and `gsynth_score` take the bins of each interval from its own iterator windows; an unstratified model works without an iterator.
  * `gsynth_random` draws the first bases of each interval, and those after an N, from `nuc_probs`.
  * `gsynth_load` reads models saved by R misha, R reads models saved by `gsynth_save`, and a model saved without a prior gets a uniform one.
  * `gsynth_sample` split into parallel chunks writes the FASTA of the one-process writer.

### Performance

* `gextract(file=)` writes the rows as it computes them, a part of the scope (2D: a chromosome pair) at a time, and `CONFIG['max_data_size']` does not limit it; it built the whole result in memory (hg38, 3 tracks at 100 bp: peak memory 5.7 GB -> 1.1 GB). Random draws are the same as in memory under a seed.
* Dense `sum`, `avg`, `nearest`, `exists` and `size` virtual tracks slide between windows of different sizes (an iterator that is not a multiple of the bin size), up to 10x faster.
* A dense track read at its own bin size is read in runs of bins (`gsummary`/`gscreen` about 2x faster); `MISHA_DISABLE_DENSE_BULK_READ=1` turns it off.
* Creating, removing or moving a track updates only that track's name in the track list instead of rescanning the database (0.18 s per call in a database of 50,000 tracks, now a few ms).
* Multitasking calls split a scope of many intervals evenly between processes; the last process got about twice the share of the others.
* `gextract_variants` with listed variants and `gtrack_create_dense` of sorted intervals are faster.
* Potts virtual tracks scan faster (a single-substitution kernel for `potts.max` with `max_edits=1` on one strand, a four-anchor kernel, an encoded stretch for per-base scans).

## v0.18.1 (2026-11-08)

Follows R misha 5.16.1.

### Breaking

* A numeric `strand` other than -1, 0 or 1 is an error ("Invalid strand value 2 at index 1") in every function that reads intervals; `gseq_extract` took 2, 0.5 and 255 as a strand. A missing value in a float strand column is "Invalid format of interval at index N", as R says of a missing double.
* `gtrack_create` and `gtrack_lookup` with a 2D iterator that gives no rectangles stop with an error and create no track; `gtrack_create` wrote an empty track.
* Empty interval sets work as in R: `gintervals_save` saves one (it was an error), and `gintervals_load` of an empty set, or with a `chrom` filter that matches nothing, returns a data frame of no rows instead of `None`.

### Fixes

* `gtrack_import_parquet` reads empty files written by pyarrow or pandas.
* `gtrack_lookup` with a 1D iterator that gives no intervals creates an empty sparse track, as R; it was an error.
* `gintervals_update` can leave a set empty, and `giterator_intervals` and `gscreen` with `intervals_set_out` save an empty set when there are no intervals (errors, or no set, before); `gintervals_mapply` over no intervals writes no set instead of failing.
* `gtrack_copy(overwrite=True)` tells R sessions to rescan before it moves the old track aside, so one killed between its renames no longer leaves them listing a missing track.

## v0.18.0 (2026-11-06)

Follows R misha 5.16.0. Several results change; recompute anything that depends on them.

### Breaking

* `gtrack_create_dense` (and `gtrack_import` of a BED file with `binsize > 0`) counts the bases under overlapping intervals once, so `defval` weighs the rest of the bin; overlapping intervals used to crowd it out.
* `gtrack_create_dense_direct` gives what `gtrack_create_dense` gives (the overlap-weighted mean, `defval` for the uncovered bases). It gave the sum of value × covered fraction and ignored `defval` in covered bins, which also shrank the last partial bin of each chromosome in `gsynth_score` tracks.
* `pwm` and `pwm.max` vtracks are NaN at a chromosome end where no motif fits (were -inf).
* `gseq_kmer_dist(mask=)` leaves out every k-mer with a base in the mask, not only those starting in it.
* `gintervals_mapply` returns one row per input interval, with the intervals' columns, also with `iterator=`; the function gets the values of the iterator bins in the interval. The result column is float; a result that is not a single number is an error, and an interval with no bin is NaN without calling the function. With `enable_gapply_intervals=True`, `gapply_intervals` is a DataFrame of those bins (chrom, start, end), as R's `GAPPLY.INTERVALS`; it was a dict of the interval.
* `gintervals_liftover` returns an empty result with a warning when no interval is on a source chromosome of the chain (it raised an error).
* On a database with more than `CONFIG["multicontig_2d_threshold"]` contigs, a 2D computation over the whole genome without explicit intervals is an error unless the new `CONFIG["multicontig_2d_mode"]` is `"full"` or `"diagonal"`; `gintervals_2d_all()` warns that it returns only the cis pairs.
* `gtrack_smooth` with a window that covers no bin besides the center is an error.
* Band distances must be finite numbers within ±1e18; a fractional distance is rounded (10.6 is 11, not 10). A first distance not below the second gives R's error, "Invalid band argument: distance1 exceeds distance2".
* Errors with R's messages, instead of silently guessing: NaN, None or pd.NA percentiles; NaN breaks; NaN `mindist`/`maxdist`; non-finite vtrack iterator shifts; NaN or pd.NA for a logical flag; a missing strand; a chain with character or missing strands; a chrom of `1.5`, `True` or NA; an invalid `CONFIG["max_data_size"]` or `CONFIG["max_mem_usage"]` (NaN, negative); a `CONFIG["multitasking"]` other than True, False, 1, 0 or None.
* Every function that takes intervals checks their strand column as R does, also where the strand is not used (`gintervals_intersect`, `gtrack_create_sparse`, a DataFrame iterator, ...): a boolean column, a missing strand or a label other than "+", "-", ".", "*" or "" is an error. It was ignored, read as forward, or (booleans) read as 1 / 0.
* `gseq_extract` reads a categorical strand by its labels (it was ignored).
* Bad breaks (fewer than 2, NA, unsorted, repeated) give R's errors in `gdist`, `glookup`, `gtrack_lookup`, `gbins_summary`, `gbins_quantiles` and `gcis_decay`; `gcis_decay` accepted unsorted or repeated breaks.
* An iterator whose dimension does not match the intervals or the tracks gives R's errors ("2D iterator is used along with 1D intervals", "1D iterator is applied to a 2D track ...", ...); other messages, or a crash, were given before.
* `gintervals_quantiles` and `gintervals_mapply` refuse a 2D track, 2D intervals or a cartesian grid as the iterator, with R's error; a `(width, height)` iterator is taken.
* `glookup` returns `value` before `intervalID` for 2D intervals and virtual tracks, as R.
* `gtrack_create_sparse` and `gtrack_create_dense` raise R's per-row errors for an interval with a missing coordinate, a negative start or start >= end, instead of dropping the row.
* An import (Parquet too) whose file matches none of the database's chromosomes fails with "None of the chromosome names in ... exist in the genome database". Reports of skipped chromosomes list at most 5 names.
* `gtrack_import_mappedseq` matches chromosome names through the aliases (`1`, `MT`), so reads on alias names are now mapped.
* `gvtrack_array_slice` no longer accepts `func="stdev"`; use `"stddev"`.
* `gintervals_update` refuses an interval set of a loaded dataset; `gtrack_mv`, `gtrack_copy` and the track-creating functions refuse the name of an interval set; `gdataset_load` refuses a dataset by which a name would be both a track and an interval set.
* A forced re-conversion of an indexed interval set refuses, changing nothing, when some of its data is only in its index; so does a forced re-conversion of a 2D track when only some pairs have a per-pair file.

### New features

* `CONFIG["multicontig_2d_mode"]` (R's `gmulticontig.2d.mode`).
* `CONFIG["max_data_size"] = None` or `float("inf")` means no limit, also with multitasking; `CONFIG["max_mem_usage"]` likewise.
* `gcor` accepts a track name, an interval set or intervals as the iterator.
* `gtrack_2d_import`, `gtrack_2d_import_contacts` and `gtrack_array_import` report the chromosomes they skipped.
* `gtrack_array_import` writes the indexed format on an indexed database.
* `gtrack_create` of a 2D expression takes a 2D track (rectangles or points), 2D intervals, an interval set or a `(width, height)` size as the iterator, as R; the track holds each iterator rectangle with its value.
* `gintervals_mapply` takes 2D intervals with a `(width, height)` iterator.
* A track can be created over the name of a loaded dataset's track; the new one, in the working database, wins.

### Bug fixes

* A track or interval set that another session (pymisha or R) re-created is read with its current index; it gave wrong values or errors, even after `gdb_reload()`. `global.percentile` vtracks and 2D readers follow it too.
* `gcor` is accurate when values are large relative to their spread (an offset of 1e8 gave NaN), with and without multitasking.
* `gsummary` and `gintervals_summary` give a NaN standard deviation when a value is infinite (gave 0 or Inf), and Min/Max of -Inf/Inf when every value is infinite (gave ±1.797693e+308).
* Array tracks: `lse` is NaN where no value overlaps (it repeated the previous interval's value), and `sample` and `sample.pos.*` work.
* `gseq_pwm_edits` with `max_indels` reports tied edits in motif order.
* A numeric chrom column (`chrom=[1.0, 2.0]`) is read as chromosome names everywhere; several functions raised 'Chromosome "1.0" does not exist'. `-0` is chromosome 0. A chain with a numeric source or target chromosome lifts over.
* `CONFIG["max_data_size"] = 2**64` no longer breaks every later call with `SystemError`; a float or `np.int64` value is used by all functions, and values below 1 count as 1.
* `gintervals_annotate` gives R's error for `tie_method` other than "first" on 2D intervals (it raised KeyError) and takes a single column name as a string.
* A `global.percentile` vtrack on a track whose percentile table has some NaN breaks is an error; on a track with no values it is NaN.
* `gtrack_2d_import_contacts` checks fend ids: a negative, too large, empty or repeated id is an error naming the line (they crashed the import, were accepted, or left a broken track). Fends on a chromosome the database lacks are skipped.
* `gtrack_2d_import` and `gtrack_2d_import_contacts` fail and leave no track when nothing is imported.
* BED import clips records past the chromosome end and drops empty ones, with one warning; one zero-length record used to fail the whole import.
* A WIG / bedGraph block of a chromosome that resumes after an unknown chromosome is an error; both blocks were imported.
* `gtrack_export_bedgraph` merges overlapping intervals first, so no base is written twice.
* `gtrack_array_import` of a header-only file makes an empty array track (it was called sparse).
* `gtrack_copy` builds the copy in a staging directory and puts it in place only when complete: a copy killed or cut short never leaves a partial track, and a failed `overwrite=True` keeps the old track.
* `gintervals_update` keeps a set's attributes when it moves from big to small, and `gdataset_save` copies the attributes of small interval sets.
* `gdb_convert_to_indexed` converts a 1D interval set over contigs whose names have a dash.
* `gextract` of a 2D track with no intervals runs over the 2D genome (it raised an error).
* A sequence or value based vtrack, or one on a 1D track, under a 2D iterator without `dim` gives R's error message.
* 2D intervals missing a column give a clear error instead of `KeyError`.
* The mean of a dense track over several bins is summed in double and rounded to float once, as in R. `gextract`, `gscreen`, `gsummary` and other track expressions could differ from R in the last bits, and `gscreen` could drop a window at an exact threshold.
* Filtered `avg` and `sum` virtual tracks give R's values (they could differ in the last bits).
* `gintervals_summary` of a virtual track gives a NaN Sum and Std dev for an interval without values (it gave 0 and -0).
* `gintervals_canonic` and `gintervals_mark_overlaps` work on 2D intervals: sorted by chromosome pair, not merged, and overlapping intervals are an error, as in R (they raised KeyError).
* `gintervals_neighbors` reads a strand column of labels ("+"/"-", strings or a Categorical) in both sets and keeps the labels in the result; it raised an error. `gintervals_mapply` reverses the values on a `"-"` strand label too.
* `gtrack_create_sparse` with no intervals creates an empty track, and `gtrack_create_dense` a track of `defval`; so does `gtrack_create` over an iterator of no intervals. They raised "intervals is empty".
* A single name is one name, not a list of characters: `gextract(colnames=)`, `gtrack_array_extract(slice=)`, `gvtrack_array_slice(slice=)`, `gintervals_to_mat(value_cols=)`, `gintervals_random(chromosomes=)`, `gintervals_import_genes(annots_names=)`, `gdist(names=)`, `gcor(names=)`, `gtrack_attr_export`, `gtrack_array_create(colnames=)` and `gtrack_array_set_colnames`, which also refuses a number of names that is not the track's number of columns.
* On an indexed database, `gtrack_create`, `gtrack_smooth` and `gtrack_create_dense_direct` no longer leave per-chromosome files next to track.dat/track.idx (they went stale once the track was modified).
* `gtrack_create` of a 2D expression applies `band` (it was ignored).
* `gdist` with several expressions over 2D intervals or with a band works (it raised NotImplementedError).
* `created.by` records the iterator as R does (`iterator="sp0"`, `iterator=NULL`), not `iterator=-1`.
* Track creators, `gtrack_modify` and the Parquet import name their staging directory by host and pid, so `gdb_init` removes what a killed process left at once instead of after 24 hours.

### Performance

* `gtrack_smooth` keeps running sums over the window: a 200 kb window over 10 bp bins takes 0.01 s instead of 2.5 s, with the same values.
* `gtrack_create_dense` no longer slows down when a long interval spans many short ones.
* Filtered virtual tracks (`gvtrack_filter`) read their source once for all the intervals, with the same values: a filtered `avg` over 40,000 intervals with ±20 kb windows on hg38 takes 0.8 s instead of 131 s, and 1.5 s under a 5,000-interval mask, where it failed with a `max_data_size` error.
* Filtered edit-distance virtual tracks and data-frame virtual tracks no longer slow down quadratically with the number of intervals.

## v0.17.1 (2026-11-06)

The same code as 0.17.0, which was not published: its macOS build asked for a runner GitHub has retired.

## v0.17.0 (2026-11-06)

Follows R misha 5.15.0 / 5.15.1. Several results change; recompute anything that depends on them.

### Breaking

* PWM scoring never uses a window holding N or another non-ACGT base, in every function: the pwm vtracks (`pwm.max.pos` and spatially weighted `pwm`/`pwm.max` used to charge N the column mean and score IUPAC codes as matches), `gseq_pwm`, the edit-distance vtracks, `gseq_pwm_edits` and `gtrack_create_pwm_energy`. `gseq_pwm` now defaults to no `neutral_chars`; pass `neutral_chars=["N", "n", "*"]` for the old scores. An interval with no scorable window gives -inf (NaN for positions).
* With `bidirect=False, strand=-1`, `spat_factor`/`spat_bin` and `spat_min`/`spat_max` count from the interval's 5' start, as with `strand=1`.
* `pwm.edit_distance.lse` and `.lse.pos` with `bidirect=True` target the strand-combined score.
* Filtered virtual tracks count each value once even when the filter splits its bin or interval: `sum`, `size`, `lse` and `quantile` change, `avg` is the mean of the unmasked values and `stddev` their sample standard deviation.
* `*.pos` functions of sparse, value-based and array tracks clip to the start of the iterator interval (and, with a filter, to the unmasked part they read).
* `gintervals_liftover` and `gtrack_liftover` use the source strand of a chain; `gintervals_load_chain` reports such blocks with the strands combined in `strand` and `strandsrc` 1. The `min_score` of a pre-loaded chain is applied, and a chain row with an NA score is dropped.
* `giterator_intervals(interval_relative=True)` returns `intervalID`, the input row; rows are in genome order.

### New features

* Value-based virtual tracks support `sample.pos.abs`/`sample.pos.relative`, and `lse` with a filter.

### Bug fixes

* `gsummary`, `gintervals_summary` and the array `stddev` slice function compute the standard deviation accurately when values are large relative to their spread (it could be 0 or orders of magnitude off).
* `gintervals_random` on large genomes gives every valid start the same chance; it weighted chromosomes by length, never drew a chromosome's last start, and with a filter skipped short gaps and the starts before each filter interval.
* `gintervals_neighbors(use_intervals1_strand=True)` and the upstream/downstream helpers read a strand column of labels ("+"/"-", a Categorical, booleans), as R does; they raised an error.
* `gintervals_annotate` takes the annotation and distance by position when the query shares column names with them, `max_dist` blanks the right column, and `tie_method` orders neighbors by absolute distance, with `keep_order=False` too.
* Dense tracks: `exists`, `size` and the `*.pos` functions give no value for a NaN bin when the iterator interval lies inside one bin.
* Edit-distance virtual tracks work with a filter (they gave NaN).
* Value-based `exists` and `size` are 0, not NaN, where no value overlaps.
* An `lse` virtual track on an array track gives the log-sum-exp of the values (it gave NaN).
* `gsynth_train` without dimensions trains on the whole scope, not the first bin of each interval.
* `gseq_pwm_edits` does not use `score_min`/`score_max` as a pre-filter with indels, as R.
* `gtrack_create_pwm_energy` reads the PSSM key file's bidirect column and whitespace-separated files, as R.
* `gintervals_force_range` keeps intervals on an alias chromosome (e.g. "1") next to an unknown one.
* `gbins_summary` accepts a track name as iterator.
* `gdataset_load` no longer lists every file of every track of the working database when it looks for interval sets: on the lab's hg38 database (55k tracks, over NFS) it took more than half an hour, now a few seconds.

### Performance

* `gtrack_2d_import_contacts` is about twice as fast and needs about 20% less memory: it sorts the contacts instead of hashing them, as R misha 5.15.1 does. The track files are the same as in 0.16.0. With `allow_duplicates=False` the error names the duplicate with the lowest coordinates.

## v0.16.0 (2026-11-04)

### Breaking

* `gextract` (and the functions built on it) returns rows in genome order, as R does, instead of the input's order.
* IDs are 1-based as in R: `intervalID` from `gintervals_liftover`, and the `gintervals_canonic` mapping. Chain strands are R's `1` / `-1` in `gintervals_load_chain`, `gintervals_as_chain` and the chain frames they accept.
* A sequence-based vtrack (pwm, kmer, masked, ...) with no iterator and no bin size is an error, as in R, instead of a guessed iterator.
* `gvtrack_create`, `gvtrack_iterator`, `gintervals_neighbors`, the edit-distance PWM functions and liftover check their arguments as R does, with R's messages.
* `global.percentile` vtracks on 2D tracks are an error, as in R.
* `gdataset_ls()` lists the working database first, then the loaded datasets, as R does.
* `gtrack_2d_import_contacts` writes the contacts in coordinate order, so the track's bytes no longer depend on the C++ library (R misha gets the same change).
* `gintervals_liftover(value_col=...)` now aggregates as R misha does: overlapping lifted intervals are cut at their ends and each piece takes `multi_target_agg` (with `params`, `na_rm`, `min_n`) over the intervals covering it. Previously these four arguments were ignored and values were passed through.
* `gintervals_normalize` follows R: an odd size puts the extra base on the right, and results are clipped at the chromosome ends instead of shifted.
* `gtrack_create_sparse` / `gtrack_create_dense` (and the other track-creating functions) raise on an unknown chromosome or an interval past the chromosome end, as R does, instead of dropping or storing it.
* `gvtrack_create` refuses the name of an existing track or interval set, as R does.
* `gseq_pwm(mode="pos")` breaks ties as R's `gseq.pwm` (higher score, then earlier start, then forward strand), and `return_strand=True` gives NA where no window could be scored.
* A filtered value-based (DataFrame source) `avg` vtrack is the plain mean of the intervals left after masking, as without a filter.

### New features

* `gintervals_liftover` lifts 2D intervals, as R does.
* `gpartition` works over a 2D scope (with `band`), as R does.
* `gtrack_ls(db=)` and `gintervals_ls(db=)` list one database's or dataset's objects; `gdataset_ls(dataframe=True)` gives per-path counts; `gtrack_dataset` and `gintervals_dataset` accept a list of names.

### Bug fixes

* Integer chromosome columns (e.g. a BED file read by pandas) no longer map every row to the first chromosome.
* `gdist` with two or more expressions returns the counts in the right cells (the array was filled in the wrong order).
* Spatial `pwm` / `pwm.max` vtracks are right on every chromosome of a multi-chromosome scan, not only the first.
* A filtered `quantile` vtrack with `params=0` gives the minimum, not the median.
* `glookup` without an iterator no longer merges overlapping scope intervals; `intervalID` refers to the caller's rows.
* `gintervals_intersect` and `gintervals_union` canonicalize their inputs first, so row order and overlaps no longer change the result.
* Multitasking no longer splits an interval that lies inside one iterator bin into two rows; results no longer depend on the number of processes.
* `gsynth_train` without an iterator counts every position (it counted almost none), and no longer leaks the arrays it returns.
* `gpartition` accepts integer numpy breaks.
* Ctrl-C during `gcor` stops it instead of silently rescanning.
* `gintervals_rm`, `gintervals_exists` and the other interval-set functions reject absolute paths, which could delete files outside the database.
* A relative database path given to `gdb_init` keeps working after `os.chdir()`.
* Interval sets with point intervals (start == end) are saved 1 bp long, as in R; such sets were unusable.
* Crashes fixed: 2D `gintervals_neighbors` with many overlapping targets (now an error, as in R), `pwm.edit_distance` on motifs of about 30 bp or more, a bad fragment-ends file in `gtrack_2d_import_contacts`, and truncated 2D track files. Any other C++ exception becomes a Python error instead of aborting.
* An overlapping 2D scope is an error, as in R, instead of using unbounded memory.
* `gintervals_neighbors` with an infinite `maxdist` finds neighbors (it found none on x86).
* A full disk while converting a 2D track to indexed format, or splitting an indexed track per chromosome, leaves the original track intact instead of a truncated or deleted one.
* Copying an indexed sparse track with an empty chromosome into a per-chromosome database gives a readable track.
* Multitasked `gpartition` and interval summaries / quantiles no longer mix up the workers' results.
* WIG and bedGraph coordinates are read as integers, as R does; "nan" or fractional coordinates are errors.
* `gtrack_attr_import` skips missing cells instead of storing "nan".
* `gintervals_save` and `gtrack_mv` create namespace directories with the configured permissions.
* `gdataset_load` sees every track and interval set of the working database when checking for collisions, also after `gdir_cd` or a save.
* `ggenome_implant` rejects `line_width < 1`, and `gsynth_replace_kmer` with a target equal to its replacement does nothing (both used to run forever).
* `gintervals_annotate` and `gintervals_neighbors` report the database's chromosome names, as R does.
* Constant expressions (`"1"`, `"1 > 0"`) work in `gextract`, `gscreen`, `gsummary` and track creation.
* `file=` output writes numbers with 15 significant digits and NaN as `nan`, as R does.
* The overlapping-iterator warning is given only when a merged row is visible in the result, as in R.
* Neighbor and `gseq_pwm_edits` ties no longer depend on the platform's C++ library.

## v0.15.3 (2026-11-03)

### Bug fixes

* 2D track files written by pymisha built with clang (as on macOS) no longer carry stray bytes in the padding of their quad-tree nodes, so the same input gives byte-identical files (serial and parallel imports included), as in R misha 5.14.4.

## v0.15.2 (2026-11-03)

Brings pymisha to R misha 5.14.2.

### Breaking

* `kmer.frac` with `extend=True` (the default) could exceed 1. It now divides by every start position in the interval, so values for k > 1 drop by a factor of (L - k + 1) / L for an interval of length L, as in R misha 5.14.2.

### Bug fixes

* pymisha builds on macOS again; 0.15.0 and 0.15.1 have no macOS wheels and do not build there from source.
* `kmer.frac` with `gvtrack_filter()` pools the unmasked parts (total count over total positions) instead of averaging their fractions by length, as in R misha 5.14.2.

## v0.15.1 (2026-11-03)

### Bug fixes

* One of 0.15.0's two macOS build errors is fixed; 0.15.1 still does not build on macOS (fixed in 0.15.2).
* 2D track files are the bytes R misha writes also when pymisha is compiled for a CPU with fused multiply-add.

## v0.15.0 (2026-11-03)

Brings pymisha to R misha 5.14.1: 2D tracks and `gtrack_liftover`, chromosome naming and alias-named files, the bigWig, Parquet, mappedseq and 2D imports, `gextract_variants`, Potts, pwm and kmer scoring, names under `gdir_cd`, and failed writes.

### Breaking

* A database whose chrom_sizes.txt names lack the `chr` of its seq files (the lab's hg38 and mm10, the example database) names its chromosomes `chr1`, `chr2`, ... and orders them as R does (`chr1`, `chr1_KI270706v1_random`, `chr10`, ...). Results, exported files and new track and interval-set files carry these names; `"1"` is still accepted as input.
* In such a database, `gtrack_import_mappedseq` and `gcompute_strands_autocorr` count only reads named as the database names the chromosome (`chr1`), as R does.
* In such a database, an indexed track or interval set that pymisha 0.14 or earlier converted is read from the wrong chromosomes unless chrom_sizes.txt is already in R's order; a dense one fails with R's "Number of bins ... do not match" error. Convert it again from its per-chromosome files.
* 2D track files that pymisha 0.14 or earlier wrote in such a database are named `1-2`, not `chr1-chr2`. pymisha reads them, and so does misha 5.13.3 or later; for an older misha, rename them in each track directory:
  `for f in Path(track_dir).glob("*-*"): f.rename(f.with_name("-".join(c if c.startswith("chr") else "chr" + c for c in f.name.split("-", 1))))`
* `gdb_convert_to_indexed` keeps the database's chromosome names and order, so the indexed tracks in it stay valid.
* `gdb_init` stops, leaving the loaded database loaded, when `seq/genome.idx` disagrees with `chrom_sizes.txt` in order or sizes, or when `chrom_sizes.txt` lists one chromosome twice (as `chr1` and `1`); it warns when only the names differ.
* `gdataset_load` refuses a dataset with indexed tracks or interval sets that numbers its chromosomes differently from the working database, or whose `seq/genome.idx` no longer matches its `chrom_sizes.txt`. Such a dataset without indexed files loads, but its tracks and interval sets cannot be converted to the indexed format in that session.
* `gdb_convert_to_indexed` stops instead of converting inexactly: a `.seq` file whose length differs from `chrom_sizes.txt` (was a warning), a chromosome whose `.seq` file is `seq/genome.seq`, or a `seq/` or `chrom_sizes.txt` that belongs to another database (convert that one).
* `gtrack_copy` and `gtrack_liftover` stop for an indexed track whose database's chromosome order cannot be read or whose index disagrees with its `chrom_sizes.txt`.
* Two different files of one chromosome, both named by aliases, are an error, and converting a directory with a file not named by a chromosome stops.
* `gintervals_2d_all()` returns every chromosome pair, as R does (cis pairs only above 100 chromosomes, `CONFIG["multicontig_2d_threshold"]`). `mode="diagonal"` gives the old result.
* 2D `gextract`, `gscreen` and `giterator_intervals` return rows in R's walk order instead of sorted; sort by `chrom1`, `start1`, `chrom2`, `start2` for the old order. `intervalID` is 1-based, as in R.
* With no iterator, a 2D `gextract` returns the track's objects cut by the scope (a band drops inter-chromosomal pairs), and a 2D virtual track returns one row per cut object. Pass `iterator=intervals` for one row per interval.
* The `area` of a 2D query that meets no cell is 0, as in R (was NaN).
* `gtrack_2d_create` always makes a RECTS track, as R does.
* `gtrack_liftover` refuses the `best_cluster_*` / `best_source_cluster` overlap policies, as R does; `gintervals_liftover` still takes them.
* `gtrack_import_mappedseq` places SAM/BAM reads at their 0-based 5' base, as R misha 5.13 does, and skips unmapped, secondary, QC-failed and supplementary records. Re-import SAM/BAM tracks made by earlier versions.
* `gtrack_import_mappedseq` counts each record once in `total` and adds `total.filtered`. `PYMISHA_FORCE_PY_IMPORT_MAPPEDSEQ` is removed.
* `gtrack_2d_import` and `gtrack_2d_import_contacts` read their files as R does: the first six columns must be named `chrom1` ... `end2`, a non-numeric value is an error, errors name the file and line, contacts on fends the fends file does not define are skipped, and input with no records on known chromosomes gives an empty track.
* `gtrack_import` refuses the WIG / bedGraph files R refuses: overlapping or unsorted records, a chromosome's records split across the file, a bedGraph record that is empty or runs past the chromosome end. fixedStep / variableStep records that cross the chromosome end are clipped.
* `gtrack_import` computes dense bins with R's arithmetic, so they match R bit for bit; some values change in the last digit.
* `gtrack_import` refuses a `.zip` holding more than one file, as R does (it read the first file).
* `gextract(..., intervals_set_out=...)` returns None, as R does, instead of the extracted DataFrame; load the set with `gintervals_load()`.
* A new file written by `gextract(file=)` or `gtrack_array_extract(file=)` gets mode 0660, as in R, whatever the caller's umask; a file it overwrites keeps its permissions.
* `max_edits` on any potts function except `potts.max` is an error (it used to be ignored).
* `gseq_kmer` counts as R's `gseq.kmer`: with `strand=0` (the default) a position counts once when the k-mer matches on either strand, and `mode="frac"` divides by the number of window starts. `frac` values of non-palindromic k-mers double, palindromic counts halve, and with gaps the denominator counts only non-gap bases.
* `gseq_kmer_dist(mask=...)` leaves out only k-mers whose start is masked, as R does (it also dropped k-mers overlapping a mask edge).
* `spat_min` and `spat_max` on `pwm`, `pwm.max`, `pwm.max.pos` and `pwm.count` virtual tracks work as in R: they are 1-based positions of the scanned window (the last motif ends at `spat_max`), and either can be given alone, with or without `spat_factor`. Before, they were ignored without `spat_factor` or when only `spat_min` was given, and were otherwise off by one (`spat_min`) and by the motif length (`spat_max`). Recompute anything that used them.
* `spat_min` / `spat_max` below 1, not a single number, or a window shorter than the motif is an error, in pwm virtual tracks and `gseq_pwm()`.
* After `gdir_cd()`, track and interval-set names are relative to the working directory in every function, as in R: they are read, created, copied, converted and removed there, and `gintervals_ls()` lists only the sets under it. `db=` naming the database the working directory is in means the names there in `gtrack_rm()` and `gtrack_copy()`.
* `gdir_cd()` hides virtual tracks instead of deleting them; they come back on return to their directory, as in R.

### New

* `gtrack_import_mappedseq(paired=True)` imports paired-end fragments from SAM/BAM proper pairs or from fragment files (BED, 10x `fragments.tsv.gz`). It also takes `min_mapq`, `max_fraglen` and `one_based`, and reads named pipes again.
* `gtrack_import` reads bigWig with misha's own reader; pyBigWig is no longer needed. A bigWig is recognized by its first bytes whatever its name, may be gzipped or zipped, and keeps full float precision.
* `gtrack_import` imports a WIG, bedGraph or tab-delimited file with no records as an empty track, as R does.
* `gextract(file="x.parquet")` writes a GZIP-compressed Parquet file (chrom, start, end and one float32 column per expression), as R misha 5.14.0 does. No new dependency.
* `gtrack_import_parquet()` imports the value columns of one or more Parquet files (the path may be a glob) as dense tracks, one per column, all or nothing. `gtrack_import()` also reads a Parquet file with one value column.
* `gextract_variants()` gives the value of a track expression under each single-base substitution that can change it, or under the variants of a table such as `gintervals_import_vcf()` output, as R misha 5.14.1's `gextract.variants`.
* `potts.max` virtual tracks accept `max_edits=1`: the best score within one substitution.
* `gtrack_liftover` takes `multi_target_agg="nth"` (n in `params`) and the four coverage aggregations.
* `gcor` and `gsample` work on 2D expressions and take `band`; `gcis_decay` takes a 2D scope and `iterator`.
* `(w, h)` and cartesian-grid iterators accept any 2D expression, and a computed 2D track can be the iterator.
* `CONFIG["max_mem_usage"]` (KB) caps the memory of the parallel 2D imports, as R's `gmax.mem.usage`.
* `gdir_cd()` accepts absolute paths and directories outside `tracks/` (`".."` from `tracks/` is the database root), as in R.

### Performance

* `gtrack_2d_import` and `gtrack_2d_import_contacts` read the files and write the chromosome pairs in parallel, with identical track files: 2M points from one file in 1.8 s and 3.0 s (were 6.6 s and 17.7 s).
* Potts models score faster in the `potts` virtual tracks and `gseq_potts()`, most of all when their couplings link nearby positions (about 3x for four models summed side by side). Some scores change in the last digits, so a score exactly at a threshold can come out the other way.
* Overlapping `pwm` windows longer than 1 Mb slide instead of rescanning each window: 40 windows of 1.1 Mb stepping 1 kb take 0.17 s (were 2.5 s).
* 2D `gtrack_liftover` streams through C++ one chromosome pair at a time and writes R's files: 2M Hi-C points in 1.4 s (was 189 s); 56M points in 41 s and 4.4 GB.

### Bug fixes

* `gtrack_copy` of an indexed track from such a database keeps each value on its chromosome.
* `gtrack_liftover` matches an indexed source's chromosomes to the chain's with or without the `chr` prefix, as R does.
* `gtrack_array_import` reads a source file that names a chromosome by an alias (`1` for `chr1`), as R does.
* Per-chromosome files named by a chromosome alias (`1`, `1-chr2`, ...) are read, converted, copied and lifted over like canonically named ones; a canonically named file wins.
* `gdb_convert_to_indexed` leaves the database as it was when it fails or is interrupted, keeps the mode and group of `chrom_sizes.txt`, and puts the session back; a loaded dataset it changed is unloaded with a warning.
* `gtrack_copy(overwrite=True)` checks first and keeps the existing track until the copy succeeds.
* `gintervals_load` of an indexed big set no longer returns chromosomes deleted since, nor loses index data when other files sit next to the index.
* A forced `gtrack_2d_convert_to_indexed` re-packs the track (it was a no-op) and leaves it as it was if it fails.
* A call that could not fully write a track, interval set, track variable or attribute file (full disk, quota, an NFS error at close) fails and removes what it staged or half-wrote, instead of reporting success over a truncated file. `gtrack_modify` no longer commits a chromosome whose staged file failed to write.
* A `pwm` virtual track gives an interval the same value whatever the other iterator intervals are; over gapped iterator intervals or windows longer than 1 Mb, values change by under 3e-07 and match R misha 5.14.0.
* `pwm.count` with `spat_factor` respects `spat_min` / `spat_max` in every interval; it counted the whole interval after the first one of a scan.
* pwm virtual tracks return NaN for an interval where no motif fits between `spat_min` and `spat_max`, and `pwm.max.pos` with `spat_factor` returns NaN when no position can be scored (it reported 1 or the bin length).
* `gseq_pwm()` applies `spat_min` / `spat_max`, counted from `start_pos`, as R does (they were ignored).
* `gseq_pwm(bidirect=False, strand=-1)` counts spatial bins and breaks position ties from the 5' end, as R does, and `mode="count"` gives 0 for a sequence with no window.
* `pwm.max.pos` with `spat_factor` and a `gvtrack_filter` reports the position from the unmasked part R picks: parts are ranked by the score the position was chosen by, spatial weight included.
* `gseq_pwm(neutral_chars_policy="log_quarter")` charges an N log(1/4) on both strands, as R does; on sequences holding N it charged the reverse strand the column mean.
* `gvtrack_create` takes pwm, edit-distance and kmer parameters as a `params` dict, as R's `params` list does (these vtracks were created and then failed in `gextract`). `params` together with keyword arguments is an error, invalid kmers are refused at creation, and a palindromic kmer on `strand=0` warns, as in R.
* `gseq_kmer` accepts per-sequence `start_pos` / `end_pos` lists and an integer `extend`.
* `coverage` and `neighbor.count` virtual tracks return NaN, not 0, when an iterator shift moves the window off the chromosome.
* 2D statistics over NaN cells follow R (NaN propagates); results no longer depend on the tree layout. Recreate 2D tracks with NaN values written by an earlier pymisha.
* `gtrack_import` reads `.wig.zip` and `.bedgraph.zip` files, and WIG files that mix step sections with bedGraph lines, as R does.
* A truncated or corrupt bigWig, or one with data for both `chr1` and `1`, is an error instead of a partial import.
* `gtrack_2d_create`, `gtrack_2d_import` and `gtrack_2d_import_contacts` write R's files byte for byte. `gtrack_2d_import` reads each file's 7th column as the value, and `gtrack_2d_create` no longer mismatches values when some intervals are on unknown chromosomes.
* 1D `gtrack_liftover` merges overlapping lifted intervals and keeps NaN values as R does; an empty lift gives R's track (1D and 2D).
* 2D `gtrack_liftover` keeps NaN cells, turns infinite source values into NaN, and lifts indexed 2D sources, including from a relative path.
* With no `intervals`, `gcor`, `gsample`, `gbins_*` and `gcis_decay` use the 2D genome for a 2D expression, and `gdist` over a 2D scope uses its `iterator`.
* A computed 2D track read in Python values a partly covered object by its computer, as R does.
* In a subdirectory of an indexed database, tracks and interval sets are not created or converted where the chromosome order may differ, and `gtrack_modify()` refuses an indexed track in no loaded database, as R misha 5.13.2 does. `gtrack_copy()` without `db=` stops when the working directory is in no loaded database, and `gdir_rm()` refuses to remove the working directory.

## v0.14.0 (2026-09-22)

Supersedes 0.13.0 - 0.13.2, none of which were published: the last release on
PyPI is 0.12.2, so everything below arrives in one step. Minor rather than
patch because two changes are deliberate breaks - `gseq_pwm`'s `strand`
contract and the sign of the position it reports.

### Breaking

* `gseq_pwm` refuses `strand=0` when `bidirect=False`, where exactly one strand is read and `0` cannot name it. The `strand` default is now `1`, so an ordinary `gseq_pwm(bidirect=False)` call is unaffected. `gseq_potts` and the pwm/potts virtual tracks have always refused the combination.

* `gseq_pwm(mode="pos")` reports an unsigned position. Signing it by strand is the `pwm.max.pos` virtual track's convention, which that function had inherited by sharing a scorer; R reports the strand separately, through `return_strand`. The virtual track still signs.

### New

* The `potts`, `potts.max`, `potts.max.pos` and `potts.count` virtual track functions and `gseq_potts()`, ported from R misha - a pairwise (Potts) energy model scored across the genome.

### Bug fixes

### Bug fixes

* `gseq_pwm` refuses `strand=0` when `bidirect=False`, and its `strand` default is now `1`. Under `bidirect=False` exactly one strand is read, so `0` cannot name it; `gseq_potts` and the pwm/potts virtual tracks have always refused the combination. An ordinary `gseq_pwm(bidirect=False)` call is unaffected by the new default.

* `pwm.count` returned 0 for every interval when `bidirect=False` was given without a `strand`: the missing value reached C++ as strand 0, where neither the forward nor the reverse scan is enabled and every anchor scored `-inf`. The pwm virtual tracks default `strand` to 1 now, as the potts family already did.

* `gseq_pwm(mode="pos")` reported a position signed by strand. That is the `pwm.max.pos` virtual track's convention; `gseq_pwm` reports an unsigned position, as R does, and exposes the strand through `return_strand`.

* `neutral_chars_policy="average"` silently returned the `log_quarter` answer, because the C++ fast path implements only `log_quarter` and the gate admitted both.

* `gseq_pwm`'s Python fallback applied `prior` to the un-normalised matrix. On a count matrix - the ordinary way a motif arrives - that disagreed with both R and pymisha's own C++ path.

* `gseq_pwm`'s vectorized path charged the neutral rate for every non-ACGT byte, ignoring `neutral_chars`. An unlisted character scores `-Inf` now, as in R.

* A region of interest made `mode="pos"` report a position relative to the slice. Positions are on the full input sequence, as documented.

* `neutral_chars_policy="na"` dropped the offending window and reduced over the rest. One unanswerable window makes the whole sequence unanswerable, in every mode.

* A `pwm` or `potts` scan no longer materialises a sliding-window cache it cannot reuse: whole mm10 chr1 peaked at 4.3 GB and now peaks at 0.6 GB.

* `pwm.max.pos` reported ~1.8e19 of stack garbage when no anchor was scorable. It reports `NaN`.


* `pwm`, `pwm.max`, `pwm.max.pos`, `pwm.count` and every `gseq_pwm` mode silently scanned only the first 1,000,001 anchors of an interval, so a scan of anything longer than about 1 Mb answered from its first megabase and reported neither a warning nor an error. Recompute anything derived from either function over intervals larger than that - whole-chromosome iterators are the common case.

* The sliding log-sum-exp lost the window's sum whenever the departing value was its maximum and the rest sat more than about 37 nats below it, so `pwm` and `potts` returned a silently wrong value, or a spurious `-Inf` that reads as "nothing was scorable". Recompute anything derived from such a track scored over overlapping windows with a wide-dynamic-range model.

* `pwm.max.pos` and `potts.max.pos` reported a position rounded to an even neighbour once it exceeded 16,777,216, because positions were carried as single-precision floats. Positions are exact now; scores are unchanged.

### Earlier in this cycle

Ports the `potts` family from R misha, along with the pwm fixes that ship with it.

**Features**

- **New `potts` virtual track family and `gseq_potts()`**: scoring under a pairwise (Potts) energy model, `intercept + sum_i e[i, x_i] + sum_k J_k[x_i, x_j]` over a fixed-width window. Four virtual track functions - `potts`, `potts.max`, `potts.max.pos`, `potts.count` - plus `gseq_potts()` for bare sequences, both reading the same model: `e` (a `W x 4` energy matrix), `pairs` (1-based coupled positions) and `J` (their `4x4` coupling tables). A fitted model can be passed verbatim. A Potts carries energies, not probabilities, so there is no `prior` and no spatial weighting, and a window containing any non-ACGT base is left out of the reduction. `score_thresh` is required for `potts.count`, and `gseq_potts(bidirect=False)` requires an explicit `strand`. A `J` block labelled A, C, G, T is reordered by name, as `e`'s columns are. `gvtrack_filter` works on all four.

**Fixes**

- **`pwm.max` returned wrong values for `strand=-1` over overlapping iterator intervals.** The sliding window keyed its running maximum as if the scan target ran forward, but on the minus strand the target is reverse-complemented, so it evicted the anchors it had just brought in. Measured on 40 intervals stepping 1 bp with a 6 bp PSSM: 36 of 40 positions wrong, max difference 3.73. `pwm`, `pwm.count` and `pwm.max.pos` were unaffected. **Recompute anything derived from a minus-strand `pwm.max` track scanned with an overlapping iterator.**
- **`gseq_pwm()` combines the two strands the way the pwm virtual tracks do.** Under `bidirect=True`, `mode="max"` took the maximum of the forward and reverse-complement scores where `pwm.max` log-sum-exps them, and `mode="count"` thresholded the two strands separately, so a window matching on both was counted twice. Both now take the vtrack's union. `mode="pos"` still maximises, because it has to name a strand. This affected the pure-Python scoring paths only - the ones reached with `neutral_chars`, `gap_chars`, `start_pos`/`end_pos`, `extend` or `return_strand` - so the C++ fast path's numbers do not move.

## v0.12.2 (2026-09-03)

- **Finishes the conda macOS fix.** 0.12.1 closed the `drand48` half; the same stricter toolchain then rejected `std::to_string` used without `<string>` in four files. Both are the same latent bug - headers that used to arrive transitively - not a change in behaviour. Verified by compiling every translation unit against clang/libc++, which reproduces the failure and now passes.

## v0.12.1 (2026-09-03)

- **Fixes the conda macOS build.** `drand48()` was called without including `<stdlib.h>`, which declares it; the include used to arrive transitively. conda-forge's macOS toolchain moved and every `arm64-apple-darwin` conda build began failing with "use of undeclared identifier 'drand48'". The usage is unchanged since 0.11.1 - the include was missing all along. PyPI wheels and Linux builds were never affected.
- Internal: two mypy errors in `_check_vtrack_params` that blocked CI on Linux. Because the type check runs before the tests, 0.12.0's Linux test suite never ran; it passes (4753 tests).

## v0.12.0 (2026-09-03)

Ports R misha 5.11.15-5.11.26.

**Fixes**

- **PWM `*.pos` funcs reported wrong positions for `strand=-1`.** `pwm.max.pos` was off by one, `pwm.edit_distance.pos` returned reverse-complemented coordinates, and `pwm.edit_distance.lse.pos` mirrored the position about the interval. They now all report the 1-based start of the match in forward-strand orientation, on either strand and under either `bidirect` setting. **Recompute anything derived from a `*.pos` track.**
- **PWM virtual tracks with `spat_factor` returned wrong values in every iterator bin after the first**, affecting `pwm`, `pwm.max`, `pwm.max.pos` and `pwm.count`. `gextract(..., iterator=N)` was enough to hit it; observed errors exceeded 3 log-likelihood units, and `pwm.max.pos` could be off by tens of bp. **Recompute anything derived from a spatially-weighted PWM track.**
- **`pwm.max.pos` returns NaN instead of a fabricated position** when the fetched sequence is shorter than the PSSM, which happens at a chromosome end with `extend=True`.
- **`gseq_pwm(mode="pos", strand=-1)` reported a position in neither forward nor reverse-complement coordinates.**
- **`gvtrack_create` rejects parameters the function does not accept.** A misspelled key (`bidrect=`, `spat_binn=`) was silently dropped and defaulted.
- **Overlapping intervals used as a 1D iterator now warn that they were merged**, naming one merged pair and the row it became. Results are unchanged, but an interval nested inside another used to disappear with no trace. For one value per interval, pass the same intervals as `gextract`'s scope and map back with `intervalID`.
- **`gtrack_import` reports the chromosome names it skipped.** A partial name match imported the rest silently; unmatched scaffolds are now logged and an unmatched primary chromosome warns.

**Features**

- **New virtual track function `pwm.n_mutations`**: the number of single-base substitutions that each independently bring a window across `score_thresh` (0 when the threshold is already met, NaN when no single edit suffices). Takes the same parameters as the `pwm.edit_distance` family.

**Behavior**

- **`max_processes` now defaults to at most 32 workers**, past which the per-worker cost outweighs the added parallelism. The cap only binds above 46 cores; set `pm.CONFIG["max_processes"]` for workloads that scale further.

## v0.11.1 (2026-08-25)

- **Fixes the macOS build, which 0.11.0 broke.** `[[noreturn]]` was placed on a `friend` declaration in `src/pymisha.h`; gcc accepts that and clang rejects it, so every macOS build failed with "an attribute list cannot appear here". 0.11.0 published Linux wheels and an sdist but no macOS wheels, so `pip install pymisha==0.11.0` on a Mac fell back to the sdist and failed to compile. No behaviour change on any platform - the attribute stays on the function's own declaration, which is what callers see.

## v0.11.0 (2026-08-24)

**MINOR, not a patch: the first item changes numbers that existing scripts already print.**

- **Behavior fix: an overlapping interval scope is now counted once, as R misha counts it.** `gsummary`, `gquantiles`, `gcor`, `gscreen`, `gsample`, `gsegment`, `gwilcox` and `gpartition` took a scope literally, so two intervals covering the same base counted that base twice. `gsummary("dense_track", intervals=<chr1:0-1000, chr1:500-1500>)` reported 40 intervals and sum 2.557778 where R misha reported 30 and 2.337778 - same call, same data, silently different answer. They now canonicalise the scope first, as misha does in all twelve of its aggregating entry points. **If you pass a non-canonical interval set to any of those functions, your numbers change** - they were inflated before. `gextract` is deliberately unchanged: it reports per-interval rows with an `intervalID`, and misha does not unify there either.
- **Database files written from Python now carry the same permissions as those written from C++.** Under the common `umask 022` a track directory came out `0770` while the namespace directory holding it came out `0755`, and `.interv`, `.attributes` and `.db.cache.dirty` came out `0644` - so a colleague could not overwrite from either package what you had saved from Python, and a `0644` `.db.cache.dirty` blocked R's own staleness marker. Set `CONFIG["permissions_umask"] = None` to leave your umask alone.

- **A C++ error raised with no misha call on the stack no longer keeps running.** `verror()` set the Python exception and then returned to the code that raised it, so the caller carried on with invalid state: `_pymisha.pm_interv_register()` before `gdb_init()` segfaulted the interpreter, and a malformed WIG/BedGraph parsed past the bad line and returned a dict with an error already set. It now always raises `pymisha.error`.
- **`gtrack_modify()` no longer edits the track in place.** It was the only pymisha writer that did, so an interrupt, a bad expression or a full disk left the track durably half-old and half-new under its real name, structurally valid, with nothing marking it as damaged. It now writes to a staging copy and commits by rename, as every other writer does. Note the cost: on an indexed database all chromosomes of a track share one file, so the staging copy is the size of the track.
- **A track directory that changes - removed, recreated, renamed, converted - is no longer read through its old layout.** The parsed track index was memoised per directory for the life of the process and nothing ever dropped it, so `gtrack_rm` + recreate, `gtrack_mv` and the indexed converters could leave later reads failing with `Cannot open .../track.dat` or, worse, quietly returning the wrong rows. Restarting the interpreter was the only cure.
- **Track writes now report a full disk instead of silently truncating.** Dense and sparse track files were finalised through `fclose()`, where a deferred `ENOSPC` has nothing left to raise it to; creation reported success and the track read back short.
- **Track creation now flushes to stable storage before publishing the new track.** `rename()` is atomic against other processes but not against a machine dying, which could leave a completed track name pointing at data still in the page cache. Costs under 1% of a track creation, and nothing at all on NFS.
- **A failed call no longer changes the behaviour of later, unrelated ones.** Calling anything that needs a database before `gdb_init()` leaked an internal reference count, after which every subsequent call skipped module initialisation for the life of the process - a different exception type from the identical call, and the umask misha applies to new files silently stopped being set.

## v0.10.1 (2026-08-24)

- Internal: the C++ error path can no longer fall through and return to the code that raised it. Ported from misha 5.11.22, which shares these sources.

## v0.10.0 (2026-08-23)

- **A PWM threshold must now be spelled out, and it must be a number.** `gvtrack_create(func="pwm.count")`, the `pwm.edit_distance` family and `gseq_pwm(mode="count")` used to default `score_thresh` to 0. PWM scores are log-likelihoods, so 0 counts nothing for most matrices: a forgotten argument came back as a confident zero. They now raise instead.
- **A threshold that cannot be read as a number is an error, not a 0.** A list, a bool, a misspelled string or `NaN` were all silently accepted as 0; `NaN` in particular made every comparison false, which is indistinguishable from a threshold nothing reaches. A string spelling of a number is still accepted, as in R.
- Matches misha 5.11.19/5.11.20. **Breaking:** calls that relied on the old default now raise, which is the point - pick a threshold from your own matrix's score distribution, e.g. with a `pwm` or `pwm.max` virtual track.

## v0.9.5 (2026-08-23)

- **A misha error raised inside a worker process now reaches you with its message.** `pymisha.error` was not importable under its own name, so multiprocessing could not pickle it and any error raised during a parallel `gextract` surfaced as an opaque `PicklingError` instead.

## v0.9.4 (2026-08-19)

- **Errors PyMisha recovers from are no longer invisible.** Every fallback reports what it caught on the `pymisha` logger, off by default: turn it on with `logging.getLogger("pymisha").setLevel("DEBUG")`.
- **Handlers that meant "this is not that kind of track" no longer swallow everything else.** A probe written to tolerate a missing file also absorbed `MemoryError`, a corrupt file, and any bug in the code it was probing; those now propagate instead of turning into a plausible wrong answer.
- **`gtrack_import_set` reports each file it could not import**, matching R's `gtrack.import_set`. A bulk import that quietly dropped files was the case a debug-level log would have hidden.
- A database that cannot be marked dirty for a sibling R session - a read-only groot, say - warns instead of staying silent.

## v0.9.3 (2026-08-14)

- **Interval sets written by pymisha are readable by R misha again** - the serialized data.frame was missing R's OBJECT bit. Sets written by earlier versions must be re-saved.
- **Tracks and interval sets created, removed or renamed in pymisha are now visible to a fresh R `gsetroot()`**; pymisha never wrote R's `.db.cache.dirty` marker, so R served a stale inventory.
- **`pwm.edit_distance`, `pwm.edit_distance.pos` and `pwm.max.edit_distance` no longer return `NaN` for windows that already satisfy the threshold.** Ported from R misha 5.10.3.
- **2D interval coordinates are now validated as 1D coordinates are.** Negative, `NaN`, inverted, zero-width and past-the-chromosome rectangles raise instead of returning wrong rows or `None` - in `gextract`, `gscreen`, the `gintervals_2d_*` set operations, `gintervals_save`, and `gtrack_2d_create` / `gtrack_2d_import` / `gtrack_2d_import_contacts`.
- **A failed `gintervals_update` no longer deletes the set it was updating**, and a set's attributes survive an update. `gintervals_mapply(..., intervals_set_out=)` had the same flaw.
- **A 2D virtual-track iterator shift that runs off a chromosome end no longer raises** - the rectangle is clamped as R does, and a shift that collapses it yields `NaN`.
- **Porting trap:** `gextract("expr1", "expr2", intervals)`, R's variadic shape, silently drops `expr2`. Pass a list instead: `gextract([expr1, expr2], intervals=...)`. See "Argument shape" in `docs/guides/parity.md`.
## v0.9.2 (2026-08-14)

- **`gextract` over many tracks is no longer pinned to a single process when the iterator is a DataFrame.** Passing `iterator=<DataFrame>` disabled multitasking for the whole call, so extracting dozens of tracks ran serially. With the track data not already in the page cache this cost roughly 25x - a 56-track scan of one chromosome took ~90s where R misha took ~4s. Extractions with 8 or more expressions now split the expressions across workers, as they already did for other iterator types.
- **`max_processes` now defaults to 70% of the machine's cores** (as R misha's `gmax.processes` does) instead of a flat 20, which left large machines idle. Worker counts are clamped to the actual core count, so smaller machines are unaffected. Set `pm.CONFIG["max_processes"]` to pin it.
- **Parallel `gextract` no longer oversubscribes small machines.** The forked worker paths sized the pool from `max_processes` alone, ignoring how many cores were available - 56 expressions on a 4-core machine forked far more workers than cores.
- **Repeating the same expression in one `gextract` no longer drops columns** when the call runs in parallel. Duplicate expressions are disambiguated by name (`expr`, `expr_`, ...) per worker, so two workers could return the same column name and silently overwrite each other.

## v0.9.1 (2026-08-10)

- **A missing (`NaN`) interval coordinate now raises on all platforms.** In v0.9.0 the check relied on how `NaN` converts to an integer, which is platform-dependent: on Apple silicon it did not fire and a `NaN` start was silently read as position `0`. Affects macOS arm64 users of v0.9.0 who passed interval coordinates containing `NaN`.

## v0.9.0 (2026-08-10)

- **Invalid interval coordinates now raise instead of crashing or returning wrong values.** A negative `start` previously read outside the mapped track file, killing the interpreter with a segfault - or, when the read stayed within the same memory page, silently returning values from the wrong position. `gextract`, `gsummary`, `gscreen`, `gquantiles`, `gdist`, `gpartition` and `gseq_extract` were all affected.
- **Interval coordinates are validated as in R misha.** `start < 0`, `start >= end`, `end` past the end of the chromosome, and missing (`NaN`) coordinates each raise a specific error. **This is a behavior change:** coordinates past a chromosome end previously returned `NaN` rows (and `N`s from `gseq_extract`); they now raise. Use `gintervals_force_range` to clamp intervals first.
- **`global.percentile` virtual tracks no longer return values computed from an older version of a track.** Recreating or modifying a track under the same name left the cached genome-wide reference in place, so every percentile could come back as `1`. Cached percentile tables and the indexed 2D track reader are now invalidated with the rest of the database state.
- **Float and categorical interval columns are accepted.** `start`/`end` of any numeric dtype (`float64` from a CSV read with blanks, `int32`, nullable `Int64`) and a categorical `chrom` column now work instead of raising a conversion error.
- **`gtrack_export_bedgraph` is ~12x faster** and takes a `header=` argument to omit the `track type=bedGraph` line. `gtrack_export_bigwig` no longer loads the whole intermediate bedGraph into memory.

## v0.8.22 (2026-08-10)

- **Linux wheels are now built for glibc 2.28+ (`manylinux_2_28`, i.e. RHEL 8 / Ubuntu 20.04 and newer).** NumPy no longer ships `manylinux2014` wheels, so the old build image could not produce a v0.8.21 wheel. Older systems can still install from the source distribution.

## v0.8.21 (2026-08-10)

Ports R misha 5.11.11-5.11.12:

- **`gtrack_create_sparse` can take its values from a `value` column of `intervals`.** `values` is now optional; omitting it rules out a values/intervals row-order mismatch. Note that `gintervals()` returns its rows sorted, so a separately held value array must be reordered to match.
- **PWM energy scoring treats `N`/`*` the same on both strands.** The reverse strand used `log(0.25)` where the forward strand used the PSSM column average; both now use the average. Genomic virtual-track scoring is unaffected (windows containing `N` are masked to `-inf` first).

## v0.8.20 (2026-07-02)

- **`gintervals_annotate` restores neighbor rows with a stable sort.** With `maxneighbors > 1` and `tie_method="min.start"`/`"min.end"`, the per-query neighbor ordering is now preserved deterministically instead of relying on the platform's (non-stable) default sort.

## v0.8.19 (2026-07-02)

Ports recent R misha correctness fixes (5.11.2-5.11.10):

- **`gtrack_liftover` aggregation fixes.** Lifted dense-track values change for chains whose blocks are not aligned to the target bin grid (i.e. most real liftovers):
  - A lifted contribution spanning a target-bin boundary is no longer dropped from the next bin when an overlapping chain shares its interval (previously gave spurious `NaN`s or wrong aggregates).
  - Distinct source bins of the same chain that map into one target bin are now aggregated (`max`/`sum`/`mean`/`count`) instead of collapsing to the first bin's value.
  - With `na_rm=True`, a chain mapping both a finite and a `NaN` source bin into one locus keeps its finite value instead of being discarded wholesale.
- **2D `gtrack_liftover` aggregates overlapping mapped rectangles** into disjoint cells (honoring `multi_target_agg`/`na_rm`/`min_n`), instead of inserting overlapping objects that corrupted read-back and double-counted.
- **`pwm.edit_distance*` virtual tracks no longer read out of bounds for motifs longer than 64 bp.**
- **`gintervals_annotate` fills `na_value`** for query intervals with no neighbor in range (previously left as `NaN` when other queries in the same call matched).
- **`gsetroot` leaves the current database loaded** when the target's `chrom_sizes.txt` is missing or malformed, instead of unloading the session on the failed call.
- **`gintervals_mark_overlaps` returns correct groups for input not sorted by (chrom, start)** - it previously scrambled groups, joining an isolated interval to a cluster and isolating a real cluster member.
- Strand-autocorrelation coverage for a read near a contig end is clamped to the last bin (R-parity).

## v0.8.18 (2026-06-23)

- **Listing interval sets no longer errors when a track is being removed concurrently.** `gintervals_ls` and dataset loading skip misha's transient `.trash.*` removal directories instead of failing with `FileNotFoundError` if one is unlinked mid-scan.

## v0.8.16 (2026-06-23)

- **`gintervals_quantiles` no longer collapses nearby percentile columns.** Percentile column names now use the shortest decimal that round-trips the value, so close percentiles (e.g. `0.123456789` and `0.1234567891`) keep distinct columns instead of both rounding to `0.123457` and silently dropping one. Common percentiles are unchanged (`0.5`, `0.95`, ...).

## v0.8.14 (2026-06-21)

- **`gextract` no longer truncates column names to 40 characters.** Auto-generated column names now use the full expression (e.g. the complete track name) instead of `<first 37 chars>...`. Long track names that previously collapsed to the same truncated column - silently dropping one - are now kept distinct. Pass `colnames=` to set names explicitly.

## v0.8.13 (2026-06-05)

Performance (all results unchanged):

- **BED and tabular track import are faster.** The common tab-delimited case is parsed with a vectorized reader instead of a per-row Python loop (~2.5x BED, ~3.2x tabular on multi-million-row inputs); space-delimited and non-standard files fall back to the original parser.
- **`gintervals_force_range` and `gintervals_normalize` are vectorized** - the per-row chromosome-boundary clamp is now a single numpy pass.
- **Loading indexed ("bigset") interval sets avoids a temporary file per chromosome.** Each chromosome shard is decoded directly from memory instead of being written to and re-read from a temp file (notably faster on networked filesystems).
- **`gsynth_score` is ~2x faster** - the per-base-pair log-probability lookup is a single vectorized gather instead of a Python loop.
- **2D track creation is slightly faster** - the quadtree writer uses a cheaper per-object NaN test.

## v0.8.12 (2026-06-03)

Performance (all results unchanged):

- **`gquantiles` / `gintervals_quantiles` are faster when the data fits in memory.** Percentiles are selected with `nth_element` over the reservoir instead of a full sort (~3x for typical percentile counts), and the multitasked path no longer re-sorts the merged reservoir on the parent.
- **Multi-chromosome `gextract` parallelizes by balanced base-pair ranges.** Large extracts (e.g. genome-wide over `gintervals_all()`) split the scope into bp-balanced chunks across workers - splitting a single large chromosome when needed - instead of one chunk per chromosome bounded by the largest chromosome. ~4x on a 3-large-chromosome extract with 6 processes (more on cold cache).
- **Multiple dense virtual tracks over the same source are read once.** When several virtual tracks share the same source track and `gvtrack_iterator` shift, the source is read once per output bin and shared across them instead of re-read per vtrack. ~1.7x when extracting 8 such vtracks together.

## v0.8.11 (2026-06-02)

- **Windowed virtual-track reductions over dense tracks are now incremental (R 5.10.2 parity).** A `sum`/`avg`/`nearest`/`lse`/`exists`/`size` virtual track with a sliding window (`gvtrack.iterator(sshift=, eshift=)`) scanned bin-by-bin now maintains a running window instead of recomputing the reduction from scratch at every step. The motif-energy workload (windowed `lse` reduced by `gquantiles`/`gscreen`) is ~8x faster on a 1000-bin window (hg38); results are unchanged. Set `PYMISHA_DISABLE_SLIDING_REDUCER=1` to force the legacy per-bin recompute.
- **`global.percentile` virtual tracks now match R bit-for-bit** - the windowed mean no longer differs from R by ~1 float32 ULP at quantile-break boundaries.
- **`exists` / `size` virtual tracks over a single all-NaN dense bin now return 0** (matching R) instead of 1.

## v0.8.10 (2026-06-01)

- **Documentation corrections (no code changes).** The R-parity guide and several capability notes were out of date. Fixed: COMPUTED 2D tracks are now documented as readable for `AreaComputer2D`/`TestComputer2D` (Hi-C `Potential`/`Technical` computers and creation remain unsupported); array tracks and the 2D iterator family work through the C++ scanner; array and 2D tracks support the indexed format; gene annotations install via `gdb_install_intervals`/`gdb_build_genome`. Removed stale "not implemented" notes for features that have shipped (`gvtrack.array.slice`, liftover, SAM import). Added a reproducibility note (NumPy vs R RNG; nearest-neighbor tie ordering).

## v0.8.9 (2026-06-01)

- **Per-chromosome dense tracks whose first chromosome has no data no longer error in `gtrack_info` / `gtrack_copy`.** A per-chrom dense track may legitimately lack a file for the genome's first chromosome (an empty scaffold, or a partial track). `gtrack_info` probed that chromosome to read the bin size and failed with "No such file or directory"; since `gtrack_copy` reads the source's info, copying such a track also failed. It now reads the bin size from the first chromosome that actually has data. (Per-chromosome companion to the v0.8.0 indexed-track fix.)

## v0.8.8 (2026-06-01)

- **`gtrack_2d_get_insu_doms` and `gtrack_2d_get_insu_borders`**: thin `gscreen` wrappers that extract TAD-style domains / borders from a 1D insulation track. R parity for the same-named test-helper idioms in misha (now public API in pymisha).
- **`gtrack_array_import(track, description, *srcs)`**: create an array track by merging one or more sources. Each source is either an existing array-track name or a tab-separated file with header `chrom\tstart\tend\t<col1>...`. Sources sharing an identical interval merge cell-wise; sources sharing a column name chain through a consistency check; partial overlaps raise. R parity for `gtrack.array.import`.
- **`gtrack_array_extract` gains `file=` parameter**: writes the result as a tab-separated table without the `intervalID` bookkeeping column, mirroring R's behaviour. The TSV is consumable by `gtrack_array_import`.
- **`gextract(file=)` no longer writes the `intervalID` column** (R parity). The in-memory `DataFrame` is unchanged; only the on-disk TSV is affected.

## v0.8.7 (2026-05-31)

- **`intervals_set_out=` on `gextract` / `glookup` / `gpartition` now stores value columns alongside the geometry.** The saved interval set is the full extraction frame minus the bookkeeping `intervalID`, matching R's `C_gextract` writer. Previously pymisha sliced to `chrom`/`start`/`end` (and deduplicated for `gextract`), so the loaded set lost `dense_track`, `bin`, lookup `value`, etc. - a round-trip drop that R never did.
- **`gintervals_load` now accepts a *track* name and returns its underlying geometry**, mirroring R's `.gintervals.load_file` track branch. 1D tracks yield per-bin `(chrom, start, end)`; 2D RECTS tracks yield per-rect `(chrom1, start1, end1, chrom2, start2, end2)`. `gintervals_intersect` / `_union` / `_diff` therefore now accept track names as either operand. Previously these calls raised "Intervals set does not exist".
- **`gintervals_update` now supports 2D interval sets via `chrom1=` / `chrom2=`.** Previously the 2D arms of R's `gintervals.update` (bigintervs2d, multi-chrom-pair updates) had no Python equivalent.

## v0.8.6 (2026-05-31)

- **CI is green again on `main`.** Three patches needed since v0.8.3 left the suite red:
  - **Reverted v0.8.3's "2D-source value vtrack iterator defaults to source rects".** That flip won one r_parity case (`test_real_k562_vtrack_weighted_sum`, now re-xfailed) but silently changed the output shape of every 2D-source vtrack (`area`, `weighted.sum`, `exists`, `size`, `first`, `last`, `sample`, `min`, `max`, `avg`) - too breaking with only a single r_parity test to anchor the right per-func behaviour. The pre-v0.8.3 contract is restored: `gextract("v", scope_2d)` over a 2D-source vtrack returns one row per scope interval with the aggregated value. Pass an explicit `iterator=` to opt in to per-rect iteration.
  - **`_read_file_header` API reverted to returning `(is_points: bool, num_objs, data)`.** v0.8.4 widened it to `(kind: str, ...)` which broke external test callers that pass `is_points` straight through to `query_2d_track_opened` (the C++ binding does a truthy check). COMPUTED tracks share the 48-byte RectObj layout with RECTS, so `is_points = False` is the right answer there. A new lightweight `_file_track_kind(path)` helper sniffs the signature for callers that specifically need `"COMPUTED"`.
  - **`test_computed_tracks.py` stub now writes `CT2_POTENTIAL`** (=1) instead of the all-zeros byte (which is `CT2_AREA` - supported since v0.8.4). The file's intent - "COMPUTED tracks with an unsupported computer must raise NotImplementedError" - is preserved.

## v0.8.5 (2026-05-31)

- **COMPUTED 2D tracks now clip stored rects to the query and recompute the cached value when needed.** R's `Computed_val<T>::val(rect, band)` returns the cached `v` only when `rect` exactly matches the stored coords (and the band contains it); otherwise it recomputes via `Computer2D::compute(rect, band)`. Pymisha's 2D extract now clips each emitted stored rect to (query ∩ band) via the R-parity `DiagonalBand::shrink2intersected` and routes mismatching cases through `recompute_or_cached`, mirroring `update_stat`. `TestComputer2D` mod operator now uses C-style truncation (truncation toward zero, sign of dividend) - matters when band-shrinking produces negative coordinates. `DiagonalBand.do_contain` + `intersected_area` corrected to mirror R's source exactly. Flips r_parity gextract.50 (`2 * test.computed2d + 17`), gextract.55 (band query), gextract.58 (scope-clipping at chrom boundaries), gextract.43 (iterator=COMPUTED + multi-expression).

## v0.8.4 (2026-05-31)

- **COMPUTED 2D tracks backed by `AreaComputer2D` / `TestComputer2D` are now readable.** `gextract`, `gsummary`, `gquantiles`, and related routines used to raise `NotImplementedError` on any track of type `"computed"`; pymisha now parses the COMPUTED file format (signature -11), dispatches the embedded Computer2D header (`CT2_AREA` / `CT2_TEST`), and reads the StatQuadTreeCached payload via the existing RECTS machinery (Computed_val<float> on-disk layout matches RectObj). Aggregation-only paths (`gsummary`, `gquantiles`, scope-level `gscreen`) consume cached node stats and return R-parity values for these tracks. `PotentialComputer2D` / `TechnicalComputer2D` (Hi-C normalisation) and the per-rect compute-on-mismatch fallback (used when an iterator emits clipped or grid-binned rects whose coords don't exactly match a stored rect) remain deferred.

## v0.8.3 (2026-05-31)

- **A value-based 2D vtrack with no explicit iterator now iterates the source 2D track's rects.** `pm.gvtrack_create("v", "hic.track", "weighted.sum"); pm.gextract("v", scope_2d)` (no `iterator=`) used to fall through to one-row-per-scope-interval aggregation; it now defaults the iterator to the source 2D track's rectangles (one row per source rect in the scope), matching R's per-vtrack default iterator. Pass `iterator=scope_2d` to keep the prior one-row-per-scope-interval behavior. 1D iterator shifts (`gvtrack_iterator(sshift=, eshift=)`) set on a 2D-source vtrack are now rejected by the scanner path too (the legacy path already rejected them).
- **Mixing a 1D dim-projected vtrack with a bare 2D track under a 2D scope now projects each rect.** `pm.gextract(["dist1_dim1", "dist2_dim2", "hic.track"], scope_2d)` used to compute the dim-projected vtracks once for the whole scope and broadcast that single value to every rect row; it now defaults the iterator to the lone 2D track in the expression and projects each rect's `[start1,end1]` / `[start2,end2]` independently per row, matching R's implicit-iterator behaviour for a 2D-track-bearing expression.
- **`gintervals_neighbors` on 2D intervals now normalizes chrom names on both sides.** Passing two 2D-interval DataFrames whose `chrom1` / `chrom2` columns disagreed on the `chr` prefix (one carried it, the other didn't) silently produced `None` because the per-chrom-pair grouping is a literal string compare; both inputs are now normalized through the same loader path as the 1D `gintervals_neighbors`, so a query of e.g. `("1", ...)` matches targets of e.g. `("chr1", ...)`.

## v0.8.2 (2026-05-31)

- **`gintervals_neighbors` on 2D interval sets now handles large unbounded inputs.** A nearest-neighbor query without a `maxdist*` window on intervals beyond a few million rects previously raised `NotImplementedError`; it now runs an in-memory quadtree NN iterator in C++ (port of R misha's `StatQuadTree::NNIterator`), matching R's per-axis-unsigned-gap geometry. R's `priority_queue` tie-break order on equidistant `maxn=1` neighbors is not portable across STL implementations and is not replicated; query rows that hit such ties may pick a different (but equidistant) neighbor. 2D track names passed as `intervals1` / `intervals2` are now materialized via `gextract` over the 2D ALLGENOME(full) scope (R parity).

## v0.8.1 (2026-05-31)

- **2D tracks built with NaN-valued rectangles now retain the NaN rects, matching R.** `gtrack_lookup` with `force_binning=False` on a 2D source, and any other path constructing a 2D RECTS track from NaN-bearing values, previously silently dropped NaN rects so the resulting track was incomplete (an off-diagonal `gtrack_lookup` query returned `None`); they now write the NaN rects to disk, exclude them from per-bin stat aggregations (avg / min / max / sum / weighted.sum), and `gextract` returns all rects including NaN values. `gtrack_lookup` also now evaluates the 2D scope under `mode="full"` so off-diagonal chrompair queries return data.

## v0.8.0 (2026-05-29)

- **`distance` / `distance.edge` / `distance.center` virtual tracks now return the true nearest source interval on overlapping or nested sources.** The previous scan could return a non-nearest interval, even a nonzero distance for a query that overlaps a source (e.g. against `rmsk`-style nested intervals). All three now use the same nearest-neighbor index as `gintervals_neighbors`, so `distance.edge` matches it exactly. `distance.center` also no longer errors when the source intervals overlap: a bin center inside several intervals resolves to the nearest center.
- **`gdb_install_intervals` / `gdb_build_genome` now attach `name` and `geneName` columns to the installed `tss` / `exons` / `utr3` / `utr5` sets.** `name` is the transcript accession; `geneName` is the gene symbol (from the `gene_name` attribute, falling back to `gene_id`, blank when the source has neither). Overlapping features that unify to one interval concatenate their distinct symbols with `;`.
- **Indexed dense tracks whose first chromosome has no data no longer report `bin_size = 0` or crash on read.** A packed/converted indexed track whose leading chrom has an empty index entry left the bin size uninitialized, so `gtrack_info` reported `bin_size = 0` and subsequent reads divided by zero. The bin size is now back-filled from the first non-empty chromosome.

## v0.7.1 (2026-05-28)

- **2D `gextract` with a diagonal `band` now clips emitted rectangle coords to the band-intersected area.** Each contact rectangle returned by a 2D extract (raw track or scanner-driven aggregation over an intervals iterator) is now shrunk to the smallest bounding box containing its intersection with the band, matching R's `DiagonalBand::shrink2intersected` (so e.g. a 10kb-bin contact on the diagonal with `band=(-1024, 1024)` keeps its on-diagonal slice instead of returning the full bin). Previously pymisha returned the raw stored coords. Inter-chrom rectangles under an active band are now skipped, matching R.
- **`weighted.sum` (and other 2D stats) over a near-diagonal band now agree with R.** The band-intersected area formula used a wrong corner (`y1` instead of `y2`) in the d1-triangle subtraction, over-reporting area by ~3x on contact bins that straddle the diagonal. Fixed to match R's `DiagonalBand::intersected_area`.
- **2D `gextract` over a 2D-intervals scope/iterator now normalizes chromosome names (`chr1 ↔ 1`) before looking them up.** Previously the C++ scanner path used a raw chrom-name lookup, so passing a DataFrame whose `chrom1`/`chrom2` carried a `chr` prefix against a DB that stores chroms without it (or vice versa) produced `chromid=-1` and combined with a registered virtual track could crash with `std::bad_alloc`. The 1D `gextract` path already normalized; the 2D scanner path now does too.
- **`gintervals_2d` recycles a length-1 axis against a length-N axis.** `gintervals_2d("chr1", starts, ends)` (axis2 omitted) now produces N rows of `(chr1, starts[i], ends[i]) × (chr1, 0, chrom_size)`, matching R's `data.frame`-style recycling. Previously this raised `ValueError("chroms1 and chroms2 must produce the same number of intervals")` when axis1 was a vector and axis2 fell back to chromosome-wide defaults. Equal-length 1D-vector arguments continue to pair positionally.

## v0.7.0 (2026-05-28)

- **`gextract` now honors a 2D-intervals iterator (DataFrame or interval-set name).** `gextract("rects_track", scope_2d, iterator=other_2d_intervals)` (or `iterator="my_2d_set"`) iterates the rectangles of `iterator ∩ scope` and evaluates the expression on each (with `intervalID` attributing each row to its scope interval), matching R's 2D intervals iterator. Previously the 2D iterator was ignored and the whole scope was object-enumerated.
- **`giterator_intervals` over a bare 2D track now visits all chrom pairs.** `giterator_intervals("rects_track")` (no scope) now enumerates every rectangle of the track, not just the intra-chromosomal (diagonal) ones, matching R's whole-genome 2D scope. It also accepts a 2D-intervals DataFrame or interval-set name as the `iterator` (returning `iterator ∩ scope` cells), and a 2D-track name as the scope.
- **`gintervals_summary` now supports a 2D-intervals iterator (DataFrame, interval-set name, or 2D-track name).** `gintervals_summary("rects_track", scope_2d, iterator=other_2d_intervals)` summarizes the expression over the iterator cells within each scope interval (one row per scope interval), matching R.
- **`gintervals_neighbors` now supports 2D intervals.** For two 2D-interval sets it finds, per query rectangle, the nearest target rectangles on the same chrom-pair within a per-axis distance window (`mindist1`/`maxdist1`/`mindist2`/`maxdist2`), ordered by Manhattan distance, returning `dist1`/`dist2` columns - matching R. Previously any 2D input raised `NotImplementedError`. (A nearest-neighbour search over very large *unbounded* sets still needs a scalable quadtree NN iterator and raises a clear error.)
- **`gintervals_2d_intersect` is now scalable.** The pairwise rectangle intersection is computed per chrom-pair with an in-memory quadtree instead of an `O(n1·n2)` broadcast, so intersecting large 2D screens (e.g. 10^5 × 10^5 rectangles on one chrom-pair) no longer exhausts memory. Results are unchanged.

## v0.6.0 (2026-05-27)

- **Array tracks now work in the track-expression scanner.** A `array` track can be used directly in a track expression (`gextract("my.array", ...)`, `gextract("2 * my.array + 17", ...)`), mixed with dense/sparse tracks under an explicit iterator, as the iterator itself (`iterator="my.array"`, one bin per row), and as the source of a value-based virtual track (`gvtrack_create("v", "my.array", "min")`). Each bin's columns are reduced to a scalar (default: average over all columns) which is then aggregated over the iterator interval, matching R. Previously any array track in an expression or as an iterator raised "scanner does not support array tracks".
- **`gvtrack_array_slice` virtual tracks now evaluate through the fast C++ scanner and support a column quantile.** Selecting a column subset and reduction (`gvtrack_array_slice("v", ["col1", "col3"], func="max")`) is now computed in C++ and, with no explicit iterator, iterates the array's native bins (one value per bin), matching R exactly - including R's float32 standard-deviation accumulation. `func="quantile"` with `params=<percentile>` is now accepted (previously raised `NotImplementedError`).

## v0.5.2 (2026-05-27)

- **`giterator_intervals` now accepts a numeric 2D iterator.** `giterator_intervals(expr, scope, iterator=(width, height), band=...)` over a 2D scope enumerates the fixed-size grid cells (clipped to the scope and the optional diagonal `band`), matching R's `giterator.intervals(expr, scope, iterator=c(width, height))`. Previously a two-element numeric iterator over a 2D scope raised "intervals must have 'chrom', 'start', and 'end' columns".
- **A dim-projected 1D virtual track now honors a 2D iterator.** `gextract("v", scope_2d, iterator="rects_track")` for a 1D vtrack with `gvtrack_iterator(dim=1/2)` now iterates the iterator's 2D cells - projecting each onto the chosen axis and evaluating the vtrack there (one row per iterator cell), matching R. Previously the iterator was ignored and the vtrack was evaluated once per 2D scope interval.

## v0.5.1 (2026-05-27)

- **`gtrack_create` can now build a 2D track from a 2D track expression.** `gtrack_create("t", desc, "rects_track + 10")` (and with a 2D-intervals `iterator`) evaluates the expression over the source track's rectangles and writes a 2D RECTS/POINTS track, matching R's `gtrack.create` on a 2D expression. Previously the 1D scanner could not iterate a rectangles track and no usable track was produced.
- **`giterator_intervals` now accepts a cartesian-grid iterator.** `giterator_intervals(expr, scope, iterator=giterator_cartesian_grid(..., stream=True), band=...)` enumerates the 2D grid cells over the scope, matching R's `giterator.intervals(expr, scope, iterator=cartesian_grid)`. The cells are built with grid-point (center) de-duplication and adjacent-center midpoint clipping, intersected with the 2D scope, and filtered by the optional diagonal `band`. A 2D-track name or `None` (the whole 2D genome) is accepted as the scope.
- **Single-strand spatial PWM scores no longer double-count the reverse strand.** For a non-bidirectional PWM virtual track (`bidirect=False`) with spatial weighting (`spat_factor`/`spat_bin`), the spatial sliding-window optimization scored both strands when no strand was explicitly selected, inflating `pwm`/`pwm.max` energies (only at the first interval of each scan segment). It now scores a single strand, matching R. Bidirectional and non-spatial scoring were unaffected.
- **`global.percentile.min` / `global.percentile.max` virtual tracks now match R exactly.** They map each per-bin statistic through the source track's precomputed `vars/pv.percentiles` binned quantile table (the same file R uses) instead of an exact empirical CDF, so the returned percentile is bit-for-bit identical to R for R-created tracks. Tracks without that file (e.g. pymisha-created) fall back to the empirical CDF as before.
- **`gintervals_neighbors` now signs the distance by the target's strand.** When the second (target) interval set has a `strand` column, the reported distance is negative for upstream neighbors and positive for downstream ones (as in R); previously the target's strand was ignored and every distance was unsigned (positive), so a signed distance window such as `mindist=-10000, maxdist=-2000` matched nothing and returned `None`. Target sets without a `strand` column are unchanged (unsigned distance).
- **Values landing exactly on a bin break are now assigned to the lower bin.** Binning is right-closed `(breaks[i], breaks[i+1]]` as in R, so a value equal to a break belongs to the bin ending at it, not the one starting at it. Previously such values went one bin too high. This was invisible for continuous track data but mis-binned integer values (e.g. `gcis_decay` distances against multiple-of-1000 breaks), and also affected `gbins_summary`/`gbins_quantiles`/`gdist` over virtual tracks.

## v0.5.0 (2026-05-26)

- **A value-based virtual track with no explicit iterator now uses its source track's native iterator.** `gextract("vt", intervals)` for a vtrack over a dense track previously evaluated one value over each whole input interval; it now iterates the source track's native bins (applying any `gvtrack_iterator` shifts), matching R.
- **`gintervals_summary` and `gintervals_quantiles` now return one row per scope interval when the iterator is a track or interval-set.** Previously, passing a track/interval-set name (or a DataFrame) as the `iterator` produced one row per (iterator-bin ∩ scope) piece and silently dropped scope intervals that contained no bin. They now emit exactly one row per input scope interval - empty intervals get `Total intervals = 0` and `NaN` statistics - matching R. The per-interval standard deviation also uses R's one-pass formula for exact parity.
- **`gintervals_diff` now canonicalizes its inputs first.** When either operand contained overlapping intervals (e.g. an `rbind`/`concat` of two screen results), the difference double-counted the overlaps and returned too much genomic space. Both operands are now sorted and overlap-unified before the difference, matching R.
- **`giterator_intervals` gains `band` and `intervals_set_out` arguments.** A diagonal `band=(d1, d2)` now restricts a 2D iterator to rectangles whose offset from the diagonal falls within the band (as in `gextract`), and `intervals_set_out="name"` saves the resulting iterator intervals as a named set (returning `None`), matching R's `giterator.intervals(..., band=, intervals.set.out=)`.
- **`distance.center` virtual tracks no longer return `NaN` for some bins whose center lies inside a source interval.** When several source intervals began within a single iterator bin, the search inspected only the first one and could miss the interval actually containing the bin center, returning `NaN` instead of the true distance. It now locates the containing interval by the center coordinate, matching R misha.
- **Sparse-track `stddev` is now numerically stable.** Virtual tracks and extractions using `func="stddev"` over a sparse track previously used a one-pass formula that produced a tiny nonzero value (e.g. `1e-4`) for a bin of identical large-magnitude values, where the true standard deviation is `0`. They now use the Welford online algorithm (matching R misha and the dense-track path), returning exactly `0` for constant bins.
- **`gvtrack_create` with an intervals-set source now defaults to `func="distance"`.** When `func` is omitted and the source is an intervals set (a DataFrame with no value column, or an intervals-set name), the virtual track now measures distance to the nearest interval, matching R. Previously it defaulted to `"avg"` and raised "DataFrame source must include one value column". Track and value-bearing sources still default to `"avg"`.

## v0.4.0 (2026-05-26)

- **Track expressions now follow R operator precedence for `&` and `|`.** Expressions such as `gscreen("track > 0.1 & track < 0.3")` previously raised a bitwise-operator error because `&`/`|` bound tighter than the comparisons. They now bind looser, as in R, so `a > x & b < y` means `(a > x) & (b < y)` (and `&` binds tighter than `|`). Affects `gscreen`, `gextract`, `gsummary`, `gdist`, `gquantiles`, `gpartition` and any other track-expression evaluation.
- **Indexed sparse tracks no longer read back empty.** `gextract`, `gsummary` and value-based virtual tracks returned no data (and `gsummary` reported 0 intervals) for sparse tracks stored in the indexed format; dense tracks were unaffected. They now read correctly.
- **The iterator and scope may be a track or interval-set name.** `gextract(expr, intervals, iterator="some.track")` iterates over that track's bins (dense) or intervals (sparse); a track or interval-set name passed as `intervals` uses its intervals/rectangles as the scope; `giterator_intervals` infers the grid from a sparse track. Previously only a numeric bin size or an explicit intervals DataFrame was accepted.
- **Bare 2D expressions no longer require explicit intervals.** `gscreen("rects_track > 10")`, `gsummary("rects_track")` and similar now default to the whole 2D genome (as in R) instead of raising "rectangles not yet supported".
- **`gintervals` / `gintervals_2d` recycle shorter argument vectors.** `gintervals([1, 2], starts, ends)` with longer `starts`/`ends` now repeats the chromosome list to match (as in R), instead of raising "chroms, starts, and ends must have the same length". Lengths must still be multiples.
- **`gintervals_chrom_sizes` now returns interval counts per chromosome.** It returns `chrom`/`size` for 1D intervals and `chrom1`/`chrom2`/`size` for 2D (the number of intervals on each chromosome or chromosome pair), matching R. Previously it returned only the unique chromosome names with no counts. It also accepts an interval-set or track name directly.
- **`global.percentile` virtual tracks no longer read back empty on indexed databases.** `gvtrack.create(..., func="global.percentile" / "global.percentile.min" / "global.percentile.max")` returned all-`NaN` for source tracks stored in the indexed format; these functions use a read path whose per-chromosome-file gate skipped indexed tracks (which keep their data in `track.dat`). They now read correctly. Per-chromosome databases were unaffected.
- **`gtrack_array_extract` no longer returns an empty result for array tracks stored in the indexed format.** The array reader only knew the legacy per-chromosome files, so on an indexed database it found no data and returned zero rows (column names still read correctly). It now also reads each chromosome's block from `track.dat`/`track.idx`. Per-chromosome databases were unaffected.

## v0.3.0 (2026-05-25)

- **Fixed a correctness bug in coarsening-iterator extraction.** When a numeric `iterator` larger than a dense track's native bin size was used, `gextract`, `gsummary`, `gquantiles`, `gbins_summary` and `gbins_quantiles` sampled the value at each output bin's midpoint instead of averaging the native bins it covers, returning wrong values. They now average, matching R misha. Extraction with the default (native) iterator was unaffected.
- **Mixed dense and sparse tracks in one expression are now supported.** Expressions such as `gextract("dense_track + sparse_track", intervals, iterator=50)` work with an explicit iterator, and (as in R) raise when no iterator can be inferred. Previously any dense+sparse mix raised "Mixed track types in expression are not supported".
- `gintervals_canonic`, `gintervals_intersect`, `gintervals_union` and `gintervals_diff` now reject intervals with `start >= end` or `start < 0` instead of silently dropping zero-width intervals or passing inverted intervals through unchanged.
- `gintervals_neighbors(..., na_if_notfound=True)` returns `NaN` for the start/end coordinates of rows with no neighbor, matching R (previously a `-1` sentinel).
- Fixed two small reference leaks (result-dict float objects in `gtrack_import_mappedseq` and the strands-autocorrelation routine).
- `gsummary` and `gintervals_summary` no longer return `NaN` for the standard deviation of near-constant, large-magnitude input; the tiny negative variance produced by catastrophic cancellation is clamped to 0 (matching R misha 5.7.4).
- `gsynth_random` now validates `nuc_probs`: a missing, extra, or duplicated nucleotide name is rejected with a clear error instead of being silently mishandled.

## v0.2.4 (2026-05-25)

- `gtrack_import()` gains a `func` argument selecting the per-bin reduction when importing with a `binsize` (Dense track): one of `"weighted.mean"` (default), `"weighted.sum"`, `"max"`, `"min"`, `"median"`, `"count"`, `"coverage"`. For example `gtrack_import("pileup", desc, "reads.bed", binsize=20, func="coverage")` builds a ChIP-style pileup track in one call. Works for every input format (BED/WIG/bedGraph/BigWig/tab). Passing a non-default `func` without a `binsize` raises an error.

## v0.2.3 (2026-05-21)

- **CI green again on main**. 15 mypy errors in `pymisha/liftover.py` were silently introduced during the G1 liftover C++ port (v0.1.87-v0.1.94) and only surfaced once dev shipped to main as v0.2.0. All fixed: `# type: ignore[no-any-return]` on the two C++-entry returns (`pm_parse_chain_file`, `pm_chain_intervals_resolve`), explicit `float()` / `int()` conversions on the aggregate reducers, and an inner-loop variable rename (`m` -> `mc`) that was shadowing the outer median-index `m`.
- **Conda package builds again**. `conda-recipe/meta.yaml` now lists `zlib` in `host` and `run` requirements (broken since v0.2.0 added zlib for SAM gzip support).

## v0.2.2 (2026-05-21)

- Internal: BAM auto-detect for `gtrack_import_mappedseq` moved from the Python wrapper into the C++ entry. `samtools view` is now spawned via `popen()` inside `pm_import_mappedseq`; the Python side no longer manages a subprocess or dups file descriptors. User-visible behavior is unchanged. This makes the architecture symmetric with the upcoming R misha port (R can't easily share fds with C, but both languages can let C drive `popen`).
- The C++ side surfaces a clear `pymisha.error` when `samtools` is missing (exit code 127) or when `samtools view` exits non-zero. The exception type changed from `RuntimeError` to `pymisha.error` - both are catchable as `Exception`.

## v0.2.1 (2026-05-21)

- `gtrack_import_mappedseq` now accepts BAM files directly: bgzip magic bytes (`1f 8b 08 04`) are auto-detected and the file is streamed through `samtools view` into the existing C++ FSM. Requires `samtools` on PATH; a clear `RuntimeError` is raised otherwise. The legacy default `cols_order=(9, 11, 13, 14)` is silently switched to SAM mode (`None`) for BAM inputs since `samtools view` always emits SAM-format payload.
- New stdin / fd source in the C++ FSM: `file="-"` reads from stdin and `file="fd:N"` reads from an arbitrary file descriptor. Lets users compose pipelines such as `samtools view -q 30 reads.bam | python -c "pm.gtrack_import_mappedseq(...)"` or pre-filter via `samtools markdup` / region restriction.

## v0.2.0 (2026-05-21)

Bundle release covering v0.1.75 through v0.1.95. Major themes:

- **Liftover ported to C++ end-to-end** (G1, v0.1.87-v0.1.94). `_aggregate_overlapping`, chain-file parser, source-track reader (1D dense / sparse / indexed + 2D RECTS / POINTS), overlap-policy resolution, `_map_intervals`, the `gtrack_liftover` orchestrator, and the dispatcher all run in C++ with R-parity semantics. ARRAYS source tracks still wait on G3. Env-var fallbacks: `PYMISHA_FORCE_PY_AGGREGATE_OVERLAPPING`, `_PARSE_CHAIN_FILE`, `_READ_SOURCE_TRACK`, `_CHAIN_INTERVALS_RESOLVE`, `_MAP_INTERVALS`, `_LIFTOVER_TRACK`.
- **SAM import ported to C++** (G2, v0.1.95). `pm_import_mappedseq` per-byte FSM + direct dense / sparse writers. 3-5x on 100k synthetic SAM. R-parity: exact chrom-name match, tab-only split. Gzip auto-detect retained. `PYMISHA_FORCE_PY_IMPORT_MAPPEDSEQ=1` keeps the Python path.
- **2D scanner + virtual-track R-parity** (v0.1.75-v0.1.85). FixedRect, TrackRects, CartesianGrid iterators. Opt-in scanner routing for the intervals iterator. Reducing 2D vtracks, scanner-side `exists` / `size` / `first` / `last` / `sample` object functions. ARRAYS branch in the C++ scanner + `gvtrack_array_slice`. 2D vtrack shifts through the scanner. Multi-track 2D compound expressions (Spec C).
- **LLM agent guides** (`agent-guides/`) ported from the R misha guides. Excluded from the sdist; designed for raw-github-URL fetch by downstream agents.
- **Misc**: `gtrack_create / _modify / _smooth` now resolve vtracks in expressions (v0.1.84); various R-parity corrections for 2D vtracks (`exists` / `size` NaN handling, v0.1.81); CI green on main (mypy + test isolation, v0.1.86).

R parity is the spec wherever the prior Python implementation diverged. See individual v0.1.x entries below for per-release details.

## v0.1.95 (2026-05-21)

- `gtrack_import_mappedseq` ported to C++ (`pm_import_mappedseq`): per-byte
  FSM SAM/tab parser + direct dense / sparse track writers. Dense speedup
  3.34x and sparse speedup 5.41x on a 100k-read synthetic SAM (measured
  vs. the prior pure-Python implementation). R-parity: chromosome names
  must match the DB exactly (no normalization), tab is the only field
  separator. Gzip auto-detect via the magic bytes is retained.
  `PYMISHA_FORCE_PY_IMPORT_MAPPEDSEQ=1` selects the Python fallback.

## v0.1.94 (2026-05-21)

- `gtrack_liftover` now supports 2D source tracks (RECTS and POINTS) end-to-end in C++ via the new `pm_liftover_track_2d` entry point. The dispatcher auto-detects 2D sources by quadtree signature and routes them through the dedicated 2D path. No aggregation is performed on the 2D side, matching R behavior. ARRAYS source tracks are still out of scope.

## v0.1.93 (2026-05-21)

- `gtrack_liftover` now preserves source track type: dense (FIXED_BIN) source produces a dense target track; sparse source produces sparse. Previously always produced sparse. This is a breaking change for code relying on the always-sparse output; aggregation semantics now match R for both paths.
- `gtrack_liftover` runs end-to-end in C++ via the new `pm_liftover_track` entry point (~3.56x faster on a 1M-bin + 10k-chain workload). Set `PYMISHA_FORCE_PY_LIFTOVER_TRACK=1` to fall back to the pure-Python path.

## v0.1.92 (2026-05-21)

- `gintervals_liftover`: ~1.7x end-to-end speedup on 100k src x 100k chain.
- `best_cluster_*` policies now union by `chain_id` AND source overlap,
  matching R behavior. Fixes a divergence where multi-block chains were
  incorrectly split into multiple clusters.
- Set `PYMISHA_FORCE_PY_MAP_INTERVALS=1` to fall back to the pure-Python
  liftover path.

## v0.1.91 (2026-05-20)

### Fixes (R-parity)
- `gintervals_load_chain` now matches R `misha` behavior on two edge cases that v0.1.90 (and earlier) handled differently:
  - `src_overlap_policy="discard"` uses a pair-only scan after sort by source coordinates (matching R `rdbinterval.cpp` `handle_src_overlaps`). Previously this was a whole-cluster discard that also dropped non-overlapping intervals nested inside a wider overlap. A nested interval separated by a gap from the prior overlap pair is now kept.
  - `tgt_overlap_policy="auto_score"`/`"auto_first"`/`"auto_longer"`/`"agg"` no longer collapse the split pieces of a negative-strand chain back into a single row via `min(startsrc)` / `max(endsrc)`. The merge step now requires `prev.endsrc == slice.startsrc` (matching R `append_slice`), so negative-strand chains that were split by an overlapping target chain stay as N separate rows with their reversed source coordinates intact.

## v0.1.90 (2026-05-20)

### Performance
- Chain overlap-policy resolution ported to C++ (~22x faster on a 100k-row synthetic chain under `auto_score`). `gintervals_load_chain` picks up the speedup automatically for all `src_overlap_policy` / `tgt_overlap_policy` combinations. Set `PYMISHA_FORCE_PY_CHAIN_INTERVALS_RESOLVE=1` (or pass `_force_pure_python=True`) to fall back to the pure-Python implementation.

### Fixes
- C++ tgt-overlap sweep now skips zero-length intervals (matching the Python `np.unique`/coverage path) instead of emitting a phantom slice spanning to the next event.

## v0.1.89 (2026-05-20)

### Performance
- `gtrack.liftover` source-track reader (`_read_source_track`) ported to C++. Per-chrom dense, per-chrom sparse (32-bit + 64-bit record layouts), and indexed `track.idx`/`track.dat` formats all decode directly into numpy arrays. ~6x speedup on a 1M-bin synthetic dense track. Set `PYMISHA_FORCE_PY_READ_SOURCE_TRACK=1` (or pass `_force_pure_python=True`) to fall back to the pure-Python reader.

### Fixes
- Indexed source tracks with sibling subdirectories (e.g. the `vars/` directory created by `gtrack.convert_to_indexed`) were silently being read as empty sparse tracks. Subdirectories are now filtered out of the per-chrom file list, so the indexed branch runs as intended.

## v0.1.88 (2026-05-20)

### Performance
- `gintervals_load_chain` is ~5x faster on large chain files. Set `PYMISHA_FORCE_PY_CHAIN_PARSER=1` to fall back to the pure-Python parser.

## v0.1.87 (2026-05-20)

### Performance
- `gtrack.liftover` overlap aggregation ported to C++. The per-chrom sweep-line in `_aggregate_overlapping` now runs through `_pymisha.pm_liftover_aggregate`. Pure-Python fallback retained for custom aggregator callables.

### Fixes
- `_aggregate_overlapping` now iterates the active set in row order (was hash order, non-deterministic by value). Affects `first`/`last`/`nth` aggregators.

## v0.1.86 (2026-05-20)

### Fixes
- **CI green.** Mypy now passes (`pymisha/extract.py` policy-dict and CartesianGrid resolver were inferred as `dict[str, str]` and `object`; both annotated explicitly. `pymisha/vtracks.py::gvtrack_array_slice` slice-list narrowing was tightened). The `test_computed_tracks` module fixture re-inits the canonical test db before writing the COMPUTED stub so the on-disk file matches the active db pointer regardless of which prior test last called `gdb_init_examples()`. No runtime behavior change.

## v0.1.85 (2026-05-20)

### Features
- **Multi-track 2D compound expressions (R parity).** `gextract("v_a + v_b", ...)`, `gextract("track_a - track_b", ...)`, and any compound 2D expression mixing bare 2D tracks and reducing vtracks now route through the C++ scanner. Each symbol is computed once per rectangle, then the compound expression is evaluated over the per-symbol arrays. Works with `iterator=(N, M)`, `iterator="<2D track>"`, `iterator=CartesianGridSpec(...)`, and the opt-in `PYMISHA_USE_SCANNER_FOR_INTERVALS=1` intervals-iterator path. Previously raised `NotImplementedError` or silently fell through.

## v0.1.84 (2026-05-20)

### Fixes
- **`gtrack_create`, `gtrack_modify`, `gtrack_smooth` now resolve virtual tracks in their `expr` argument.** Previously these handed the raw expression string to the C++ engine without forwarding the Python-side vtrack registry, so any expression referencing a `gvtrack_create`-registered name failed with `name '<vtrack>' is not defined`. The canonical R misha pattern `gvtrack.create(...) ; gtrack.create("smoothed", ..., expr="log2(vt_sum + 1)", iterator=20)` now works in pymisha.

## v0.1.83 (2026-05-20)

### Features
- **2D vtrack shifts now work through all scanner paths (R parity).** `gvtrack_iterator_2d(name, sshift1=, eshift1=, sshift2=, eshift2=)` shifts are now applied per-var when querying the underlying 2D track, for `gextract` calls using `iterator=(N, M)`, `iterator=track_name`, or `iterator=CartesianGridSpec(...)`. Previously any vtrack with non-zero shifts fell back to the slow legacy path or raised `NotImplementedError` with FixedRect/CartesianGrid iterators.

### Limitations
- `global.percentile` is not routed through the scanner (deferred - requires a two-pass population accumulation). It continues to work via the legacy path for plain `gextract` calls, but raises `NotImplementedError` with FixedRect/CartesianGrid iterators.

## v0.1.82 (2026-05-20)

### Features
- **`gvtrack_array_slice(vtrack, slice, func)` - R-aligned API for `gvtrack.array.slice`.** Mutates an existing vtrack (created via `gvtrack_create(name, src=array_track)`) rather than creating one. Matches R's two-step pattern: `gvtrack_create` then `gvtrack_array_slice`. Supports all R functions: `avg`, `min`, `max`, `sum`, `stddev`. `gextract("vtrack_name", intervals=...)` on such a vtrack returns one scalar per iterator interval.
- **Array-slice vtracks work in `gextract` without an explicit iterator.** When all expressions are array-slice vtracks and no physical track is present, the query intervals serve as the iterator (one row per input interval).

### Limitations
- Bare `gextract("array_track", ...)` (without a vtrack) still raises, pointing to `gtrack_array_extract`. Use `gvtrack_array_slice` to aggregate first.
- `quantile` func not supported (requires a different data path); deferred.

## v0.1.81 (2026-05-20)

### Fixes
- **`exists` and `size` 2D vtracks now return 0 (not NaN) for chrom pairs with no track data.** R parity. Affects `gextract(vtrack, intervals=scope, iterator=...)` where the iterator emits cells on pairs the track does not cover.

## v0.1.80 (2026-05-20)

### Features
- **Scanner supports object-level reducer funcs (R parity).** `PMTrackExpression2DVars` now handles `exists`, `size`, `first`, `last`, `sample` for use with 2D iterators. `gextract(vtrack_name, intervals=scope, iterator=(N,M))` (or CartesianGrid iterator) now works when the vtrack has any of these five object-level funcs. Closes the remaining R-parity gap from v0.1.79 for reducing 2D vtracks + 2D iterators.

### Limitations
- `global.percentile` not yet supported through the scanner path (deferred - requires a precomputed population).
- 2D vtracks with shifts still raise (deferred).

## v0.1.79 (2026-05-20)

### Features
- **Reducing 2D vtracks now supported with 2D iterators (R parity).** `gextract(vtrack_name, intervals=scope, iterator=(N,M))` (or `iterator="<2D track>"` or `iterator=CartesianGridSpec(...)`) now computes one aggregated value per emitted cell when the vtrack has a 2D reducer func (`area`, `avg`, `min`, `max`, `weighted.sum`). Previously raised `NotImplementedError` or fell through to the wrong path. Closes 8 xfail-strict R-parity gaps from v0.1.75-v0.1.77.

### Limitations
- Vtracks with 2D shifts (`sshift1`/`sshift2`) still raise - deferred.
- Multi-vtrack compound expressions still raise - deferred.
- `exists`, `size`, `first`, `last`, `sample`, `global.percentile` funcs still raise - C++ scanner does not support object-level funcs; deferred.

## v0.1.78 (2026-05-20)

### Features
- **Intervals iterator via scanner (opt-in).** `PYMISHA_USE_SCANNER_FOR_INTERVALS=1` routes the implicit intervals-iterator case (`gextract(track, intervals=scope_df)`) through the new C++ scanner path. The scanner returns one row per scope interval (per-rect aggregation via the var's func, e.g. `avg`). This complements the existing default path which returns one row per (scope_rect, track_object) intersection (per-object enumeration). The two paths solve different problems; both remain available.
- Bench (testdb, 10 scope rects on chr1 x chr1): scanner path ~4.9 ms (10 rows, aggregated); existing per-object enumeration path ~7.3 ms (7 rows, per-object). Different output shapes; the numbers are informational only.

### Internal
- New `IntervalsPolicy` dataclass + parser support in `pymisha/_iterator_policy.py`.
- `pm_extract_2d_scanner` accepts `kind="intervals"`.
- The bypass paths `pm_extract_2d` and `pm_extract_2d_objects` are intentionally retained as the default - they provide per-object enumeration semantics that the scanner aggregation cannot directly replace.
- Multitask regression guard added: `test_intervals_via_scanner_multitask_equivalence` confirms scanner result is identical under single-process and multi-process CONFIG.

### Limitations
- Same as v0.1.77.
- `PYMISHA_USE_SCANNER_FOR_INTERVALS=1` only affects the default no-iterator case for bare physical tracks. vtracks and explicit-DataFrame iterators continue to use the legacy path.
- Scanner is single-process; multitasking deferred.

## v0.1.77 (2026-05-20)

### Features
- **CartesianGrid 2D iterator (`giterator_cartesian_grid(..., stream=True)` + `gextract(iterator=spec)`).** New C++ streaming iterator generates the cartesian product of 1D windows around two sets of interval centers. Optional `band_idx` filtering keeps only (center-i, center-j) pairs within a specified index-delta range. Bench (testdb rects_track, 5 centers, 3 windows/axis, 225 cells, chr1 x chr1): ~5.5 ms pymisha vs ~8.0 ms R misha 5.7.2 (1.45x faster).

### Internal
- `giterator_cartesian_grid` accepts a new `stream=True` kwarg that returns a `CartesianGridSpec` instead of a materialized DataFrame. The materialize path (`stream=False`) remains the default for backward compatibility. Stream path produces one row per cell (avg aggregation); materialize path produces one row per (cell, track-object) intersection.
- `bench_2d_iterators.py` extended with Workload D (CartesianGrid) including an R misha comparison.

### Limitations
- Same as v0.1.76 (vtrack + iterator policies, multitasking, memory materialization deferred).
- Reducing-vtrack regression-guard xfail remains.

## v0.1.76 (2026-05-20)

### Features
- **TrackRects 2D iterator (`gextract(..., iterator="<2D track name>")`).** New C++ streaming iterator yields the rects from a 2D rects/points track that intersect the user's 2D scope. Bench (testdb rects_track, chr1 x chr1 scope, 76 rows): 6.3 ms pymisha vs 8.0 ms R misha 5.7.2 (1.27x faster).

### Fixes
- **`gextract` with `iterator=<1D track>` or `iterator=<unknown track>`** now raises a clear `ValueError`. Previously the argument was silently ignored.

### Internal
- Iterator constructor contract: 2D iterators no longer prime in the constructor; callers must call `begin()` explicitly. Affects FixedRect (v0.1.75-shipped) and the new TrackRects. Externally visible only via the test bindings.

### Limitations
- Same as v0.1.75 (vtrack + iterator policies, multitasking, memory materialization deferred).
- Reducing 2D vtracks (e.g. `func="avg"`) with `iterator=<2D track>` still routes through the legacy one-row-per-scope path - gap documented with xfail-strict regression test.

## v0.1.75 (2026-05-20)

### Features
- **FixedRect 2D iterator (`gextract(..., iterator=(N1, N2))`).** New C++ streaming iterator subdivides each 2D scope rect into an `N1 x N2` grid, yielding cells in row-major order with diagonal-band shrinking. Replaces the Python materialize-then-iterate path for this case. Bench (testdb, 100-bin scope): ~5.5 ms in pymisha vs ~106 ms in R misha (~19x speedup). First step of Group K parity.

### Limitations
- `iterator=(N, M)` with virtual tracks raises `NotImplementedError` until vtrack support lands in a later release. Use a bare physical 2D track name.
- The FixedRect path runs single-process. Multitask integration is deferred to a later release.
- Large grids (N1 × N2 cells across many chrom pairs) materialize the full rect set in memory before aggregation; for genome-wide Hi-C resolution grids this can exceed available RAM. Streaming aggregation is planned for a later release.

## v0.1.74 (2026-05-19)

### Fixes
- **R factor decode in legacy `.interv` files.** A factor `chrom` column was decoded as bare 1-based integer codes (`"1"`..`"22"`) instead of the level labels (`"chr1"`..`"chrY"`), producing misleading `Chromosome "20" does not exist` errors on databases with fewer chromosomes than factor levels. Factors now decode to `pandas.Categorical`, including ordered factors and NA codes.
- **R `NA_LOGICAL` and `NA_integer_` preserved.** Atomic logical NAs no longer silently become `True`; integer NAs no longer surface as the `-INT_MAX` sentinel. Vectors with NAs decode to `pandas.arrays.BooleanArray` / `IntegerArray`; NA-free vectors keep the existing `bool` / `int32` ndarray return type.

### Internal
- Remove unused `_write_factor_column`; the writer dispatch flattens Categorical to character on disk (unchanged).

## v0.1.73 (2026-05-18)

### Fixes
- **`gdb_install_intervals` resolves assembly_name from the FTP listing when the NCBI Datasets `/dataset_report` is empty or suppressed.** Previously, accessions whose Datasets API record was suppressed (e.g. `GCF_000001635.26` GRCm38.p6, replaced by GRCm39 in the active index) left `assembly_name` empty and the GFF was silently skipped even though the FTP directory still hosted `<acc>_<asm>_genomic.gff.gz`. Now falls back to parsing the parent FTP listing for the assembly subdirectory. Ports R commit `d6cd6047`.

### Internal
- Regression tests added for: cache invalidation on `gtrack_rm` + `gtrack_create_*` and `gintervals_rm` + `gintervals_save` on indexed DBs (R commit `4c3803b0`); `min_coverage` gate position in chrom-alias resolution (R commit `537bfe29`). Both pass on current pymisha; tests guard against drift.

## v0.1.72 (2026-05-18)

### Features
- **`gintervals_to_mat` / `gintervals_from_mat`.** Pivot an intervals + values DataFrame into a matrix-shaped DataFrame indexed by intervals (3-level MultiIndex of `chrom/start/end`, or 4-level when `id_col` is given). Inverse via `gintervals_from_mat`. Pandas-native `iloc` slicing and `pd.concat` preserve the intervals correspondence. Ports R PR #120.

### Fixes
- **mypy CI:** narrow the type of `df` after `_apply_intervals_join` in `_apply_extract_output` so the post-processing block type-checks cleanly. No behavior change.

## v0.1.71 (2026-05-18)

### Features
- **`gextract` gains `intervals_join` argument.** Replaces the `misha.ext::gextract.left_join` workflow with a single built-in call. Modes: `"id"` (default; appends `intervalID`), `"intervals"` (drops `intervalID`, attaches every column of the input intervals DataFrame to each output row, suffixing conflicting names with `"1"`), `"none"` (drops `intervalID`, attaches nothing). Supported attach dtypes: numeric, bool, string, category. `file=` and `intervals_set_out=` are rejected with `intervals_join="intervals"`. Ports R PR #124.

## v0.1.70 (2026-05-15)

### Performance
- **2D object-level vtrack functions are ~5x faster.** The `exists`, `size`, `first`, `last`, and `sample` reductions over a 2D RECTS/POINTS track route through the new `pm_extract_2d_objects` C++ binding instead of the per-interval Python loop. Synthetic 10M-rect track, 100k queries, warm cache: 6.8 s -> 1.26 s.
- Vectorized chromid name lookups in `_gextract_2d_single` (matters at multi-million-row outputs).

## v0.1.69 (2026-05-15)

### Performance
- **`gquantiles` / `gsummary` / `gscreen` / `gpartition` 20-30x faster on 100k-1M interval inputs.** Multitasking no longer fires for sparse-track workloads where fork + IPC overhead exceeds the serial scan. Phylo447 / 100k 500-bp intervals: gquantiles 190 -> 7 ms, gsummary 188 -> 7 ms, gscreen 188 -> 8 ms, gpartition 186 -> 6 ms.
- **`gextract` 20-90x faster on small-to-medium workloads.** Phylo447 / 100k 500-bp intervals: 491 -> 7 ms (single track), 634 -> 7 ms (3 tracks).
- **Child-process wakeup polling reduced from 100 ms to 1 ms** in all multitask call sites.
- **`gintervals_neighbors`** does a single pass over the sorted target set per chrom run instead of rescanning it on every query-chrom transition.
- **`gseq_extract`** drops a redundant per-interval `std::string` copy.
- **`gpartition`** reuses the chrom `PyUnicode` across same-chrom output runs (matches the v0.1.64 `intervals_to_py` pattern).

### Configuration
- **`pm.CONFIG["min_scope4process"]`** (default `1_000_000_000` bp): minimum scope per worker required to enable multitasking. Set to `0` to fork unconditionally.
- **`pm.CONFIG["min_intervs4process"]`** (default `250_000`): minimum total intervals required before any fork.

## v0.1.68 (2026-05-15)

### Performance
- **`gextract` on raw 2D RECTS/POINTS tracks is ~2x faster.** Replaces the per-interval Python loop in `_gextract_2d_single` with a native C++ object-enumeration path (`pm_extract_2d`). Synthetic 3M-rect track, 100k queries, 2.4M output rows: 6.18 s -> 2.61 s (2.37x). Vtrack-aggregated paths (`avg` / `area` / `weighted.sum` / `min` / `max`) and object-level vtracks are unchanged in this release.

## v0.1.67 (2026-05-15)

### Fixes
- **mypy CI:** annotate the `pm.CONFIG["track_create_parallel_writers"]` cast in `_apply_create_parallel_writers_from_config` (CONFIG values are typed as `object`). No behavior change.

## v0.1.66 (2026-05-15)

### Configuration
- **`pm.CONFIG["track_create_parallel_writers"]`** controls how many threads `gtrack_create_sparse` uses for empty per-chrom signature file dispatch on non-indexed DBs. Default 4. Set to 1 to force sequential, higher to push parallelism. `multitasking=False` also forces 1 worker. Was hardcoded to 4 in v0.1.65.

## v0.1.65 (2026-05-15)

### Performance
- **`gintervals_intersect` / `union` / `diff` / `canonic` 1.4-1.9x faster on million-row inputs.** Hg38, 1M-row 1D ops: intersect 522 -> 331 ms, union 391 -> 212 ms, diff 447 -> 260 ms, canonic 241 -> 145 ms.
- **`gtrack_create_sparse` ~1.5x faster on million-row inputs.** Hg38 (non-indexed, 455 chroms): 1.88 s -> 1.24 s. Indexed DBs (Phylo447, 194 chroms): 599 -> 511 ms.
- **`gtrack_create_dense` -215 ms per call** on databases with thousands of tracks.
- **`gextract` with `iter=intvar` ~1.4x faster on dense tracks.** Hg38, 5 Mb / 200-bp bins: 30.3 -> 21.5 ms.

## v0.1.64 (2026-05-15)

### Fixes
- **mypy CI:** expression helpers (`_parse_expr_vars`, `_validate_expr_security`, and friends) now accept `collections.abc.Set[str]` for `track_names` / `vtrack_names`, so the cached `frozenset` returned by the v0.1.63 `pm_track_names` cache type-checks at every call site. No behavior change.

## v0.1.63 (2026-05-15)

### Performance
- **`gintervals_ls()` is now O(1) on warm databases (was O(N_files)).** PMDb caches interval-set names alongside tracks during the existing `gdb_init` scan; the old Python `Path.rglob("*.interv*")` walked every per-chrom file under `tracks/`. On hg38 (15k tracks, 20 interval sets): ~38 s -> ~0.04 ms. `gintervals_save` / `gintervals_rm` incrementally register / unregister names without paying a full `pm_dbreload` rescan.
- **`gextract` / `gsummary` / `gscreen` / `gdist` / `glookup` with `iterator=intervals` is 100-1000x faster on million-row inputs.** Vectorized the per-chromosome two-pointer sweep that intersects a scope DataFrame with an iterator DataFrame; the old O(K*J) Python loop ate ~95% of total time on real workloads (hg38 phyloP447, 10k 500-bp intervals: 9.4 s -> 77 ms).
- **`gintervals_save` is ~50x faster on million-row data frames.** Replaced `pyreadr.write_rds()` with a native R-serialize XDR writer (`pymisha._r_serialize.write_dataframe`); the writer streams numeric/string columns to disk in bulk `numpy.tobytes()` ops instead of round-tripping through the librdata C++ binding row by row (1M rows, 24 unique chroms: 16.8 s -> 0.34 s).
- **`gintervals_load` is ~2x faster on million-row interval sets.** The R-serialize reader's STRSXP path now inlines CHARSXP parsing instead of recursing through `_read_item` for every string (1M rows: 1.0 s -> 0.55 s).
- **`gextract` / `gsummary` / `gscreen` tight loops are 5-8x faster.** Cached `_check_computed_tracks` (per-(exprs, vtracks) and per-track results) plus a Python-side cache for `pm_track_names()` shave ~12 ms of fixed Python overhead off every call. Caches are cleared on `gdb_init` / `gdb_reload` / `gdb_unload`; a `_pymisha.pm_dbreload` monkey-patch keeps the cache in sync even for callers that hit the C extension directly. Hg38, 1000 intervals, tight `iter=intervals` loop: ~77 ms -> ~10 ms per call.

### Internal
- `_intervals_to_cpp` now constructs the pymisha-internal list-of-arrays format directly, skipping a `DataFrame.copy()` + per-column `iloc` round-trip.
- New C++ API: `pm_interv_names`, `pm_interv_register`, `pm_interv_unregister`. New PMDb members: `m_interv_cache`, `interv_names()`, `register_interv()`, `unregister_interv()`.

## v0.1.62 (2026-05-15)

### Performance
- **WIG/BedGraph import is ~7x faster.** `gtrack_import` from plain (non-gzipped) WIG and BedGraph files now streams through a C++ parser (`pm_parse_wig_or_bedgraph`) instead of building Python lists line-by-line. Bench: 50 MB / 3M-row WIG variableStep parses in 0.7s vs 5.6s; 91 MB / 3M-row BedGraph in 0.9s vs 5.9s. Gzipped inputs still use the pure-Python streamer. Closes part of Group M.2 of the 2026-05-15 parity audit.

## v0.1.61 (2026-05-15)

### Fixes
- **Docs build:** removed a `../../dev/notes/` link from `docs/guides/parity.md` that broke `mkdocs --strict` on main (dev/ is excluded from the shipped tree).

## v0.1.60 (2026-05-15)

### Fixes
- **`_read_r_readonly_format`** now uses the native R-serialize reader (`pymisha._r_serialize`) instead of `pyreadr`. The runtime no longer needs `pyreadr` to load a database with R-written read-only-attribute files. `pyreadr` remains a soft dependency only for `gintervals_save` (RDS writer).

### Docs
- Refreshed `docs/guides/parity.md` to reflect Groups G/H/I/J shipped in v0.1.55-v0.1.59.

## v0.1.59 (2026-05-15)

### Features
- **`gtrack_array_create(track, description, intervals, values, colnames)`** writes a new array track from a DataFrame + 2-D matrix in memory. NaN cells are stored sparsely, matching R's array-track invariant. The on-disk format is byte-compatible with R misha - `.colnames` written by PyMisha is readable via `unserialize()` in R. Complements `gtrack_array_extract` / `gtrack_array_get_colnames` shipped in v0.1.57.

## v0.1.58 (2026-05-15)

### Fixes
- **CI mypy errors from v0.1.55-v0.1.57 are resolved.** mypy is clean across `pymisha/_r_serialize.py`, `pymisha/genome/registry.py`, `pymisha/intervals.py`, and `pymisha/tracks.py`. No runtime behaviour change.

### Improvements
- **Obsolete 2D track formats now produce an actionable error message** instead of "requires conversion". Lists the obsolete format name, points to R misha's `gtrack.convert` as the upgrade path, and notes that a PyMisha in-process converter is tracked under Group J of the 2026-05-15 parity audit. The legacy formats (`OLD_RECTS1`, `OLD_RECTS2`, `OLD_COMPUTED1`, `OLD_COMPUTED2`, `OLD_COMPUTED3`) have not been written by misha for years; the converter port is deferred.

## v0.1.57 (2026-05-15)

### Features
- **Array track read support.** Closes B1 of the 2026-05-15 parity audit. Three new public functions mirror R's `gtrack.array.*`:
  - `gtrack_array_get_colnames(track)` reads the column names from `<track>/.colnames` via the new R-serialize reader.
  - `gtrack_array_set_colnames(track, names)` writes the file in a format both R misha and pymisha can read.
  - `gtrack_array_extract(track, slice=, intervals=)` returns a DataFrame with one row per overlapping track interval and one column per requested array column (NaN where the track has no value at that index). `slice` accepts either column names or 0-based indices.
- **Improved `gextract` error message on array tracks.** Previously raised `Track type 'array' not yet supported`; now points the user at `gtrack_array_extract`. Full C++ scanner integration for array tracks is deferred to Group K.

## v0.1.56 (2026-05-15)

### Features
- **Native R-serialize reader (drops the Rscript hard dependency).** `pymisha._r_serialize.read()` decodes R's XDR (binary) format plus gzip-compressed RDS, with support for character / integer / numeric / logical vectors, NULL, raw bytes, named lists, data frames, and the common ALTREP encodings (`compact_intseq`, `compact_realseq`, `wrap_*`, `deferred_string`). Used by:
  - **`gintervals_load(legacy_bigset)`**: legacy `.meta` files no longer need `Rscript` at runtime - the previous `"Rscript is required to load legacy intervals metadata"` error is gone.
  - **`gtrack_var_get`**: variables written by R misha (XDR or gzipped XDR) are now readable from Python. The ASCII variants (`A\n`, `B\n`) are still rejected with a clear message pointing to `serialize(..., ascii=FALSE)` as the workaround.

## v0.1.55 (2026-05-15)

### Features
- **`gdb_list_genomes()` and `gdb_genome_info(name)`** are now public APIs (R parity for `gdb.list_genomes` / `gdb.genome_info`). They walk the registry chain (explicit arg -> `PYMISHA_GENOME_REGISTRY` -> `./misha.yaml` -> bundled `recipes.yaml`) and return a DataFrame / recipe dict.
- **`gintervals_neighbors(intervals_set_out=, warn_ignored_strand=, mindist1/maxdist1/mindist2/maxdist2=)`** now accept the same parameter surface as R `gintervals.neighbors`. The 2D-distance params are accepted as no-ops for 1D inputs (matching R); 2D inputs raise `NotImplementedError` (deferred to the 2D C++ scanner work).
- **`gintervals_mapply(enable_gapply_intervals=, band=)`** R parity. `enable_gapply_intervals=True` passes the current iterator interval as a `gapply_intervals` kwarg to `func` (PyMisha analogue of R's `GAPPLY.INTERVALS`).
- **`gcis_decay`** now accepts compound 2D expressions that reference exactly one 2D track (e.g., `"track + 0"`). Distance is computed from coordinates so the expression value is unused.

### Fixes
- **`gsynth_sample` / `gsynth_random` / `gsynth_replace_kmer` default `output_format` is now `"misha"`** to match R. `"seq"` remains accepted as a legacy alias. Unknown values now raise `ValueError` instead of silently falling back to `"fasta"`.
- **`gsynth_random` accepts an `iterator=1` parameter** for R API parity (no-op in PyMisha because sampling is per-position).
- **`gintervals_neighbors` no longer ignores `strand` columns silently** - emits a warning by default when `intervals1` has a `strand` column and `use_intervals1_strand=False`. The directional helpers (`_upstream`, `_downstream`) suppress the warning.

## v0.1.54 (2026-05-14)

### Fixes
- **`gsynth_sample` on 0D models with unaligned intervals no longer falls back to uniform-random output.** A signed-int64 overflow when adding `iter_size = INT64_MAX` (the no-constraint sentinel for 0D models) to a positive bin start position made the bin-bounds check fail, returning `bin_idx = -1` and falling through to uniform-random base selection. `gsynth_forbid_kmer` on a 0D model now correctly produces samples that respect the forbidden pattern regardless of interval alignment. Aligned-interval samples are byte-identical to v0.1.53. (Roadmap follow-up #1.)

## v0.1.53 (2026-05-14)

### Features
- **`gtrack_create_dense(func=)` knob for per-bin aggregation.** Seven reductions: `weighted.mean` (default, byte-identical to prior output), `weighted.sum`, `max`, `min`, `median`, `count`, `coverage`. The `coverage` mode with `values=[1]*N` and `defval=0` produces a one-call ChIP-seq-style pileup track from BED inputs. `defval` acts as a synthetic uncovered contribution for every func except `count`. (R misha 5.6.32 `068a02a2`, `5e69c2c8`.)

### Notes
- **R 5.6.32 `1b4f5065` (unsigned-wrap guard) is N/A in pymisha:** the `ov_end > ov_start` guard was already present at `src/PMTrackCreate.cpp:637`; the bug never existed here. Wrap-regression test added as a sentinel.

## v0.1.52 (2026-05-14)

### Fixes
- **`gdb_install_intervals` now produces the full TSS/UTR sets on NCBI and UCSC backends.** `_install_genes` previously filtered only Ensembl/GENCODE feature names (`transcript`, `five_prime_utr`, `three_prime_utr`); production NCBI GFF3 uses `mRNA` + `five_prime_UTR` + `three_prime_UTR`, and UCSC's `ncbiRefSeq.gtf.gz` uses `5UTR` + `3UTR`. The NCBI path was producing empty TSS+UTR sets; UCSC was producing empty UTR sets. The synthetic test fixture used GENCODE naming and hid the bug.
- **`pwm.edit_distance` family: `direction="below"` + `bidirect=True` now takes MAX across strands (was MIN).** A genomic substitution affects both strands, so disrupting a motif site needs both strands below threshold; the harder strand bounds the answer. (R misha 5.6.10 `19c51158`.)
- **`pwm.edit_distance` family: removed hidden `score_min = score_thresh` default for `direction="below"`.** The hidden default was a footgun: users pre-filtering for strong matches and then calling edit distance got unexpected NAs. `score_min` now defaults to no filter for both directions; pass it explicitly when needed. (R misha 5.6.10 `88e49b62`.)

### Performance
- **`gextract` gained a `multitasking_strategy` config knob (`"auto"` | `"tracks"` | `"tiles"`).** `auto` (default) picks track-parallel for >= 8 expressions with a non-streaming iterator and tile-parallel (legacy chrom-parallel) otherwise. Track-parallel runs each worker over a subset of expressions across the full interval set, which substantially outperforms the legacy chrom-parallel path on many-track / few-interval workloads (e.g., scoring thousands of motif vtracks across a peak set). (R misha 5.6.18 `gmultitasking.strategy`.)

### Breaking
- `direction="below"` PWM edit distance results change for `bidirect=True` callers (now MAX across strands) and for any caller relying on the implicit `score_min = score_thresh` default. Set `score_min` explicitly to recover the prior filter, or `score_min=-inf` to keep no filter.

## v0.1.51 (2026-05-14)

### Performance
- **`gintervals_random` auto-routes to a C++ implementation for large genomes.** Genomes with > 1000 contigs OR > 10M total bp get the new `pm_intervals_random` C++ path; smaller genomes keep the pure-Python implementation. 5000-contig synthetic benchmark: 6.3x speedup (~9 ms -> ~1.4 ms). C++ path uses `std::mt19937_64`; output is statistically equivalent to the Python path but NOT bit-identical (different RNG family). Edge case from R `1b41bceb` (contig length exactly `size + 2*dist_from_edge`) handled.

## v0.1.50 (2026-05-14)

### Performance
- **`gtrack_create_sparse` and `gtrack_create_dense` stream directly to `track.dat` + `track.idx` on indexed databases.** Removed the per-chromosome intermediate files + post-create `gtrack_convert_to_indexed` step. Saves ~2.5M filesystem operations per track on million-contig genomes. Byte-identical regression tests guard the on-disk layout. `gtrack_liftover` inherits the optimization (it calls `gtrack_create_sparse`). Non-indexed databases keep the previous per-chromosome write path. (R misha 5.6.30 `94a6446d`, `b2ca08cc`, `18985be4`.)

### Notes
- **R 5.6.30 `747b0076` (TrackIndexWriter refactor) is N/A in pymisha:** the abstraction never existed here; the new direct-write path adds an `IndexedTrackWriter` helper inside `PMTrackCreate.cpp` rather than refactoring shared code.

## v0.1.49 (2026-05-14)

### Fixes
- **`gdb_reload` now clears the Python-side dataset scan cache.** Track and interval-set names created externally between two `gdb_reload` calls become immediately visible. The C++ side was already rescanning correctly; this closes the Python-cache gap. (R misha 5.6.30 `c82b01f0`.)

### Notes
- **R 5.6.30 `6dc476a8` (meta short-circuit per-chrom probe) is N/A in pymisha:** `pm_track_info` already takes the indexed fast path (two `stat()` calls on `track.idx` + `track.dat`) when an index is present and only falls back to per-chromosome stats for per-chrom-format tracks - matching R's post-`6dc476a8` behavior.

## v0.1.48 (2026-05-14)

### Performance
- **`pm_intervals_all` caches its result on `PMDb`.** Repeat calls return in microseconds instead of rebuilding the chrom-intervals DataFrame each time. Cache invalidated on `gdb_init` / `gdb_reload`. (R misha 5.6.30 `ce788e75`.)
- **`find_existing_1d_filename` short-circuits for indexed tracks.** Skips the O(N_aliases) chromAlias scan + per-candidate `access()` syscalls when the track has an index. Hot read paths on indexed million-contig databases no longer pay the alias-search cost per chromosome transition. (R misha 5.6.30 `b340ccfa`.)
- **Eliminated redundant `stat(track.idx)` calls inside `init_read`.** Both `GenomeTrackFixedBin::init_read` and `GenomeTrackSparse::init_read` now ask `get_track_index()` directly (which caches its own stat result) instead of stat-then-load. Removes ~2 stat syscalls per chromosome transition. (R misha 5.6.30 `1db467d1`.)

### Notes
- **R 5.6.30 `5a9828e6` (GenomeChromKey caching) and `327bcbb2` (scanner index-aware iterator setup) are N/A in pymisha:** the singleton `PMDb` already caches the chrom-key for the database lifetime, and the scanner's bin-size discovery loop already breaks after the first non-empty chromosome, making it constant work. Verified by measurement.

## v0.1.47 (2026-05-14)

### Fixes
- **mypy compliance** for the `pymisha/genome/` modules added in v0.1.43-v0.1.46. Restores green CI on `main`. No behavior change.

## v0.1.46 (2026-05-14)

### Features
- **`gdb_build_genome(..., source={"source": "ncbi", "accession": "GCF_..."})`.** NCBI Datasets API v2 backend with FTP fallback. Install path fetches `SEQUENCE_REPORT` + (optional) `GENOME_GFF` only (full `GENOME_FASTA` skipped, ~900 MB saved per call on a human accession). FTP fallback at `https://ftp.ncbi.nlm.nih.gov/genomes/all/<GCx>/<NNN>/<NNN>/<NNN>/<acc>_<asm>/` covers empty-zip GFF and rmsk (`<acc>_<asm>_genomic.gff.gz`, `<acc>_<asm>_rm.out.gz`). cgi/cytoband are not provided by NCBI; requesting them warns and skips. (R misha 5.6.30 `409c235e` `d6cd6047`.)
- **`gdb_install_intervals(..., force=True)`** parity confirmed across all three install-capable backends (ucsc/ucsc-hub/ncbi). With `force=False` (default), requesting a set the backend does not provide raises `ValueError`. With `force=True`, the orchestrator emits a `UserWarning` and installs only the available subset. (R misha 5.6.29 `968bf782`.)

## v0.1.45 (2026-05-14)

### Features
- **`gdb_build_genome(..., source={"source": "ucsc-hub", "accession": "GCA_..."})`.** UCSC mammal-hub backend. Probes known hub filename conventions (no HTML scraping); 404 on a per-asset URL is treated as "not available". Hub directories provide chromAlias + chrom.sizes + FASTA + RepeatMasker + cpgIslandExt + GTFs under `genes/`. Cytoband is never available from hubs. (R misha 5.6.16.)
- **Multi-pass chromAlias rescue (`match_by_length=True`, default).** Four-pass algorithm fills missing canonical entries via unique-length matches, overrides misnamed rows when a length pair resolves them, breaks cross-row name collisions by length, and synthesizes `target_chroms` rows when the upstream sources don't carry them. Post-rescue `min_coverage` gate (R 5.6.30 `537bfe29`). Single-pass mode (`match_by_length=False`) retained for callers that want the strict pre-rescue behavior.

## v0.1.44 (2026-05-14)

### Features
- **`gdb_install_intervals(groot, source, sets=...)`.** Install UCSC intervals sets (`genes`, `rmsk`, `cgi`, `cytoband`) into an existing groot. Parses gzipped GTF + RepeatMasker .out + UCSC database TSVs; bp-weighted chromAlias detection picks the canonical chrom column. Writes per-rmsk-class subsets for the major classes (SINE/LINE/LTR/DNA/Simple_repeat/Low_complexity). Provenance written to `<groot>/tracks/.misha_install.json`. (R misha 5.6.16 48c8a700 partial port; ucsc-hub and ncbi backends land in v0.1.45-v0.1.46.)
- **`gdb_build_genome(..., sets=...)` re-enabled.** When `sets` is non-empty, `gdb_build_genome` now invokes `gdb_install_intervals` after the sequence build. Same set of backends (`ucsc` only in v0.1.44).

## v0.1.43 (2026-05-14)

### Features
- **`gdb_build_genome(name, ...)` skeleton** for the `manual`, `local`, and `s3` backends. New entry point with a bundled registry of 11 genomes (hg19, hg38, mm9, mm10, mm39, rn6, rn7, dm6, ce11, sacCer3, danRer11). Resolution chain: explicit `registry=` arg, then `$PYMISHA_GENOME_REGISTRY`, then `./misha.yaml`, then the bundled `recipes.yaml`. The `ucsc`, `ucsc-hub`, `ncbi` backends and `gdb_install_intervals` land in later releases. (R misha 5.6.16 partial port.)

## v0.1.42 (2026-05-14)

### Robustness
- **`gtrack_rm` and `gintervals_rm` return in microseconds even on directories with millions of files.** The doomed directory is renamed to a hidden `.trash.<base>.<pid>.<rand>` sibling and the actual filesystem cleanup runs in a detached background process. Falls back to synchronous unlink when atomic rename is not available (cross-filesystem). The cross-database overwrite path in `gtrack_copy` uses the same mechanism. Stale `.trash.*` and `.<name>.tmp.*` entries are swept on `gdb_init` (24h cutoff). (R misha 5.6.30.)
- **`gtrack_create_*` is now atomic.** An interrupted create no longer leaves a partial track directory that blocks re-creation. Writers mkdir into a hidden `.<base>.tmp.<pid>.<rand>` directory and `os.rename` to the final name on success; on failure the tmp dir is trashed. Concurrent rescans (`gtrack_ls`) skip in-flight tmp dirs. Applies to `gtrack_create_sparse`, `gtrack_create_dense`, `gtrack_create_dense_direct`, `gtrack_smooth`, `gtrack_create`, `gtrack_2d_create`, and `gtrack_2d_import_contacts`. Functions that delegate (`gtrack_import`, `gtrack_import_set`, `gtrack_import_mappedseq`, `gtrack_create_pwm_energy`, `gtrack_2d_import`) inherit atomicity from the wrapped writers they call. (R misha 5.6.30.)
- **`gdb_convert_to_indexed(threads=N)` runs per-track conversions in parallel.** Default `threads` is `min(os.cpu_count(), 8)`. Per-track failures surface as warnings without aborting the batch. Falls back to serial on Windows and when `threads == 1`. (R misha 5.6.30.)

## v0.1.41 (2026-05-13)

### Testing
- **`gintervals_random` regression tests** for the R 5.6.30 `1b41bceb` edge case: contigs of length exactly `size + 2*dist_from_edge` (a single valid start position is available) and contigs of length exactly equal to `size` with `dist_from_edge=0`. PyMisha's pure-Python implementation already handles these correctly - the C++ bug never made it to the Python port. (R misha 5.6.30.)

## v0.1.40 (2026-05-13)

### Features
- **`gsynth_forbid_kmer(model, pattern)`** returns a new model whose samples avoid `pattern` as a substring (subject to a seeding caveat for the first `k` bp of each interval). Useful for CpG-null or motif-null synthetic backgrounds. Pattern length is capped at `model.k + 1`. (R misha 5.6.16.)
- **`gsynth_cell_merge()` + `gsynth_sample(cell_merge=)`.** Per-joint-cell CDF redirects let you reassign under-trained joint cells to a nearest-sufficient neighbor at sample time without retraining. Accepts a list of `{"from": [...], "to": [...]}` dicts or a DataFrame with `from_<d>` / `to_<d>` columns. Warns on self-redirects (dropped) and duplicate sources (later entry wins). (R misha 5.6.16.)
- **`gsynth_sample(output_format="fasta")` and `gsynth_random(output_format="fasta")` now write a samtools-compatible `.fai`** alongside the FASTA (`<output>.fai`). Removes the need to call `samtools faidx` by hand. The `gsynth_random` `.fai` is a pymisha-only extension (R only added it to `gsynth.sample()`). (R misha 5.6.16.)

### Testing
- Project-wide RNG seed convention: every random seed in production code, tests, benchmarks, and doctest examples now uses `60427` (was a mix of `42` and `60427`).

## v0.1.39 (2026-05-13)

### Fixes
- **`gpartition`, `gquantiles`, `gscreen`, `gintervals_quantiles` with `±inf` breaks routed every value to the last bin.** `BinFinder` used a uniform-binsize fast path that hit `Inf/Inf = NaN` on breaks like `c(-inf, x, inf)` and silently misrouted output. The binary-search path is now used whenever the binsize is non-finite. (R misha #110.)

### Features
- **`gtrack_copy` now supports cross-database copy.** New optional arguments:
  - `db=` — destination database root. Accepts the active `GROOT`, any member of `GDATASETS`, or a valid unloaded misha root (`chrom_sizes.txt` + `tracks/`). Cross-genome destinations work.
  - `overwrite=` — replace an existing destination track.
  - `src` accepts a single track name or an iterable. With an iterable, `dest=` becomes a namespace prefix (`"ns"` -> `ns.track1`, `ns.track2`, ...); `dest=None` keeps each track's name.

  Format mismatches between source and destination (per-chromosome vs indexed) are converted on the fly. Chromosome-order differences are remapped per file, with chr-prefix canonicalization. Chromosomes present in source but not destination are dropped with a warning; the copy refuses to create an empty track. 2D tracks (`rectangles`, `points`) require identical chromosome order. `gtrack_copy` now returns the list of created destination track names. (R misha 5.6.28.)

### Performance
- **`gdb_init` on fragmented assemblies (>1000 contigs, no `chr` prefix, no mito chrom) no longer creates a `chr<name>` alias for every contig.** Ensembl-style mammalian or insect genomes are unaffected; only genomes like Phylo447 (2.4M `scaffold_*` contigs) avoid the alias blowup. (R misha #112.)

## v0.1.38 (2026-05-07)

### CI fixes
- **conda publish: install `anaconda-client` in the activated build env, not base.** v0.1.36 moved `conda-build` to `-n base` so the `conda build` subcommand resolves; that surfaced the symmetric issue on the upload step, where the workflow's `defaults.run.shell: bash -el {0}` activates the `build` env, and `anaconda` (provided by `anaconda-client`) wasn't on its PATH. With v0.1.36/v0.1.37 conda builds, packages built fine but the upload step bailed with `anaconda: command not found`. Split the install: `conda-build` in base (next to the conda CLI), `anaconda-client` in the activated env.

## v0.1.37 (2026-05-07)

### CI fixes
- **mypy under numpy 2.2.x in CI.** `_numpy.where(...)` returns a generic-shape `ndarray[tuple[int, ...], ...]` that mypy (with the typing tightening that landed in numpy 2.2) refuses to assign back to a variable previously bound to a 1-D `ndarray[tuple[int], ...]`. Two `_numpy.where(...)` results in `gsynth_score` (the per-flat-bin index in `_extract_bin_data` and the NaN-masked `raw` log-p) are now wrapped in `cast(ndarray, ...)`. Newer numpy (≥2.4) didn't reproduce this locally, hence the slip.

## v0.1.36 (2026-05-07)

### CI fixes
- **mypy: clean type errors introduced in v0.1.34/v0.1.35.** Type-correct fixes only; no functional changes.
  - `gintervals_from_tuples` cast its `list[int]` strands to the wider `list[int | str]` accepted by `gintervals` after the character-strand widening in v0.1.34.
  - Wrap a couple of fancy-indexed `_DNA_BASE_CODE[seq_bytes]` and `arr[arr[:, 0].argsort()]` returns in `_numpy.asarray` so mypy recognises the ndarray result.
  - `_extract_bin_data`'s string lookup branch in `gsynth_score` now narrows the result of `_maybe_load_intervals_set` (which can return a name string) to `DataFrame` before calling `reset_index`.
  - Replace `unique(..., return_index=True) -> list(...)` reassignment with a fresh `edge_list: list[int]` to avoid the array→list type clash.
  - Use `cast(dict[str, Any], metadata["data"])` to type-check the prior-bin nested dict assignment in `gsynth_save`.
- **conda publish: install `conda-build` in the `base` env, not the activated `build` env.** The recent `setup-miniconda@v3` change leaves the activated env without the `conda build` subcommand if `conda-build` is installed there, which was causing every `conda build` step to fail with "argument COMMAND: invalid choice: 'build'" since v0.1.34. Install with `-n base` so the subcommand is registered against the conda CLI.

## v0.1.35 (2026-05-06)

### Features
- **Per-bin Dirichlet prior in `gsynth_train`.** New `prior=` argument selects how the per-bin prior `pi(b)` is resolved for the Bayesian posterior `P(a|c,b) = (N + alpha * pi_a(b)) / (sum_a N + alpha)` (with `alpha = pseudocount`):
  - `"marginal"` (default) — per-bin empirical base composition computed on post-merge counts. Bins with zero observations fall back to uniform.
  - `"global"` — pooled empirical base composition broadcast to every bin.
  - `"uniform"` — `1/4` per base for every bin (legacy symmetric Laplace smoothing).
  - array-like `(total_bins, 4)` — explicit per-bin pi.

  The resolved prior is exposed as `model.prior_mode`, `model.prior_matrix`, and `model.marginal_fallbacks`, and is round-tripped through `gsynth_save`/`gsynth_load`. Legacy pickles backfill to `prior_mode='uniform'`. Matches R misha 5.6.21 (commits `1a49d803`..`e89b1738`).
- **`gsynth_score()`** -- score reference sequence under a trained model and write per-bp summed log-probability into a misha dense track. Supports `mask=` (NA-poisons output bins overlapping mask intervals), `resolution=` (default `model.iterator`), `n_policy={"NA","uniform"}`, `sparse_policy={"NA","uniform"}`, `overwrite=`, and stratified or 0D models. Bin lookup is aligned to `pos - k` (training convention). Matches R misha 5.6.21 commits `ba88e197` and `3fba28c2`.

### Fixes
- **`gsynth_sample` on 0D models past `model.iterator` bp.** The 0D `_extract_bin_data` path emits a single iter entry per input interval (covering `iter_size` bp), so positions past the first `iter_size` bp on a sample interval fell back to uniform random sampling instead of the trained CDF. The sample path now passes the `INT64_MAX` `iter_size` sentinel for 0D models (matching `gsynth_random`), so the single bin always resolves correctly. The previously-skipped regression test `test_0d_sample_on_non_first_chrom_uses_trained_cdf` now exercises this path under the marginal prior and passes.

### Notes
- **gquantiles perf fixes (R `625438a7`, `9970dbf5`) not ported.** PyMisha's `pm_quantiles` uses `StreamPercentiler::get_percentile` (sort-once on the reservoir, then index by position), so it never had the O(k * N) `nth_element` suffix walk that R 5.6.20 introduced and 5.6.21 reverted. Same reasoning for the per-kid sort + parent k-way merge optimisation -- the existing implementation already sorts per-kid at access time.
- **gintervals chrom-factor normalisation (R `ba88e197` part 1) not ported.** `pandas` interval frames use string `chrom` columns, so the R-only factor-level mismatch on bigset save/load doesn't have a pymisha analogue.

## v0.1.34 (2026-05-06)

### Fixes
- **`gsynth_sample` stratum bin lookup off by `k` bp at every iter-window boundary.** `pm_gsynth_sample` queried `bin_at(pos)` at the predicted-base position, but training attributes each `(k+1)`-mer event to `bin_at(pos - k)` (the leftmost base of the context window). At iter-window boundaries the sampler therefore picked up the *next* bin's CDF for the last `k` predicted positions, so cross-bin context dependencies were silently miscounted. Realigned the sample-time bin lookup to `pos - k` to match the convention used by `gsynth_train` and the cached `.gsm` model. Cached models stay valid; downstream tracks built from `gsynth_sample` should be regenerated. Matches R misha commit `3fba28c2`.

### Features
- **`gsynth_sample` and `gsynth_random` now preserve reference `N` positions by default (`preserve_n=True`).** Centromeres, telomeric Ns and other gap regions are written verbatim into the output instead of being filled with a fabricated ACGT base. `mask_copy` regions still take precedence. Pass `preserve_n=False` to recover the previous behaviour. Matches R misha #109 (commit `e90314be`).
- **`gintervals()` accepts BED-style character strand input.** Strand values can now be `"+"`, `"-"`, `"."`, `"*"`, or `""` (mapped to `1`/`-1`/`0`/`0`/`0`) in addition to numeric `-1`/`0`/`1`. Output remains numeric. Matches R misha #104 (commit `1de5131e`).
- **`gintervals_import_bed()`, `gintervals_import_gff()`, `gintervals_import_vcf()`.** Three new file-format importers that preserve common metadata columns and normalise chromosome names through the active database's chromosome-alias mechanism:
  - `gintervals_import_bed(file, name=True, score=True, strand=True)` -- BED is already 0-based half-open, coordinates are passed through. Optionally keeps the BED4/BED5/BED6 metadata columns.
  - `gintervals_import_gff(file, feature=None, strand=True, attrs=True)` -- GFF/GTF is 1-based closed; converts to 0-based half-open by subtracting 1 from `start`. Optional feature-type filter; keeps `source`, `type`, `score`, optional raw `attrs`.
  - `gintervals_import_vcf(file, info=True)` -- sets `start = POS - 1` and `end = POS - 1 + len(REF)`. Keeps `id`, `ref`, `alt`, `qual`, `filter`, optional raw `info`.

  Matches R misha #105 (commit `da592845`).

## v0.1.33 (2026-04-26)

### Fixes
- **`gsynth_sample` silently fell back to uniform-random sampling when intervals were not aligned to the iterator bin boundary.** `pm_gsynth_train` / `pm_gsynth_sample` inferred `iter_size` from the first same-chrom diff in `iter_starts`. For an interval whose start was not a multiple of the iterator (e.g. `iterator=200`, interval start at 64), `gextract` emits a partial first bin, so the inferred `iter_size` equalled the partial width (e.g. 136) instead of the true iterator. Every position past the partial bin then fell through `bin_idx = -1` and was sampled uniformly at random — including for k-mer constraints the caller explicitly tried to enforce. Matches R misha #94 (commit `02f7ad2f`). The fix:
  - `pm_gsynth_train` / `pm_gsynth_sample` now require the iterator as an explicit positional argument; non-positive values raise.
  - `GsynthModel` stores the training-time iterator (`model.iterator`) and `gsynth_sample` defaults to it when the caller does not pass `iterator=`.
  - `.gsm` save/load and legacy pickle load preserve / backfill `model.iterator`.

### Performance
- **Drop `MAP_POPULATE` from `MmapFile`.** `MmapFile::open()` previously requested `MAP_POPULATE` on Linux, which forces synchronous page-in of the entire mapped file on every `mmap` call. Per-chromosome track files trigger a fresh `mmap` on every chrom transition during expression evaluation, so multi-track multi-chrom queries paid full page-walk cost per track per chrom. `MADV_SEQUENTIAL` (still set) is sufficient to drive read-ahead for the bin-scan access pattern. Matches R misha #96 (commit `eb30be95`); R measured ~10× speedups on realistic motif-extract workloads.

## v0.1.32 (2026-04-19)

### Fixes
- **`gsynth_train` / `gsynth_sample` silently dropped non-first-chromosome intervals in 0D (unstratified) models.** `_extract_bin_data` hardcoded `iter_chroms` to zero for the 0D branch, so the C++ backend routed every iterator entry to `chrom_bins[0]` and left bins empty for every other chromosome. In training, k-mers on any chromosome other than chromkey ID 0 were silently uncounted (`chrX`-only training produced `total_kmers == 0`); in sampling, positions on such chromosomes fell back to `drand48() * 4` uniform random instead of the trained Markov CDF. Multi-dimensional models, `gsynth_random`, and `gsynth_replace_kmer` were not affected. Users who trained 0D (unstratified) models on intervals spanning multiple chromosomes should re-train and re-sample with this version.

## v0.1.31 (2026-04-16)

### Fixes
- **`pwm.max.pos` strand sign:** `DnaPSSM::max_like_match()` used to update `best_dir` at every iteration, so the returned strand reflected the last scanned position rather than the best-scoring one. Fixed to match R misha commit b7d469a6 (bug present since R misha v4.3.0). Added golden-master regression test against R misha for the signed position output.

## v0.1.30 (2026-04-15)

### Performance
- **ggenome_implant C++ fast path:** FASTA read/write/perturb loop now runs in C++ with 4 MB I/O buffers, matching the misha R package implementation.

## v0.1.29 (2026-04-15)

### Features
- **Genome editing:** Added `ggenome_implant()` and `ggenome_transplant()` for replacing intervals in a reference genome with donor sequences. Supports literal donor strings or extraction from a misha database, with optional trackdb creation and `.fai` index generation.

## v0.1.28 (2026-04-14)

### Fixes
- **mypy CI green:** Resolved 3 `no-any-return` errors from C++ bridge calls in `_crc64.py` and `sequence.py`.

## v0.1.27 (2026-04-14)

### Fixes
- **Example DB dotfiles in wheel:** Added `examples/**/.*` glob to package-data so `.attributes`, `.colnames`, and `.ro_attributes` files are included in wheels. Without these the bundled example DB was non-functional.

## v0.1.26 (2026-04-14)

### Features
- **Bundled example database:** `gdb_init_examples()` now works on any machine after `pip install pymisha`. The example trackdb is shipped inside the wheel under `pymisha/examples/`.

## v0.1.25 (2026-04-12)

### Maintenance
- **Public API cleanup:** Removed 10 underscore-prefixed internal symbols from `__all__`; added `noqa: F401` for the C++ bridge imports.
- **C++ memory safety:** Replaced `new char[]`/`delete[]` with `std::vector<char>` in indexed format writers. Replaced manual `new`/`delete` with `std::unique_ptr` in PMWilcox, GenomeSeqFetch, PMTrackExpressionVars. Added `snprintf` bounds checking for shared-memory error buffer.
- **Compiler warnings:** Removed `-Wno-switch` and `-Wno-strict-aliasing` suppressions from setup.py. Fixed misleading indentation in GenomeTrackFixedBin.cpp and uninitialized variable in PMTrackCreate.cpp. Zero warnings from project sources.
- **Coverage reporting:** Added `[tool.coverage.run]`/`[tool.coverage.report]` to pyproject.toml; added `--cov=pymisha --cov-report=term-missing` to Linux CI.

### Documentation
- **Thread safety:** Added concurrency constraints section to README.md and quickstart guide (single-threaded, one DB per process, global CONFIG).
- **`_PMLOCALS` comment:** Expanded explanation of the C++ namespace bridge at the end of `__init__.py`.

## v0.1.24 (2026-04-12)

### Features
- **Comprehensive type annotations:** Added inline type annotations to all function signatures across all 26 modules (~500 functions). Created `py.typed` marker (PEP 561) and `pymisha/_types.py` with shared type aliases (`Intervals`, `PMDataFrame`, `Iterator`, `TrackExpr`, `Chroms`). Full mypy pass with zero errors.

### Maintenance
- **Dynamic `__version__`:** Replaced hardcoded version string with `importlib.metadata.version()` to stay in sync with `pyproject.toml` automatically.
- **mypy in CI:** Added type checking step to GitHub Actions workflow.
- **mypy config:** Enabled `check_untyped_defs` and `warn_unused_ignores` in `pyproject.toml`.

## v0.1.23 (2026-04-04)

### Performance
- **LUT-based DNA encoding:** Replaced all switch-statement character encoding in DnaPSSM with static 256-entry lookup tables (BASE_ENCODE, COMPLEMENT_ENCODE, NEUTRAL_CHAR), eliminating branch misprediction overhead in PWM scoring hot loops. Fixed latent `case 'h'` bug in `integrate_energy` reverse-complement path. Ported from R misha PR #83.
- **DP buffer reuse:** PWMEditDistanceScorer `compute_with_indels()` now reuses a persistent buffer instead of per-window heap allocation, reducing malloc/free overhead for indel-mode edit distance scoring.

## v0.1.22 (2026-04-03)

### Features
- **Direction parameter for edit distance:** New `direction="above"/"below"` parameter in `gseq_pwm_edits()`, virtual tracks (`pwm.edit_distance`, `pwm.edit_distance.lse`), and all edit distance scorers. `"above"` (default) finds min edits to reach threshold; `"below"` finds min edits to disrupt score below threshold. Ported from R misha.
- **Variable Markov order k:** `gsynth_train()` now accepts `k=1..10` (default 5) for configurable Markov order. Includes format v2 for `.gsm` files with v1 backward compatibility, non-integer k rejection, and full propagation through parallel train/sample.

### Performance
- **Edit distance 1.5x speedup** (subs-only genome scans on hg38): IC-ordered column processing, score-aware pigeonhole viable tables, sliding-window N-count skip, persistent allocation in heuristic, inline pigeonhole prefilter. Benchmarked on hg38 chr1 (249Mb): 10.6s → 7.0s.

### Testing
- 98 new tests (2551 total): 54 direction=below tests (subs, indels, LSE, vtracks, edge cases), 44 variable-k tests (k=1/3/5/7/10 training, validation, save/load, parallel).

## v0.1.21 (2026-03-29)

### Performance
- **C++ data structure optimizations (ported from R misha):** Bitmask replacement for `m_functions` (`vector<bool>` → `uint32_t`), `vector<uint8_t>` in PWMEditDistanceScorer, golden-ratio multiplicative hashing, StreamPercentiler template comparators for compiler inlining.
- **C++ I/O optimizations:** MmapFile RAII utility, coalesced packed-struct I/O in TrackIndex2D/TrackIndex/GenomeIndex/PMTrackIndexedFormat, mmap-backed fixed-bin reads in GenomeTrackFixedBin.
- **C++ safety:** SegmentFinder overflow-safe midpoint and iterative destructor.
- **PyMisha-specific C++ optimizations:** CHROM string interning at scanner init, NumPy array reuse across evaluation batches, sparse interval vector adaptive pre-allocation.
- **Direct-to-NumPy accumulation:** New PMDirectAccumulator writes gextract scan results directly into pre-allocated NumPy arrays, bypassing intermediate C++ vector storage.
- **Python vectorization:** Replaced `iterrows()`/`itertuples()` with vectorized groupby in analysis.py/extract.py/vtracks.py, NumPy advanced indexing in `_compute_value_df_vtrack()`, removed 7 unnecessary DataFrame `.copy()` calls, batch filter resolution with `pd.concat`.
- Real hg38 benchmarks: **gsummary +87%**, sparse extract +10%, dense extract +2-4%.

## v0.1.20 (2026-03-25)

### Features
- **PWM edit distance optimizations:** Ported all R misha performance enhancements — flat PSSM lookup tables, precomputed base index arrays, pigeonhole pre-filter, suffix-bound early-abandon, quick deficit check, and specialized exact solvers for `max_indels=1` and `max_indels=2`. Mandatory edit handling fixes for log-zero PSSM entries.
- **`gseq_pwm_edits()` indel support:** New `max_indels` parameter enables insertion/deletion detection via banded 3D Needleman-Wunsch DP with alignment traceback. Output includes `edit_type` column (`"sub"`, `"ins"`, `"del"`) and gap characters in `window_seq`/`mutated_seq`.
- **Intra-chromosome parallelization:** Large chromosomes are now split across multiple workers by genomic range with bin-aligned boundaries (ported from R misha's `split_intervals_1d_by_range`). Affects `gscreen`, `gextract`, `gsummary`, `gquantiles`, `gdist`, `gpartition`, `gcor`. Minimum 50,000 bins per worker.
- **Vtrack C++ scanner integration:** Virtual track expressions (PWM, edit_distance, kmer, masked, and value-based aggregations like avg/sum/min/max) now evaluate inline in the C++ scanner loop instead of falling back to a serial Python eval path. This enables full fork/FIFO parallelism and intra-chromosome splitting for vtrack-heavy workloads.

### Performance
- Edit distance genome scans: **19x speedup** with parallelism (76.5s → 4.0s serial → parallel on chr1:0-10Mb, CTCF D=2 K=2).
- Single-threaded edit distance throughput matches R misha (8.78 vs 7.32 sec/Mb for D=2 K=2).
- Hit counts match R misha exactly across all benchmark configurations.

### Testing
- 72 new tests (2453 total): 55 edit distance tests (adversarial, indel, optimization consistency), 7 intra-chromosome parallelization tests, 10 vtrack C++ path tests.
- Adversarial test suite validates specialized vs generic DP solvers, exhaustive L=2 enumeration, mandatory edit handling, and known bug regressions.

## v0.1.19 (2026-03-17)

### Features
- **DataFrame intervals as iterator:** `gextract()`, `gscreen()`, `gsummary()`, `gquantiles()`, `gdist()`, `gpartition()`, `giterator_intervals()`, `gtrack_create()`, `gtrack_smooth()`, and `glookup()` now accept a pandas DataFrame of intervals as the `iterator` parameter, matching R misha behavior. Iterator intervals are intersected with the scope in Python and passed to C++ with `iterator=-1`.
- **Interval set names as iterator:** All iterator-accepting functions now also accept a string naming a saved interval set as the `iterator` parameter.
- **String interval set names in set operations:** `gintervals_intersect()`, `gintervals_union()`, `gintervals_diff()`, `gintervals_canonic()`, `gintervals_neighbors()`, `gintervals_covered_bp()`, `gintervals_coverage_fraction()`, `gintervals_force_range()`, `gintervals_mark_overlaps()`, and `gintervals_annotate()` now accept string interval set names in addition to DataFrames.
- **`partial_bins` parameter:** `giterator_intervals()` gained a `partial_bins` parameter (`"clip"`, `"drop"`, or `"exact"`) controlling how bins that don't fit entirely within an interval are handled.
- **`gintervals_covered_bp()` src parameter:** Optional `src` parameter restricts counting to the intersection of `intervals` with `src`.
- **`gtrack_create()` band support:** The `band` parameter is now wired through for 2D track creation instead of raising `ValueError`.

### Testing
- 21 new tests for API type gap fixes (string names, partial_bins, band, covered_bp src).
- Tests for DataFrame and interval-set-name iterators across all affected functions.

## v0.1.18 (2026-03-16)

### Features
- **User variables in expressions:** Python variables from the caller's scope can now be used in expression strings passed to `gextract()`, `gscreen()`, `gdist()`, `gsummary()`, and `gquantiles()`. Variables are resolved via frame introspection at the API boundary. An optional `vars=` parameter allows explicit control. Track names and coordinates (`CHROM`, `START`, `END`) take priority over user variables. The AST-validated security sandbox is preserved.

### Testing
- 16 new tests covering module-level variables, function locals, closures, explicit `vars=`, virtual track integration, priority/shadowing, error handling, and numpy operations.

## v0.1.17 (2026-03-16)

### Features
- **Motif format import:** `gseq_read_meme()`, `gseq_read_jaspar()`, and `gseq_read_homer()` for reading MEME, JASPAR PFM, and HOMER motif formats. Returns `dict[str, pd.DataFrame]` with A/C/G/T probability columns directly usable with `gseq_pwm()`. All parsers are native (no new dependencies).
- **Track export:** `gtrack_export_bedgraph()` and `gtrack_export_bigwig()` for exporting tracks and track expressions to standard bedGraph and BigWig formats. Supports gzip compression, virtual tracks, track expressions, and custom iterators.

### Testing
- 69 motif import tests covering MEME, JASPAR (header + simple PFM), HOMER parsing, error handling, and integration with `gseq_pwm()`.
- 14 track export tests covering bedGraph format, gzip compression, NaN exclusion, sparse tracks, track expressions, and BigWig conversion.
- Cross-validated with R misha: all 7 parsed matrices identical (max diff: 3.3e-16).

## v0.1.16 (2026-03-13)

### Features
- **Cross-platform `.gsm` format for gsynth models:** `gsynth_save()` and `gsynth_load()` now use a YAML metadata + binary arrays format readable by both Python and R misha. Legacy pickle files are still supported via automatic format detection.
- Added `compress` parameter to `gsynth_save()` for optional ZIP archive output.
- Added `gsynth_convert()` to migrate legacy pickle model files to `.gsm` format.
- Added `min_obs` field to `GsynthModel` dataclass.
- Added `pyyaml` as a dependency.

### Testing
- 9 new tests covering directory/ZIP round-trip, legacy pickle backward compatibility, conversion, and min_obs preservation.
- Cross-platform compatibility verified with R misha (Python saves, R loads and vice versa).

## v0.1.15 (2026-03-09)

### Features
- **Interval set attributes:** `gintervals_attr_get()`, `gintervals_attr_set()`, `gintervals_attr_export()`, `gintervals_attr_import()` for managing interval set attributes stored as `.iattr` binary files next to `.interv` files. Matches R misha `gintervals.attr.*` API.
- `gintervals_rm()` now cleans up companion `.iattr` files when deleting interval sets.

### Testing
- 24 new tests covering basic get/set, export/import, cleanup on deletion, bulk operations, and edge cases.

## v0.1.14 (2026-03-04)

### Features
- **Indexed 2D track support:** `gtrack_2d_convert_to_indexed()` converts per-chromosome-pair 2D tracks to single-file indexed format (`track.dat` + `track.idx`), matching R misha 5.5.0.
- Auto-conversion of 2D tracks to indexed format when database is indexed via `gdb_convert_to_indexed()`.
- `gdb_convert_to_indexed()` now includes 2D tracks (rectangles and points) in batch conversion.
- `gtrack_convert_to_indexed()` auto-dispatches to 2D conversion for 2D tracks.
- 2D tracks created via `gtrack_2d_create()` and `gtrack_2d_import_contacts()` are automatically converted to indexed format when the database is in indexed mode.

### Performance
- Indexed 2D tracks reduce file descriptor usage from O(N^2) to O(1) per track.
- Single mmap for indexed track.dat eliminates per-pair file open/close overhead.

## v0.1.13 (2026-03-03)

### Features

- **`gcompute_strands_autocorr`:** Strand autocorrelation for nascent transcription analysis, matching R misha's C++ `GenomeComputeStrandAutocorr` algorithm. Parses mapped reads files, builds binned strand coverage, computes Pearson cross-correlation at distance offsets.
- **`gintervals_annotate` tie_method:** Added `tie_method` parameter (`"first"`, `"min.start"`, `"min.end"`) for controlling tie-breaking when multiple annotations are equidistant.
- **`gtrack_2d_import` multi-file:** Accepts a list of file paths, reads and concatenates all before building the quad-tree.
- **`grevcomp`:** Standalone reverse complement function for DNA strings.
- **`gdb_mark_cache_dirty`:** Cache invalidation function (delegates to `gdb_reload`).
- **`gdataset_example_path`:** Returns filesystem path to a bundled example dataset.
- **COMPUTED track detection:** COMPUTED 2D tracks (Hi-C normalization) now raise an informative `NotImplementedError` in 7 API functions instead of failing silently.

### Testing

- **Multi-process hardening:** 18 new edge-case tests for `gmax_processes` / `_parallel_extract` covering parity, intervalID remapping, single-chrom, empty intervals, virtual track bypass, and stress scenarios.
- **Test suite:** 2103 passed, 25 skipped (up from 1993).

### Documentation

- **Track arrays explicitly excluded:** GAP-025 marked NOT PLANNED — 5 `gtrack.array.*` functions permanently out of scope.
- **Gap coverage:** 136/138 in-scope R misha functions (98.6%), up from 130/144 (90%).

## v0.1.12 (2026-03-02)

### Features

- **2D vtrack non-aggregation functions:** Added `exists`, `size`, `first`, `last`, `sample`, and `global.percentile` for 2D virtual tracks. All return one row per query interval.
- **2D set operations:** `gintervals_2d_intersect` (vectorized numpy pairwise rectangle intersection) and `gintervals_2d_union` (concatenate + sort).
- **2D iterator:** `giterator_intervals_2d` generator yields one DataFrame per input 2D interval. Supports band filtering, virtual tracks, multiple expressions.
- **Trans contact mirroring:** `gtrack_2d_import_contacts` now writes both chrA-chrB and chrB-chrA files for trans contacts, matching R misha symmetric behavior.
- **Path functions:** Added `gtrack_path(track)` and `gintervals_path(name)` convenience functions returning filesystem paths to track/interval set directories.
- **R-serialization detection:** `gtrack_var_get` now detects R-serialized track variables (RDS/serialize format) and raises an informative error instead of returning garbage or crashing.
- **gextract file output:** Added `file` parameter (streaming TSV write) and `intervals_set_out` parameter (save result intervals as named set) to `gextract`.
- **PWM spatial weighting:** Implemented `spat_factor`/`spat_bin` parameters for `gseq_pwm`, matching R misha's log-space spatial weight modulation. Removed NotImplementedError.
- **Bigset transparent iteration:** Named bigset interval sets are now transparently loaded in 21 functions across all modules (extract, summary, intervals, liftover, lookup, sequence, analysis, gsynth).
- **`gtrack_dbs` / `gintervals_dbs`:** Return the dataset that provides each track or interval set, matching R misha `gtrack.dbs` / `gintervals.dbs`.
- **`intervals_set_out` parameter:** Added to 8 functions (`gscreen`, `gpartition`, `glookup`, `gintervals_force_range`, `gintervals_union`, `gintervals_intersect`, `gintervals_diff`, `gintervals_normalize`) for saving results as named interval sets.
- **`gsynth_sample` bin_merge override:** Added `bin_merge` parameter for sampling-time bin merge overrides without modifying the model.
- **Parallel extraction (`gmax_processes`):** Multi-process `gextract` splits work by chromosome across forked workers. Configurable via `gmax_processes(n)`.

### Bug fixes

- **`dim` parameter in `gvtrack_iterator`:** Fixed correctness bug where `dim=1`/`dim=2` was silently ignored. 2D tracks can now be projected to 1D for extraction over 1D intervals.
- **`gintervals_force_range` column preservation:** Extra columns beyond chrom/start/end are now preserved when clipping intervals to chromosome boundaries, matching R misha behavior.

### Performance

- **C++ quad-tree reader:** Replaced pure-Python `struct.unpack` quad-tree traversal with C++ implementation (`QuadTreeReader.h/cpp`). Stats queries 182x faster, object queries 14x faster. Batch stats API (`pm_quadtree_query_stats_batch`) eliminates per-interval Python→C++ overhead for 2D vtrack aggregation.
- **gcis_decay vectorization:** C++ bulk quad-tree object extraction + numpy vectorized distance computation, binning (`np.searchsorted` + `np.bincount`), and domain containment checks. Eliminates per-object Python loop.
- **Liftover mapping vectorization:** Replaced per-interval Python mapping loop with numpy prefix-max overlap search, batch `searchsorted`, and vectorized strand-aware coordinate transformation.
- **DataFrame construction:** Replaced list-of-dicts `pd.DataFrame(rows)` patterns with column-wise numpy array construction in liftover.py and intervals.py (5 sites, 2-5x faster for large results).
- **gbins optimization:** Vectorized `gbins_summary` with `numpy.bincount` and optimized `gbins_quantiles` with sort-based grouping. 1.4-1.5x speedup.
- **K-mer vectorization:** Numpy stride_tricks-based k-mer hashing in `gseq_kmer` and `gseq_kmer_dist`. 3.5x average speedup over per-sequence Python loops.
- **Liftover overlap resolution:** Vectorized 7 overlap resolution functions using pandas groupby, numpy cumsum merging, and vectorized interval operations.
- **PWM scoring vectorization:** Numpy stride-tricks vectorized PWM scoring in `gseq_pwm` — sliding window via `as_strided`, fancy indexing into log_pssm, vectorized base encoding. 17.6x speedup for batch scoring.
- **VTrack per-row vectorization:** Replaced 4 iterrows/per-row loops in vtracks.py with numpy operations: `_build_unmasked_segments` no-mask path, overlap matching, nearest fallback, `base_starts` extraction.
- **Pre-computed vtrack values:** Eliminated per-chunk vtrack recomputation in mixed C++/vtrack extraction. Vtracks are now computed once for the full interval set and sliced per chunk.
- **Multi-chunk quad-tree writer:** `_quadtree.py` now supports multi-chunk serialization matching R misha's `StatQuadTreeCached` format. Prevents OOM on very large 2D tracks.
- **Batch gintervals_mapply:** Replaced per-interval `gextract` calls with single batch extraction + intervalID grouping. Eliminates N separate C++ calls.
- **C++ band-filtered query:** Added `pm_quadtree_query_objects_band` for C++ band-filtered quad-tree object enumeration, replacing pure-Python band filtering.

## v0.1.11 (2026-03-01)

### Features

- **2D virtual track aggregation:** All five 2D vtrack functions (`area`, `weighted.sum`, `min`, `max`, `avg`) are now supported, matching R misha feature parity. Previously only alias-style vtracks (`avg`/`mean`) were allowed in 2D extraction.
- **Hybrid quad-tree stat traversal:** 2D aggregation uses R misha's `get_stat` algorithm — O(1) for fully-contained subtrees via pre-computed node stats, O(K) enumeration only at partially-overlapping leaves. Arena-clamped 3-way intersection prevents double-counting across sibling nodes.
- **Band filter support:** 2D aggregation vtracks work with band filters (falls back to per-object enumeration since node-level stats don't account for diagonal band constraints).

### Bug fixes

- **pandas 3.0 compatibility:** Fixed C++ extension and Python codebase for pandas 3.0 (DataFrame construction, deprecated APIs).

## v0.1.10 (2026-02-27)

### Documentation

- Fixed API reference: added `docstring_style: numpy` to mkdocstrings config so Parameters, Returns, Examples, and See Also sections render correctly instead of as plain text.
- Split monolithic API page (856KB, 136 functions) into 10 per-section pages: Database, Datasets, Tracks, Virtual Tracks, Intervals, Data Operations, Liftover, Sequence Analysis, Genome Synthesis.
- Disabled inline source code display (`show_source: false`) to reduce page bloat.
- Added signature annotations and separate signature rendering for better readability.
- Limited TOC depth to prevent sub-sections (Parameters, Returns) from cluttering the sidebar.

## v0.1.9 (2026-02-27)

### Bug fixes

- Fixed multi-chunk quad-tree reader: cross-chunk references (negative kid offsets) now correctly read the target chunk header instead of treating the file position as a node offset.
- Fixed `gintervals_summary` and `gintervals_quantiles` for 2D intervals: replaced hardcoded 1D column names with dynamic coordinate column selection.
- Added `_maybe_load_2d_intervals_set` calls to `gsummary`, `gquantiles`, `gdist` so string-named 2D interval sets are auto-detected.

### Features

- **2D vtrack iterator shifts:** `gvtrack_iterator_2d` shifts (`sshift1`/`eshift1`/`sshift2`/`eshift2`) are now applied during 2D extraction.

### Performance

- Cache file mmap per chrom pair in 2D extraction — opens each file once instead of per-interval.
- Replace `iterrows()` with vectorized numpy extraction in `gtrack_2d_create` and `gtrack_2d_import_contacts`.

## v0.1.8 (2026-02-26)

### Bug fixes

- Fixed `GInterval::dist2coord` treating `coord == end` as inside the interval, inconsistent with the half-open `[start, end)` convention used throughout the codebase. This could affect distance calculations for coordinates that fall exactly on an interval boundary.

## v0.1.7 (2026-02-23)

### Performance

- **Batch chromosome normalization:** `_canonicalize_known_chroms` now normalizes only unique chromosome names (one C++ call per unique name instead of per row), then applies the mapping vectorially via `Series.map`. ~50× faster on large interval sets.
- **Vectorized dense pileup in `gtrack_import_mappedseq`:** Replace per-coordinate Python loops with NumPy-based duplicate detection, vectorized bin assignment, and `np.add.at` accumulation. Replace per-bin `dict.append` row building with `np.arange`/`np.concatenate`. ~22× faster row building.
- **Cached chromosome normalization during SAM parsing:** Per-read `pm_normalize_chroms` calls are now cached so each unique chromosome string is normalized only once.
- **Removed redundant DataFrame copy** in `gtrack_create_dense`.

### Features

- **`gtrack_create_dense_direct`:** New function that writes Misha dense track binary files directly, bypassing the C++ bridge. Supports `reload=False` for batch creation (call `gdb_reload()` once after many tracks). Inspired by borzoi_finetune's ~100× faster direct-write approach for multi-track workloads.

## v0.1.6 (2026-02-17)

### Documentation

- Replace the docs favicon with an icon-only transparent asset (no `pymisha` wordmark text) and configure MkDocs to use it.
- Re-export the docs logo with transparent background and cleaner edges while reducing file size from 5.2MB to ~3.6MB.

## v0.1.5 (2026-02-17)

### Features

- Add `gdb_export_fasta` for efficient full-database genome export to FASTA with streaming I/O for indexed and per-chromosome database formats, line wrapping, chunked reads, overwrite guard, and optional temporary `groot` switching.

### Bug fixes

- Fix `gtrack_liftover` indexed-source detection to ignore non-file entries (for example `vars/`), ensuring indexed-only source tracks are parsed from `track.idx`/`track.dat` correctly.

### Tests and benchmarks

- Add tests for `gdb_export_fasta` covering chunking/wrapping parity, overwrite behavior, root restoration, and per-chromosome `chr` prefix fallback.
- Make Python-vs-R benchmark comparison fair by forcing single-process R timing in benchmark helper (`options(gmax.processes = 1)`), and add a new large-database multiprocess benchmark for `gsummary`.

## v0.1.4 (2026-02-16)

### Documentation

- Add a concise "Misha Basics (Short Guide)" tutorial focused on core concepts: tracks, intervals, iterator policies, virtual tracks (including `sshift`/`eshift`), and PWM basics with examples from the bundled example DB.
- Add the new basics tutorial to MkDocs navigation under Tutorials.

## v0.1.3 (2026-02-15)

### Features

- **2D extraction parity:** Added 2D support for arithmetic expressions, virtual-track expressions, named 2D interval-set scopes in extraction/screening, and 2D iterator intervals from track-name iterators.
- **Intervals utilities:** Added `gintervals_is_bigset` API and exported it from the public package namespace.

### Bug fixes

- **Value-based virtual tracks:** Fixed DataFrame-source handling for interval-only functions, multi-chrom behavior, overlap validation by function class, and Python fallback parity for `nearest` and position reducers.
- **Filtered value semantics:** Fixed filtered value-based `avg` to use overlap-length weighting and aligned empty-bin behavior for reductions.
- **PWM spatial validation:** Enforced positive finite `spat_factor` and positive integer `spat_bin` at vtrack creation.
- **2D range clipping:** Added 2D support in `gintervals_force_range`.

## v0.1.2 (2026-02-15)

### Features

- **global.percentile vtracks:** Python-side support for `global.percentile`, `global.percentile.min`, and `global.percentile.max` virtual track functions.
- **Sparse vtrack C++ fast path:** Forward-scan cursor for `avg`/`sum`/`min`/`max`/`size`/`exists` reducers on sparse tracks, replacing per-interval generic reducer flow.

### Infrastructure

- **Conda packaging:** Automated conda package builds on release (Python 3.10–3.12 × NumPy 1.26/2.0/2.1 × Linux/macOS). Install via `conda install -c aviezerl pymisha`.

### Bug fixes

- Fix vtrack cache key to include DB root, avoiding cross-DB cache collisions.

## v0.1.1 (2026-02-14)

### Performance

- **Phase 1 optimizations:** Reduce BufferedFile default buffer (2MB → 128KB) for multitask workloads, cache per-chromosome CHROM strings to avoid per-row `PyUnicode_FromString`, skip `fseek` for sequential fixed-bin reads, add reducer fast-path in fixed-bin to skip unused function bookkeeping, stream sparse overlaps lazily instead of materializing all upfront.
- **Phase 2 optimizations:** Add basic-only sparse fast path in `calc_vals` (tight loop for avg/sum/min/max when no position/stddev/sample needed), replace `dynamic_cast` with `static_cast` in per-row hot loop, skip CHROM/START/END array population when expressions don't reference them, reuse scratch buffers in fixed-bin multi-bin path, eliminate extra copy in sparse track loading.
- Combined effect: 13–21% speedup across extraction workloads.

### Documentation

- Migrate docs from Sphinx/Furo to MkDocs Material.
- Port R misha vignettes to pymisha docs.
- Add pymisha logo and favicon.

## v0.1.0 (2026-02-13)

Initial public release.

### Core functionality

- **Track operations:** `gextract`, `gscreen`, `gsummary`, `gquantiles`, `gdist`, `glookup`, `gpartition`, `gsample`, `gcor` with C++ streaming backends.
- **Track creation:** `gtrack_create`, `gtrack_create_dense`, `gtrack_create_sparse`, `gtrack_modify`, `gtrack_smooth`, `gtrack_lookup`, `gtrack_create_pwm_energy`.
- **2D tracks:** `gtrack_2d_create`, `gtrack_2d_import`, `gtrack_2d_import_contacts`, 2D extraction, `gintervals_2d_band_intersect`.
- **Interval operations:** Union, intersection, difference, canonicalization, neighbors (k-nearest, directional), annotation, normalization, random generation, mark overlaps, mapply, import genes.
- **Virtual tracks:** 30+ aggregation functions, filtering with mask support, iterator shifts, 2D iterators.
- **Statistical analysis:** `gsegment` (Wilcoxon-based segmentation), `gwilcox` (sliding-window Wilcoxon), `gbins_summary`, `gbins_quantiles`, `gcis_decay`.
- **Liftover:** `gintervals_load_chain`, `gintervals_as_chain`, `gintervals_liftover`, `gtrack_liftover` with full overlap policy support.
- **Sequence analysis:** `gseq_extract`, `gseq_kmer`, `gseq_kmer_dist`, `gseq_pwm`.
- **Genome synthesis:** `gsynth_train`, `gsynth_sample`, `gsynth_random`, `gsynth_replace_kmer`, `gsynth_bin_map`, `gsynth_save`, `gsynth_load`.
- **Database management:** `gdb_init`, `gdb_create`, `gdb_create_genome`, `gdb_create_linked`, `gdb_convert_to_indexed`, `gdb_info`, `gdb_reload`, dataset and directory management.
- **Track management:** List, info, attributes, variables, import (BED, WIG, BigWig, TSV), copy, move, remove.

### R misha compatibility

- 123 of 145 R misha exports covered with compatible on-disk formats.
- Full database interoperability: tracks and interval sets created by either R misha or PyMisha are readable by both.

### Not yet implemented

- Track arrays (`gtrack.array.*`, `gvtrack.array.slice`).
- Legacy 2D format conversion (`gtrack.convert`).
