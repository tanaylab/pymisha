# Parity Notes

PyMisha targets full functional parity with R misha. Nearly all of R's public
API is covered, with C++ backends for the heavy paths (track extraction, the 2D
quadtree scanner and its iterators, liftover, SAM import, array tracks, virtual
tracks). This page lists the **remaining divergences** - everything not on it
should behave as in R; if you find a difference that isn't documented here,
please file an issue.

Argument names follow R's with dots turned into underscores
(`include.lowest` becomes `include_lowest`, `intervals.set.out` becomes
`intervals_set_out`). The exceptions are listed under
[Arguments](#arguments).

## Argument shape: `gextract` does not take R's `...` call shape

R misha's `gextract` is defined as `gextract(..., intervals = NULL, iterator =
NULL, ...)`: any number of leading *unnamed* arguments are track expressions,
and `intervals`/`iterator` are matched afterward. R's own docs use this shape
directly, e.g. `gextract("dense_track", "sparse_track", intervals)` for two
expressions.

PyMisha's `gextract` instead takes a single fixed `expr` argument (a string or
a list of strings) followed by fixed `intervals=` / `iterator=` arguments:
`gextract(expr, intervals=None, iterator=None, ...)`. Porting R's shape
literally does **not** work:

```python
# WRONG - looks like R, runs, returns a result with no error:
pm.gextract("dense_track", "sparse_track", my_intervals)
```

This binds `"sparse_track"` to pymisha's `intervals` argument and `my_intervals`
to `iterator`, instead of evaluating two expressions over `my_intervals`. It
does not raise, because a bare track (or virtual-track) name is itself a
valid value for `intervals` in pymisha: it means "use that track's own
defined intervals as the scope", as in R. So the call above silently drops the
second expression and rescopes to `"sparse_track"`'s own domain. A deliberate
track-name-as-scope call looks identical to the accidental case, so no check
on the argument value can catch this.

The correct pymisha form passes multiple expressions as a **list**, with the
scope given by keyword:

```python
# RIGHT:
pm.gextract(["dense_track", "sparse_track"], intervals=my_intervals)
```

`gextract_matrix` has the same fixed `expr` where R's `gextract.matrix` is
variadic; there an R-shaped call raises, because its `iterator` must be a bin
size. `giterator_intervals_2d`, which R does not have, takes the same fixed
`expr` as `gextract`. The other functions that
are variadic in R take Python's `*args` in the same place and port directly:
`gdist`, `gbins_summary`, `gbins_quantiles`, `gcor`, `glookup`, `gtrack_lookup`,
`gintervals_mapply`, `gintervals_rbind`, `gsynth_train`,
`gtrack_array_import` and `gtrack_ls` (its name patterns). `gscreen`, `gsummary`, `gquantiles` and
`giterator_intervals` take a single `expr` in R too.

## Opening a database: `.db.cache`

R misha keeps the list of a database's tracks and interval sets in
`<groot>/.db.cache` and reads it at `gsetroot()` / `gdb.init()` and
`gdb.reload(rescan = FALSE)` unless `rescan = TRUE` is given or a dirty flag
marks it stale. PyMisha reads and writes the same file, and marks it dirty as
R does (`.db.cache.dirty.<token>`, and `.db.cache.dirty` for R versions before
5.16) whenever it creates, removes or renames a track or interval set. The
differences:

- PyMisha reads `.db.cache` only when `<groot>/.db.cache.stamps`, a file of
  its own, shows that no directory under `tracks/` changed since the cache was
  written. A track added or removed by hand is therefore listed at the next
  `gdb_init` or `gsetroot`, where R keeps serving the cache until a rescan.
  A database root that cannot be written is scanned at each open, unless a
  session that could write it left valid stamps.
- `gdb_reload()` always rescans and takes no `rescan` argument: nothing
  corresponds to R's `gdb.reload(rescan = FALSE)`. `gsetroot(rescan=True)`
  rescans whatever the cache shows. `gdb_mark_cache_dirty()` rescans at once
  in the session and then writes the dirty flags, where R only writes them.
- `gdb_init(path, userpath=None)` is not R's `gdb.init(groot, dir, rescan)`:
  its second argument is a separate root for new tracks, not a working
  directory, so `pm.gdb_init(groot, "subdir")` silently uses `subdir` as that
  root. For R's `gdb.init(groot, dir)` call `pm.gsetroot(groot, "subdir")`
  (`dir=` is also accepted). The user root, which R does not have, is always
  scanned.
- `gdb_init_examples(copy=True)` copies the example database into a new
  temporary directory; it has no `dir` argument and does not read
  `MISHA_EXAMPLES_DIR`.

## Chromosome names: aliases of `chrom_aliases.tsv`

Both packages resolve chromosome names through the built-in aliases (the `chr`
prefix added or dropped, and `M`, `MT` and `chrM` for the mitochondrial contig)
and through the rows of `<groot>/chrom_aliases.tsv`, which `gdb_build_genome`
writes for NCBI genomes and `gdb_install_intervals` extends for NCBI and UCSC
hub genomes. R misha resolves the aliases of the file only where it
normalizes names in R (`gintervals`, `gintervals.2d`, `gextract` with
`intervals_join = "intervals"`, the interval-set imports,
`gintervals.load(chrom = )`, ...); its C++ functions (`gextract` or `gscreen`
of a data frame, the interval operations, track creation and import, chain
targets in liftover) reject them as unknown chromosomes, although its import
error points to the file. PyMisha resolves them in every function, as it
resolves the built-in aliases (`1` for `chr1`). R reads the file when the
database is opened and warns about a malformed one there; PyMisha reads it
when a name first needs it, and warns then, in its own words.

## Arguments

### Named differently

These only matter for calls that pass the argument by name.

| R | pymisha |
|---|---|
| `vtrack` (`gvtrack.create`, `gvtrack.info`, `gvtrack.rm`, `gvtrack.iterator`, `gvtrack.filter`, ...) | `vtrack_name` |
| `filter` (`gvtrack.create`, `gvtrack.filter`, `gintervals.random`) | `mask` (`filter=` is also accepted) |
| `gintervals(strands=)` | `strand=` |
| `gintervals.exists(intervals.set=)`, `gintervals.path(intervals.set=)` | `name=` |
| `gintervals.save(intervals.set.out=)` | `intervals_set=` |
| `gintervals.neighbors.upstream` / `.downstream` / `.directional` (`query_intervals=`, `target_intervals=`) | `intervals1=`, `intervals2=` |
| `gintervals.mapply(FUN=)` | `func=` |
| `gtrack.array.set_colnames(names=)` | `colnames=` |
| `gdb.init(groot=)` | `path=` |
| `gdb.create(format=)` | `db_format=` (`format=` is also accepted) |
| `gsetroot(dir=)` | `subdir=` (`dir=` is also accepted) |
| `gdir.create(showWarnings=)` | `show_warnings=` |
| `useBytes` (`gtrack.ls`, `gintervals.ls`, `gvtrack.ls`, `gtrack.var.ls`) | `use_bytes=` |
| `gsynth.save(file=)`, `gsynth.load(file=)` | `path=` |
| `gsynth.convert(input_file=, output_file=)` | `input_path=`, `output_path=` |
| `gsynth.sample` / `gsynth.random` / `gsynth.replace_kmer` (`output_path=`) | `output=` |
| `gcor(expr1, expr2, ...)` | `gcor(*exprs)` |
| `gwith.db(groot, code)`, `gwith.vtracks(code)` | context managers: `with pm.gwith_db(groot):`, `with pm.gwith_vtracks():` |

Indices are 0-based where R's are 1-based: `gextract_windows`'s `count_track`
(default 0, the first track, as R's 1) and column numbers in the `slice` of
`gtrack_array_extract` and `gvtrack_array_slice`.

### In a different order

| R | pymisha | an R-ordered call |
|---|---|---|
| `gintervals.save(intervals.set.out, intervals)` | `gintervals_save(intervals, intervals_set)` | raises |
| `gintervals.ls(pattern, db, ignore.case)` | `gintervals_ls(pattern, ignore_case, db)` | takes the database path as `ignore_case`, without an error |
| `ggenome.transplant(intervals, source_genome, target_genome, output)` | `ggenome_transplant(intervals, source_genome, output, *, target_genome=None)` | raises |

Some functions take their optional arguments by keyword only, where R also
takes them by position; an R call that passes them by position raises
`TypeError`: `ggenome_implant` and `ggenome_transplant` after `output`,
`gsynth_sample` after `output`, `gsynth_random` (all of them),
`gsynth_replace_kmer` and `gsynth_score` after their first two,
`gsynth_save` and `gsynth_convert` (`compress`), `gdb_build_genome` after
`name`, `gdb_install_intervals` after `source`, `gdb_install_gc_track`
(`overwrite`), `gdb_convert_to_indexed` (`threads`),
`gintervals_import_bed`, `gintervals_import_gff` and `gintervals_import_vcf`
after `file`, `gseq_extract` and `gseq_onehot` (`mask`), `gseq_pwm_edits`
after `score_thresh`, and `gpileup` (`triangle`, `reduce`). So are the
`band` and `intervals_set_out` of `gscreen`, `gsummary`, `gquantiles`,
`gpartition`, `gintervals_summary` and `gintervals_quantiles`, and
`gscreen`'s `iterator`.

### Missing or treated differently

- **`band` with 1D intervals.** `gsummary`, `gquantiles`, `gscreen`,
  `gpartition`, `gintervals_summary`, `gintervals_quantiles` and the other
  functions that take `band` raise `band parameter is only supported with 2D
  intervals` when the scope is 1D; R ignores `band` there.
- **`gvtrack_create` has no `dim`.** Set it with
  `gvtrack_iterator(vtrack_name, dim=...)`. So `sshift` and `eshift` are its
  5th and 6th arguments, R's 6th and 7th.
- **Name patterns.** The patterns of `gtrack_ls`, `gintervals_ls`,
  `gvtrack_ls` and `gtrack_var_ls` are Python regular expressions searched in
  the name, close to R's `perl = TRUE`. R's default dialect (POSIX extended,
  with classes such as `[[:digit:]]`) is not read, and `perl=` is accepted but
  changes nothing. `ignore_case`, `fixed` and `use_bytes` work as R's
  `ignore.case`, `fixed` and `useBytes`.
- **`gtrack_ls` filters.** In attribute filters every underscore of the
  keyword becomes a dot (`created_by=` filters on `created.by`), so an
  attribute whose name holds an underscore cannot be filtered on.
- **Where R misha fails.** `gtrack_info(validate=True)` checks the index of a
  2D indexed track as a 2D index; R reads every index as a 1D one and fails on
  it. `gtrack_array_extract(intervals_set_out=)` with no interval holding
  values saves an empty set, as `gextract(intervals_set_out=)` does; R fails
  there and leaves no set.
- **`gintervals_2d_union`** of two empty sets returns None, where R returns
  an empty data frame.
- **`gintervals_to_mat` / `gintervals_from_mat`** use a DataFrame indexed by
  the intervals (a `MultiIndex`) instead of R's `intervs_mat` matrix with the
  intervals in an attribute. `gintervals_from_mat` has no `intervals=` for a
  plain matrix, cannot invert `gintervals_to_mat(labels=False)` (R still can),
  and does not restore an `intervalID` column.
- **`gintervals_is_bigset`** is True for every set saved in the big
  (directory) format; R's `gintervals.is.bigset` is TRUE only when such a set
  is also too large to load (over `gmax.data.size`). For a name that is not
  an interval set it returns False, where R raises.
- **`gcompute_strands_autocorr`** gives correlations of 0 where one strand's
  coverage has no variance; R divides by zero there (NaN or an infinite
  value).
- **`ggenome_implant`** takes a single string `donor` as a database root
  always; R takes it as the sequence of a single interval when it is not a
  directory. It creates the output's directory when it is missing (R
  raises).

### Different defaults

| function | R | pymisha |
|---|---|---|
| `gtrack_2d_convert_to_indexed(remove_old=)` | `FALSE` (keeps the per-pair files) | `True` (removes them) |
| `ggenome_implant(create_trackdb=)`, `ggenome_transplant(create_trackdb=)` | `TRUE` | `False` |
| `gdb_build_genome(sets=)` | genes, rmsk, cgi, cytoband | none (sequence only) |
| `gdb_build_genome(gtf_priority=)`, `gdb_install_intervals(gtf_priority=)` | ncbiRefSeq, bestRefSeq, ensGene, augustus, xenoRefGene | ncbiRefSeq, refGene, ensGene, augustus, xenoRefGene |

## Genome building: other UCSC files

For `ucsc` recipes `gdb_install_intervals` (and `gdb_build_genome` with
`sets=`) downloads other files than R does, so the installed sets can differ
in content: gene models from the GTF files in `bigZips/genes/` (by
`gtf_priority`) where R reads the `ncbiRefSeq` and `ncbiRefSeqLink` tables of
`database/`; repeats from the RepeatMasker output `bigZips/<assembly>.fa.out.gz`
where R reads `database/rmsk.txt.gz`; and chromosome aliases from
`bigZips/<assembly>.chromAlias.txt`, which R does not fetch for this source.

## Partially covered

- **COMPUTED 2D tracks.** PyMisha **reads** COMPUTED tracks backed by
  `AreaComputer2D` / `TestComputer2D` (`gextract`, `gsummary`, `gquantiles`,
  `gscreen`), parsing the COMPUTED file format and recomputing the
  per-rectangle value on a query/band mismatch as R does. **Not** supported:
  the Hi-C normalization computers `PotentialComputer2D` /
  `TechnicalComputer2D`, and *creating* COMPUTED tracks (R exposes no public
  creation API either - the [shaman](https://github.com/tanaylab/shaman) Hi-C
  tool uses plain 2D tracks).

- **`gtrack.convert`** (legacy 2D format upgrade). Reading or upgrading the
  obsolete `OLD_RECTS1/2` / `OLD_COMPUTED1/2/3` trackdb formats is not
  implemented; the error message directs you to R misha's `gtrack.convert`. No
  misha version has written these formats in years.

## Not yet implemented

- **C++ `gtrack.import` for BED / tab.** These are parsed in Python (with
  pandas' reader) today; results match R but the throughput gap shows on
  multi-GB inputs. (BigWig, with misha's own reader, WIG / BedGraph, liftover,
  SAM `gtrack.import_mappedseq`, 2D extraction and the array/virtual-track
  paths already run in C++.)

- **R `gtrack.var` ASCII and native-binary serialize formats** (headers `A\n`
  and `B\n`). PyMisha reads R's XDR binary format, uncompressed or compressed
  as `saveRDS` compresses it (gzip, bzip2 or xz), via its native reader, and
  raises on the others. Workaround: re-write with
  `serialize(value, con, ascii = FALSE)` (or `saveRDS`) in R. The same reader
  loads a `gsynth.model` saved with `saveRDS` (`gsynth_load`).

## Data-shape differences

- **`chrom` column dtype.** PyMisha writes the `chrom` / `chrom1` / `chrom2`
  column of a saved interval set as **character**; R misha writes a **factor**
  whose levels are the genome's full `ALLGENOME` chromosome set. R reads the
  character form fine on every path we exercise, but code that relies on
  `levels()` or on factor codes will see the difference.

- **When a missing `pssm` is reported.** R misha rejects a PWM virtual track
  without a `pssm` at `gvtrack.create()`; PyMisha accepts the call and raises
  when the virtual track is first evaluated, with its own message. This applies
  to every `pwm*` function. Unrecognised *parameter names* are rejected at
  creation time in both.

## Numerical reproducibility

- **Randomized functions** (`gintervals_random`, `gsample`, `gsynth_random`,
  "sample" virtual tracks, ...) draw from NumPy's RNG, not R's. A given seed
  produces a valid, correctly distributed result, but not the same draws as R
  for the same seed. Functions with a `seed` argument use it; the others draw
  from NumPy's global generator, so `numpy.random.seed(...)` makes a run
  reproducible, as R's `set.seed()` does.

## Not planned (R-specific or supplanted)

- **`gcluster.run`**: R-specific SGE/PBS wrapper. Python users drive their own
  schedulers (snakemake, nextflow, dask, ...).

- **`gwget`**: R wget shim. PyMisha downloads via Python's stdlib HTTP, so the
  shim is unnecessary.

- **`gdb.install_gff3_converter` / `gdb.install_gtf_converter`**: these
  install UCSC's `gff3ToGenePred` / `gtfToGenePred` binaries. PyMisha parses
  GFF/GTF natively (`pymisha/genome/_gtf.py`), so the converters are not
  needed.

## How parity is verified

The `tests/r_parity` suite is what actually checks this page's claims: it runs
PyMisha's equivalent of each R `expect_regression` call against R misha's own test
database and compares to R's frozen `.rds` baselines.

**It runs only on lab infrastructure, and CI does not run it.** It needs R misha's
test database and its baseline store (about 24 GB), both on lab NFS, and skips
itself when they are absent - which is every GitHub CI job. A green CI run means
the unit tests, linting and type checks passed; it is not evidence that parity
holds. Run the suite before releasing:

```bash
pytest tests/r_parity -q          # lab hosts only
```

Set `PYMISHA_R_TESTDB` and `PYMISHA_R_SNAPSHOT_DIR` if either lives somewhere
other than its default path.
