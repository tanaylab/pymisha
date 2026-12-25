# PyMisha User Manual

**PyMisha** is designed to help users efficiently analyze genomic data from various experiments. The data must be stored in a *Genomic Database* in a specific format described in this document. This manual also covers fundamental concepts such as *track expressions*, *iterators*, and more.

## Genomic Database

A Genomic Database starts with a *root* (also frequently referred to as *GROOT*), i.e., a top directory containing certain subdirectories and files. A new database can be created using `pm.gdb_create_genome()` and `pm.gdb_create()` functions. This is the easiest way to do it -- see the "Genomes" guide for more details. One can also build a database manually by generating all the necessary components described below.

Before the data in a Genomic Database can be accessed, you must establish a connection with it by calling `pm.gdb_init()`:

```python
import pymisha as pm

pm.gdb_init("/path/to/genomic_db")
```

To use the built-in example database:

```python
pm.gdb_init_examples()
```

A valid Genomic Database should contain the following files and subdirectories:

- `chrom_sizes.txt` -- a file containing the list of chromosomes and their sizes.
- `tracks/` -- a directory that serves as a repository for all *tracks* and *interval sets*. May contain subdirectories.
- `pssms/` -- a directory containing PSSM sets (PSSM data and PSSM key files).
- `seq/` -- a directory containing full genomic sequences.

!!! note
    The `pssms/` and `seq/` directories are optional and are required only by a subset of functions in the package.

### Dataset API

PyMisha supports working with multiple data sources through the Dataset API. This is useful when you want to combine a shared read-only reference database with a user-specific database for custom tracks, or when working with multiple data sources that share the same genome.

#### Working Database vs Datasets

The Dataset API distinguishes between:

1. **Working Database**: Set via `pm.gsetroot()`, this is your primary, writable database where new tracks and intervals are created.
2. **Loaded Datasets**: Added via `pm.gdataset_load()`, these are read-only data sources that provide additional tracks and intervals.

```python
# Set your working database
pm.gsetroot("/data/my_project")

# Load additional datasets
pm.gdataset_load("/shared/ucsc_annotations")
pm.gdataset_load("/shared/encode_chipseq")

# List all sources (working db + loaded datasets)
pm.gdataset_ls()

# Get detailed information
pm.gdataset_info("/shared/ucsc_annotations")
```

**Key points:**

- All sources must have identical `chrom_sizes.txt` files (same genome assembly).
- The working database is used for `seq/` and `chrom_sizes.txt` access.
- Tracks and intervals are aggregated from all sources.
- New tracks are created in the working database only.

#### Track Resolution and Collision Handling

By default, loading a dataset with tracks that already exist will raise an error:

```python
# If working_db has "my_track" and dataset1 also has "my_track":
pm.gdataset_load("dataset1")
# ValueError: Cannot load dataset with collisions. Use force=True to override.
# tracks already exist: ['my_track']
```

Use `force=True` to allow collisions, with clear precedence rules:

```python
# Working database always wins over datasets
pm.gdataset_load("dataset1", force=True)

# For dataset-to-dataset collisions, later-loaded wins
pm.gdataset_load("dataset2", force=True)

# Check which source provides a track
pm.gtrack_dataset("my_track")
```

#### Cross-Database Track Expressions

Track expressions seamlessly combine tracks from different sources:

```python
pm.gsetroot("/data/my_project")
pm.gdataset_load("/shared/annotations")

# Extract tracks from different sources in a single call
result = pm.gextract(
    ["my_track", "annotation_track"],
    pm.gintervals(1, 0, 10000),
    iterator=100,
)

# Use track expressions across sources
normalized = pm.gextract(
    "my_track - annotation_track",
    pm.gintervals(1, 0, 10000),
    iterator=100,
)

# Access track attributes from any source
pm.gtrack_attr_get("my_track", "description")
pm.gtrack_attr_get("annotation_track", "description")
```

Virtual tracks can reference source tracks from any loaded source:

```python
# Create virtual tracks from different sources
pm.gvtrack_create("vt_signal", "my_track", "avg")
pm.gvtrack_create("vt_annotation", "annotation_track", "avg")

# Combine them in expressions
pm.gextract("vt_signal / vt_annotation", pm.gintervals(1, 0, 10000))
```

#### Querying Track and Interval Sources

Use `pm.gtrack_dataset()` and `pm.gintervals_dataset()` to find which source contains a track or interval set:

```python
# Single track -- returns source path
pm.gtrack_dataset("my_track")

# Intervals
pm.gintervals_dataset("my_intervals")
```

Filter track and interval listings by source:

```python
# List tracks matching a pattern
pm.gtrack_ls("chip_*")

# List intervals
pm.gintervals_ls()
```

#### Creating and Sharing Datasets

Use `pm.gdataset_save()` to create a dataset from selected tracks and intervals:

```python
pm.gsetroot("/data/my_project")

# Create a dataset with selected tracks and intervals
pm.gdataset_save(
    path="/shared/my_chipseq_dataset",
    description="ChIP-seq tracks for H3K4me3 and H3K27ac",
    tracks=pm.gtrack_ls("chip_*"),  # Pattern matching
    intervals=["peaks_h3k4me3", "peaks_h3k27ac"],
)
```

Get information about a dataset:

```python
pm.gdataset_info("/shared/my_chipseq_dataset")
# Returns: description, author, created date, track/interval counts, genome hash
```

#### Creating a Linked Database

Use `pm.gdb_create_linked()` to create a lightweight database that links to a parent database's `seq/` directory and `chrom_sizes.txt` file:

```python
# Create linked database with symlinks to parent's seq and chrom_sizes
pm.gdb_create_linked("~/my_db", parent="/shared/hg38")

# Use as your working database
pm.gsetroot("~/my_db")

# Load datasets from the parent
pm.gdataset_load("/shared/hg38")

# Create your own tracks
pm.gtrack_create("my_analysis", "Analysis results", "reference_track * 2")
```

This avoids duplicating large sequence files while allowing you to maintain your own tracks.

#### Unloading Datasets

Remove loaded datasets from the namespace:

```python
# Unload a dataset (tracks/intervals become unavailable)
pm.gdataset_unload("/shared/annotations")

# Safe to call even if not loaded (no error by default)
pm.gdataset_unload("/nonexistent/path")
```

With `validate=True` it raises `ValueError` for a dataset that is not loaded.

When unloading datasets that had track collisions (loaded with `force=True`), shadowed tracks are restored with proper precedence: working database first, then datasets in load order.

#### Moving and Copying Tracks

Use `pm.gtrack_mv()` to rename a track or move it within the same database:

```python
# Rename a track
pm.gtrack_mv("old_name", "new_name")

# Move to a different namespace (directory)
pm.gtrack_mv("analysis.track1", "results.track1")
```

Use `pm.gtrack_copy()` to create a copy of a track:

```python
# Copy a track within the same database
pm.gtrack_copy("source_track", "copy_track")

# Copy from a loaded dataset to the working database
pm.gsetroot("/data/my_project")
pm.gdataset_load("/shared/annotations")
pm.gtrack_copy("annotation_track", "my_local_copy")  # Copy to working db
```

!!! note
    `pm.gtrack_mv()` only works within the same database. To move a track between databases, use `pm.gtrack_copy()` followed by `pm.gtrack_rm()`.

#### Backward Compatibility

Single-database usage works exactly as before:

```python
pm.gsetroot("single_database")   # Works unchanged
pm.gdb_init("single_database")   # Equivalent, also works
```

### Database Directory Structure

An example of a Genomic Database file structure:

```
hg38/                          <- Genomic Database root directory
   chrom_sizes.txt
   .ro_attributes               <- List of read-only attributes
   pssms/                       <- (optional)
      motif1.data                  <- pssm data file
      motif1.key                   <- pssm key file
      mypssm.data
      mypssm.key
   seq/                         <- (optional)
      genome.seq                   <- indexed format: single sequence file
      genome.idx                   <- indexed format: index file
      OR
      chr1.seq                     <- per-chromosome format: separate files
      chr2.seq
      chr3.seq
   tracks/
      tss.interv                   <- small intervals set = tss
      big_data.interv/             <- big intervals set (per-chromosome format)
         .meta                        <- summary of the intervals set
         chr1                         <- chrom files
         chr5
      indexed_intervals.interv/    <- big intervals set (indexed format)
         intervals.dat                <- consolidated interval data
         intervals.idx                <- index file
      rpt.track/                   <- track = rpt (per-chromosome format)
         .attributes                  <- track attributes (optional)
         .attributes.lock             <- held while the attributes are changed
         chr1                         <- chrom files
         chr2
         chr3
         vars/                        <- track variables (optional)
             myresult                    <- track variable
      indexed_track.track/         <- track (indexed format)
         track.dat                    <- consolidated track data
         track.idx                    <- index file
         .attributes                  <- track attributes (optional)
         vars/                        <- track variables (optional)
      test/
         intervals1.interv            <- intervals = test.intervals1
         track1.track/                <- track = test.track1
            .attributes
            chr1
            chr2
            chr3
      savta/
         fourC.track/                 <- track = savta.fourC
            chr1
            chr2
            chr3
```

## File Formats

### `chrom_sizes.txt`

The `chrom_sizes.txt` file must be located under the root directory of the Genomic Database. It lists the chromosomes and their sizes. The chromosome name appears in the first column, the size in the second. Chromosome names should appear **without** the "chr" prefix. The two columns are separated by a tab character.

Example:

```
1    247249719
2    242951149
3    199501827
X    154913754
Y    57772954
```

### `chrom_aliases.tsv`

An optional file under the root directory that gives other names of the chromosomes, read as R misha reads it. Every function that takes a chromosome name accepts an alias of the file as the chromosome: `pm.gintervals("NC_000001.11", 0, 5)` is `chr1 0 5`. `gdb_build_genome` writes it for NCBI genomes, and `gdb_install_intervals` extends it for NCBI and UCSC hub genomes; it can also be written by hand.

The file is tab separated, with a header line that names the columns. Each row maps the name in its `alias` column to the chromosome in its `canonical` column; the `source` column says where the name comes from:

```
canonical	alias	source
chr1	NC_000001.11	refseq
chr1	CM000663.2	genbank
```

R misha's NCBI builds before 5.6.30 wrote a wide file instead, with a `canonical` column and any of the alias columns `refseqAccession`, `genbankAccession`, `sequenceName` and `chrName` (an earlier one of these wins when two rows give the same name); it is read too. A canonical name is the chromosome's name in the database (in a per-chromosome database, the name with the `chr` prefix of its files); a row of another chromosome is ignored. A chromosome's own name and its built-in aliases (`1` for `chr1`, `M`, `MT` and `chrM`) cannot be taken by the file, and when two rows give the same alias the first wins. Fields are read as R's `data.table::fread` reads them: spaces around a field are dropped, and a field may be quoted, also over several lines. Lines end with `\n` or `\r\n`, or with `\r` alone in a file whose first line ends so. The rows end at a blank line or at a line with another number of fields than the header, with a warning.

The file is read when a name is first met that is neither a chromosome nor a built-in alias, so it does not slow opening a database (a file of 23 million rows takes about 15 seconds to read). `gdb_init` reads it again after it changes.

### Seq Files

Genomic sequences are stored in the `seq/` directory. Two formats are supported.

#### Indexed Format (Recommended)

The indexed format uses two files:

- `genome.seq` -- single binary file containing concatenated sequences for all contigs.
- `genome.idx` -- binary index mapping contig names to positions in `genome.seq`.

This format provides better performance and scalability, especially for genomes with many contigs. It is the default format created by `pm.gdb_create()`.

**Format Specifications:**

The `genome.idx` file has the following structure:

- **Header (24 bytes)**:
    - Magic number: `"MISHAIDX"` (8 bytes)
    - Index version: `uint32_t` (4 bytes, currently 1)
    - Number of contigs: `uint32_t` (4 bytes)
    - CRC64-ECMA checksum: `uint64_t` (8 bytes)

- **Entries** (one per contig):
    - Chromosome ID: `uint32_t` (4 bytes) -- alphabetical rank (0, 1, 2, ...)
    - Name length: `uint16_t` (2 bytes)
    - Name: UTF-8 string (not null-terminated)
    - Offset in genome.seq: `uint64_t` (8 bytes)
    - Sequence length: `uint64_t` (8 bytes)
    - Reserved: `uint64_t` (8 bytes, currently zeros)

All multi-byte integers are stored in little-endian byte order.

#### Per-Chromosome Format

Each contig has a separate `.seq` file containing its genomic sequence as a contiguous string of ASCII characters. Files are named `chrXXX.seq` where `XXX` is the contig name from `chrom_sizes.txt`.

Example of a short (25 base pairs) seq file:

```
ggtgaAGccctggagattcttatta
```

### Track Files

Tracks can be stored in two formats: **per-chromosome format** or **indexed format**.

#### Per-Chromosome Format

In the traditional per-chromosome format, each chromosome's track data is stored in a separate file within a track directory (e.g., `tracks/mytrack.track/chr1`, `tracks/mytrack.track/chr2`, etc.). This format works well for genomes with a small number of chromosomes.

#### Indexed Format (Recommended for Multi-Contig Genomes)

The indexed format consolidates all chromosome data into two files:

- `track.dat` -- single binary file containing concatenated track data for all chromosomes.
- `track.idx` -- binary index mapping chromosome IDs to positions in `track.dat`.

This format dramatically reduces file descriptor usage for genomes with many contigs (e.g., draft assemblies with thousands of scaffolds) and improves performance for parallel access.

**Format Specifications:**

The `track.idx` file has the following structure:

- **Header (36 bytes)**:
    - Magic number: `"MISHATDX"` (8 bytes)
    - Index version: `uint32_t` (4 bytes, currently 1)
    - Track type: `uint32_t` (4 bytes) -- 0=dense, 1=sparse, 2=array
    - Number of contigs: `uint32_t` (4 bytes)
    - Flags: `uint64_t` (8 bytes) -- bit 0 indicates little-endian
    - CRC64-ECMA checksum: `uint64_t` (8 bytes)

- **Entries** (24 bytes per contig):
    - Chromosome ID: `uint32_t` (4 bytes)
    - Offset in track.dat: `uint64_t` (8 bytes)
    - Data length: `uint64_t` (8 bytes)
    - Reserved: `uint32_t` (4 bytes, for future use)

All multi-byte integers are stored in little-endian byte order.

**Converting to Indexed Format:**

Existing per-chromosome tracks can be converted to indexed format using `pm.gtrack_convert_to_indexed()`:

```python
# Convert a track to indexed format
pm.gtrack_convert_to_indexed("my_track")

# Check track format
info = pm.gtrack_info("my_track")
print(info["format"])  # "indexed" or "per-chromosome"
```

**Supported Track Types:** Dense (fixed-bin), sparse, array, and 2D tracks can all use the indexed format (`gtrack_convert_to_indexed`, `gtrack_2d_convert_to_indexed`); interval sets too (`gintervals_convert_to_indexed` / `gintervals_2d_convert_to_indexed`). Virtual tracks are computed on the fly rather than stored on disk, so the format does not apply to them.

**Backward Compatibility:** The indexed format is fully transparent to all PyMisha functions. Both formats can coexist in the same database and are used identically in track expressions and analysis functions.

**Validation Limits:** To prevent issues with corrupted or malicious index files, the following limits are enforced:

- **Maximum contigs per index**: 20,000,000 (applies to genome.idx, track.idx, intervals.idx)
- **Maximum contig name length**: 1,024 bytes

#### Reading Track Files Ahead

A track file that is not in the operating system's page cache is read from the disk or the file server when a function first needs it, a few pages at a time. On a network file system each such read waits for a round trip, and for the file server's disks when it does not hold the data in its own cache.

Scans read ahead by themselves where they read scattered parts of a file. Before a scan reads a buffer of intervals, it asks the kernel for the pages that the buffer will read, of every track at once (`madvise` or `posix_fadvise` with `WILLNEED`), so that these reads go out together instead of one after another. This covers Dense tracks and `sum` and `avg` virtual tracks of Dense tracks read with an intervals iterator or a fixed-bin iterator (as `gextract_windows` and `ml.WindowDataset` read them), and the sequence that `gseq_extract`, `gseq_onehot` and `gextract_windows` read. Only the pages of the intervals are asked for, at most 64 MB a buffer, and a scan along a chromosome is left to the kernel's own read-ahead after its first two buffers. The values do not change. 2D tracks are asked for in the units their files are written in, chunks of about 160 KB that hold the nodes and the objects of one part of the chromosome pair: a chunk is asked for whole when a query first enters it, and a scan of all the objects of a region asks for up to 16 MB of the chunks that follow, never more than it has read so far. Other tracks and virtual track functions are read as before. `gextract_2d_to_npy` in up to 16 processes reads the track files of each chromosome ahead of it. The environment variable `PYMISHA_DISABLE_READAHEAD=1` turns this off.

`pm.gtrack_prefetch(tracks)` reads whole files of tracks ahead, with 32 threads by default, so that later reads are served from memory:

```python
pm.gtrack_prefetch(["atac.t_cell", "atac.b_cell"])            # every file of the tracks
pm.gtrack_prefetch(tracks, pm.gintervals(["chr1", "chr2"]))  # only these chromosomes
pm.gtrack_prefetch(tracks, pm.gintervals("chr8", 127e6, 129e6))
```

It covers Dense, Sparse, Array and 2D tracks in both formats. With intervals, a Dense track is read in the bins the intervals overlap (in blocks of 4 MB of the file), Sparse and Array tracks in the whole chromosomes the intervals touch, and a 2D track in the chromosome pairs of 2D intervals, or every pair of the chromosomes of 1D intervals. The function returns the number of bytes read and keeps none of them: the data stays in the page cache, which belongs to the machine, so it also serves forked workers and other sessions on the same machine, and nothing on other machines, until the system needs the memory. Tracks larger than the free memory of the machine push their own first parts out again.

When to use it, on tracks that have not been read on this machine lately:

- Before a scan along whole chromosomes, which reads one file at a time, page after page.
- Before work that reads more than a few hundred scattered intervals or windows of each track, such as an `ml.WindowDataset` epoch. In the runs below, `gtrack_prefetch` read a 400 MB track in about 1 s, and the scans' read-ahead took about 2 ms for each interval and track in one process.
- Not for fewer intervals: the read-ahead alone reads their parts in less time than the whole files take.
- It gains little when the file server still holds the files in its own cache.

Measured on hg38 over the lab's NFS, with Dense tracks of 400 MB each (binsize 32), new tracks or new windows for each cell so that neither this machine nor the file server had read them before, on a node shared with other jobs (`dev/benchmarks/bench_readahead_hg38.py`):

| | read-ahead off | read-ahead (default) | `gtrack_prefetch` + the call |
|---|---|---|---|
| `gextract` of 1,000 intervals of 300 bp as the iterator, 8 tracks, one process (2 runs) | 136 s, 110 s | 19.3 s, 15.5 s | |
| `ml.WindowDataset` batch of 4 windows of 196,608 bp (524,288 bp of sequence), 16 tracks, median of 8 | 1.2 s | 0.16 s | |
| `ml.WindowDataset` epoch, 1,024 windows of 2 kb, 5 tracks, no workers | 67.1 s | 12.0 s | 5.4 s + 0.7 s |
| the same, 16,384 windows, 16 workers | 22.8 s | 17.1 s | 3.9 s + 2.2 s |
| `gextract` of chr1 to chr3, `iterator=1000`, 5 tracks, one process | 23.7 s | 22.0 s | |

An earlier run, before the scans read ahead (`dev/benchmarks/bench_prefetch_hg38.py`): a `gextract` of the main chromosomes with `iterator=1000` over 5 such tracks took 82.9 s in one process and 12.3 s with multitasking, against 4.8 s of `gtrack_prefetch` and then 1.0 s and 0.7 s. Reading took 380 MB/s with 32 threads and 510 MB/s with 64, against 26 MB/s with one thread and 42 MB/s for `cat`. When the file server held the files in its own cache, the multitasking `gextract` took 1.8 s by itself, and 1.8 s + 0.3 s with the prefetch.

With every file in the page cache, the read-ahead costs a system call for each interval and track (about 0.5 µs) and for each window of sequence, and opens the sequence file of each chromosome once more per call. Measured: a `gextract` of 1,000 intervals over 8 tracks took 14.5 ms instead of 10.3 ms, an `ml.WindowDataset` epoch of 1,024 windows of 2 kb over 8 tracks 52 ms instead of 42 ms, a batch of 4 windows of 196,608 bp 17.5 ms instead of 17.1 ms, and a scan along chr1 the same.

### PSSM Set

Each *PSSM Set* consists of two files: *PSSM key* and *PSSM data*. The files should be named `XXX.key` and `XXX.data` accordingly, where `XXX` is the name of the PSSM set. Both files must be placed into the `pssms/` directory.

#### PSSM Key

The *PSSM Key* file describes PSSMs in the following tab-separated format:

| Column | Type | Description |
|--------|------|-------------|
| ID | Integer | Unique ID (referenced in PSSM Data file) |
| Sequence | String | PSSM sequence |
| Bidirectional | `0` or `1` | If `1`, energy is calculated on the complementary strand as well |

Example:

```
0    *************ATTAAT**************    1
1    *********A*ACACACACA*****A*******    1
2    *************AAAATGGC*G**********    1
3    *************ACTGCTTG************    1
```

#### PSSM Data

The *PSSM Data* file contains probability matrices for each PSSM key in the following tab-separated format:

| Column | Type | Description |
|--------|------|-------------|
| ID | Integer | Unique ID (must appear in PSSM Key file) |
| Position | Integer | Zero-based position in the range `[0, length(PSSM sequence)-1]` |
| Probability of 'A' | Numeric | Probability of 'A' in the range `[0, 1]` |
| Probability of 'C' | Numeric | Probability of 'C' in the range `[0, 1]` |
| Probability of 'G' | Numeric | Probability of 'G' in the range `[0, 1]` |
| Probability of 'T' | Numeric | Probability of 'T' in the range `[0, 1]` |

## Intervals

### 1D Intervals

A **1D interval** (one-dimensional interval) represents a genomic section. It is defined by `(chrom, start, end)` where `start` and `end` are genomic coordinates (`start < end`). The coordinates are zero-based, meaning the chromosome starts at coordinate 0. The end coordinate marks the last coordinate in the section plus 1. To represent a point in the genome at coordinate `X`, create an interval with `start=X` and `end=X+1`.

```python
# A single 1D interval: chr1:100-200
interval = pm.gintervals(1, 100, 200)

# Multiple intervals
intervals = pm.gintervals([1, 1, 2], [0, 500, 100], [300, 800, 400])
```

### 2D Intervals

A **2D interval** (two-dimensional interval) represents a rectangle in genomic space. It is defined by `(chrom1, start1, end1, chrom2, start2, end2)`, where `start1, start2, end1, end2` are start and end coordinates that mark the limits of a rectangle.

```python
# A single 2D interval
interval_2d = pm.gintervals_2d(1, 200, 800, 1, 100, 1000)
```

### Interval Sets

Multiple intervals can be combined into a table, known as an **interval set**. This table is represented as a pandas DataFrame. For 1D intervals, the DataFrame must have columns named `chrom`, `start`, and `end`. For 2D intervals, the columns must be `chrom1`, `start1`, `end1`, `chrom2`, `start2`, and `end2`.

Additional columns can be added to intervals, and some may be used by various functions. For instance, `pm.gintervals_neighbors()` uses the `strand` column if it is present in 1D intervals. Use `pm.gintervals()` and `pm.gintervals_2d()` to create 1D and 2D intervals, respectively.

Both 1D and 2D intervals are used throughout the package. Some functions manipulate them (union, intersect, etc.), others use them to limit a function's scope, and yet others perform calculations for each interval in the set.

### Whole-Genome Intervals

To get intervals covering the entire genome, use:

```python
# All 1D intervals (whole genome)
all_1d = pm.gintervals_all()

# All 2D intervals (all chromosome pairs)
all_2d = pm.gintervals_2d_all()
```

### Serializing Intervals, Big and Small Interval Sets

Interval sets can be saved in the Genomic Database. Use `pm.gintervals_save()` and `pm.gintervals_load()` to save or load an interval set, and `pm.gintervals_update()` to update/add/delete a certain chromosome from the set.

Internally, interval sets can be stored in two different formats: **small interval set** or **big interval set**. The specific format is chosen depending on the size of the interval set. Big format is selected for larger interval sets, while smaller sets are stored in the small format.

!!! note
    Saved interval sets in the small format can be seamlessly used in all functions and track expressions without the need to explicitly load them.

```python
# 'annotations' is an interval set saved in the Genomic Database
pm.gintervals_intersect("annotations", pm.gintervals(2))
```

Big interval sets can be used in many but not all functions. A notable exception is `pm.gintervals_load()`, which allows loading only a single chromosome (or a chromosome pair for 2D cases) of a big interval set.

#### Interval Set Storage Formats

Big interval sets can be stored in two formats: **per-chromosome format** or **indexed format**.

**Per-Chromosome Format:**
In this traditional format, intervals for each chromosome (or chromosome pair for 2D intervals) are stored in separate files within an interval set directory. For 1D intervals: `myintervals.interv/chr1`, `chr2`, etc. For 2D intervals: `myintervals.interv/chr1-chr2`, `chr1-chr3`, etc.

**Indexed Format (Recommended for Multi-Contig Genomes):**
The indexed format consolidates all chromosomes into two files, dramatically reducing file descriptor usage for genomes with many contigs.

**1D Intervals** use:

- `intervals.dat` -- binary file with concatenated interval data
- `intervals.idx` -- binary index file (36-byte header + 24 bytes per contig)

The `intervals.idx` file structure:

- **Header (36 bytes)**:
    - Magic: `"MISHAI1D"` (8 bytes)
    - Version: `uint32_t` (4 bytes)
    - Number of entries: `uint32_t` (4 bytes)
    - Flags: `uint64_t` (8 bytes) -- bit 0 indicates little-endian
    - CRC64-ECMA checksum: `uint64_t` (8 bytes)
    - Reserved: `uint32_t` (4 bytes)

- **Entries** (24 bytes per contig):
    - Chromosome ID: `uint32_t` (4 bytes)
    - Offset: `uint64_t` (8 bytes)
    - Length: `uint64_t` (8 bytes)
    - Reserved: `uint32_t` (4 bytes)

**2D Intervals** use:

- `intervals2d.dat` -- binary file with concatenated pair data
- `intervals2d.idx` -- binary index file (40-byte header + 28 bytes per pair)

The `intervals2d.idx` file structure:

- **Header (40 bytes)**:
    - Magic: `"MISHAI2D"` (8 bytes)
    - Version: `uint32_t` (4 bytes)
    - Number of entries: `uint32_t` (4 bytes)
    - Flags: `uint64_t` (8 bytes)
    - CRC64-ECMA checksum: `uint64_t` (8 bytes)
    - Reserved: `uint64_t` (8 bytes)

- **Entries** (28 bytes per pair):
    - Chromosome 1 ID: `uint32_t` (4 bytes)
    - Chromosome 2 ID: `uint32_t` (4 bytes)
    - Offset: `uint64_t` (8 bytes)
    - Length: `uint64_t` (8 bytes)
    - Reserved: `uint32_t` (4 bytes)

!!! note
    Only non-empty chromosome pairs are stored in the 2D index, avoiding O(N^2) space overhead.

**Converting to Indexed Format:**

```python
# Convert 1D interval set to indexed format
pm.gintervals_convert_to_indexed("my_intervals")

# Convert 2D interval set to indexed format
pm.gintervals_2d_convert_to_indexed("my_2d_intervals")

# Convert and remove old per-chromosome files
pm.gintervals_convert_to_indexed("my_intervals", remove_old=True)
```

All multi-byte integers are stored in little-endian byte order. The indexed format is fully backward compatible with all PyMisha functions.

## Tracks

A **Track** is a data structure that binds numeric data (floating-point values) to a genomic space (a set of genomic intervals). Track data is typically accessed through **track expressions**, which are widely used by various functions in the package.

Two fundamental types of tracks exist: **1D** and **2D**.

### 1D Track

A **1D track** (one-dimensional track) maps numeric values V_0, ..., V_n to non-overlapping 1D intervals. PyMisha supports three formats of 1D tracks: **Dense** (also called **Fixed Bin**), **Sparse**, and **Array**, a Sparse track with several named columns of values (`pm.gtrack_array_create()`, `pm.gtrack_array_import()`).

For a **Dense** track, the size of the genomic interval is always fixed and called the **bin size**. Numeric values are stored for all genomic intervals that cover the genome, although some values can be `NaN`. A Dense track file appears as a continuous chunk of values V_0, ..., V_n, where V_i maps to an interval `[binsize * i, binsize * (i+1))`. Dense track files do not store interval coordinates, allowing them to represent large amounts of numeric data compactly. The size of a Dense track is inversely proportional to the bin size. Random access to a value at a given coordinate has constant complexity, O(1).

**Sparse** tracks offer more flexibility. Each numeric value can map to a genomic interval of any size. The size of a Sparse track is proportional to the number of numeric values (excluding NaN). The complexity of random access to a value at a given coordinate is O(log N), where N is the number of values in the track.

| Property | Dense | Sparse |
|---|---|---|
| Optimal use case | Data covering nearly the whole genome | Data covering a limited portion of the genome |
| Values stored | Per bin (interval of a fixed size) | Per interval of an arbitrary size |
| Random access complexity | O(1) | O(log N) |
| Disk usage | 4 bytes per bin | 20 bytes per value |

1D tracks can be created with functions such as `pm.gtrack_create()`, `pm.gtrack_create_sparse()`, `pm.gtrack_create_dense()`, `pm.gtrack_import()`, `pm.gtrack_import_set()`, and more.

### 2D Track

A **2D track** (two-dimensional track) maps numeric values V_0, ..., V_n to non-overlapping 2D intervals. These are often used to represent interactions between different parts of the genome.

Typically, 2D tracks use the **Rectangles** format. A more space-efficient **Points** format also exists, with similar behavior.

Creation functions:

- Rectangles tracks: `pm.gtrack_create()`, `pm.gtrack_2d_create()`
- Points tracks: `pm.gtrack_2d_import_contacts()`
- Rectangles tracks of a contact matrix in a cooler file (`.cool`, `.mcool`): `pm.gtrack_2d_import_cool()`

### Track as an Intervals Set

Tracks represent sets of intervals augmented with values, and can therefore replace interval sets in functions like `pm.gextract()`, `pm.gintervals_neighbors()`, and `pm.gintervals_chrom_sizes()`.

!!! warning
    **Dense** tracks cannot be used in place of interval sets.

### Track Attributes

Beyond numeric data, tracks can store metadata such as descriptions or sources. This metadata is stored as name-value pairs (attributes), where the value is a string. Tracks created using `pm.gtrack_create()`, `pm.gtrack_smooth()`, etc., automatically have `created.by`, `created.date`, and `description` attributes.

While there is no strict rule, attributes typically store short strings. For other data formats, consider using **track variables**.

Attribute management:

- Retrieval / Modification: `pm.gtrack_attr_get()`, `pm.gtrack_attr_set()`
- Bulk Actions: `pm.gtrack_attr_export()`, `pm.gtrack_attr_import()`
- Search by Pattern: `pm.gtrack_ls()`

```python
# Get a track attribute
desc = pm.gtrack_attr_get("dense_track", "description")

# Set a track attribute
pm.gtrack_attr_set("dense_track", "source", "experiment_1")

# Export attributes for multiple tracks as a DataFrame
attrs_df = pm.gtrack_attr_export()

# Search tracks by attribute values
pm.gtrack_ls("dense*")
```

Some attributes are read-only, like `created.by` and `created.date`. Use `pm.gdb_get_readonly_attrs()` and `pm.gdb_set_readonly_attrs()` to manage the read-only list.

In a table given to `pm.gtrack_attr_import()` an empty string removes the attribute from the track, and a missing value leaves it as it is. A column of a read-only attribute is accepted as long as it changes nothing, so an exported table can be edited and imported back.

Several processes, on one host or on several that share the database, can change the attributes of a track at the same time without losing each other's changes: each change is made under a lock, a hidden file `.attributes.lock` in the track's directory (`.iattr.lock` beside the attributes of interval sets). A process that waits more than 60 seconds for the lock raises `BlockingIOError`. The file is replaced as a whole, so a failed or interrupted write leaves the previous attributes. On a file system mounted with locks local to each host (NFS with `local_lock=flock` or `nolock`) processes on different hosts do not exclude each other.

### Track Variables

Track variables store statistics, computation results, historical data, etc., related to a track. Unlike attributes, they can store structured data: DataFrames, arrays, numbers, strings, and lists and dicts of these (not instances of other classes). R misha's `gtrack.var.get()` reads the DataFrames, one-dimensional arrays (float64, int32 or bool) and lists of strings; the rest is stored as Python pickles.

Variable management:

- Retrieval / Modification / Removal: `pm.gtrack_var_get()`, `pm.gtrack_var_set()`, `pm.gtrack_var_rm()`
- List variables: `pm.gtrack_var_ls()`

```python
# Set a track variable
pm.gtrack_var_set("dense_track", "my_stats", {"mean": 0.5, "std": 0.1})

# Get a track variable
stats = pm.gtrack_var_get("dense_track", "my_stats")

# List all variables for a track
pm.gtrack_var_ls("dense_track")

# Remove a variable
pm.gtrack_var_rm("dense_track", "my_stats")
```

### Track Attributes vs. Track Variables

Both track attributes and variables store track metadata, but they have distinct uses:

| Property | Track Attributes | Track Variables |
|---|---|---|
| Use Case | Track metadata as short strings (e.g., description) | Arbitrary track-associated data |
| Value Type | String | DataFrames, numbers, strings, numpy arrays, and containers of them |
| Single Value Retrieval | `pm.gtrack_attr_get()` | `pm.gtrack_var_get()` |
| Single Value Modification | `pm.gtrack_attr_set()` | `pm.gtrack_var_set()` |
| Bulk Retrieval | `pm.gtrack_attr_export()` | N/A |
| Bulk Modification | `pm.gtrack_attr_import()` | N/A |
| Object Names Retrieval | `pm.gtrack_attr_export()` | `pm.gtrack_var_ls()` |
| Object Removal | `pm.gtrack_attr_set()` (with an empty string) | `pm.gtrack_var_rm()` |
| Search by Value | `pm.gtrack_ls()` | N/A |

## Track Expressions

### Introduction

*Track expression* is a key concept in PyMisha. Track expressions are widely used in various functions (`pm.gscreen()`, `pm.gextract()`, `pm.gdist()`, etc.).

A track expression is a string that closely resembles a valid Python expression. It may include conditions, numpy functions, and variables defined beforehand. `"1 > 2"`, `"np.mean([1, 2, 3])"`, and `"myvar < 17"` are all valid track expressions. Unlike regular Python expressions, a track expression might also contain track names or *virtual track* names.

Every function that takes a track expression checks it before evaluating it, and refuses one that holds anything other than the following with `ValueError: Unsafe expression '<expression>': <reason>` (`Track <name> does not exist, ...` for a name it does not know):

- names of tracks and virtual tracks, `CHROM`, `START` and `END`, `np` and `numpy`, `True`, `False` and `None`, and the variables of the code that calls the function: its local variables, then the global variables of its module (or `vars=`, where the function has it), but no name of the form `__name__` (`gcor` sees no variable of its caller, as in R misha);
- numbers and strings, lists, tuples, dicts and sets, indexing and slicing;
- the operators `+ - * / // % **`, `^` (power, as in R), `& | ~`, the comparisons (`in` and `is` too), `and`, `or`, `not` and `x if condition else y`;
- calls of `abs`, `min`, `max`, `round`, `float`, `int` and `bool`, and of numpy's functions as `np.<name>` or through a numpy module (`np.log2`, `np.where`, `np.nan_to_num`, `np.linalg.norm`), with the methods of numpy's ufuncs (`np.maximum.reduce`). The numpy functions that read or write files, run tests, load libraries or change a setting of numpy for the whole process (`np.load`, `np.save`, `np.seterr`, `np.random.seed`, ...), those that call a function they are given (`np.apply_along_axis`, `np.vectorize`, `np.frompyfunc`, `np.piecewise`, `np.fromfunction`, `np.fromiter`, ...) and numpy's private modules are refused.

So a call of a function of your own (`f(mytrack)`) or of another module (`math.log(mytrack)`), an attribute of anything other than numpy (`mytrack.mean()`, `obj.k`), a lambda and a comprehension are refused: compute a value before the call and use it as a variable, or apply the function to the result.

`pm.CONFIG['validate_expressions'] = False` turns the check off, as R misha evaluates any R code in an expression: every function then evaluates whatever Python accepts, with your own functions, other modules, attributes, lambdas, comprehensions and Python's builtins, and the variables of the calling code as plain Python sees them. Leave it on (the default) when expressions come from untrusted input, such as the parameters of a web tool: with it off, an expression can run any code. Some limits stay with it off: `gcor` and `giterator_intervals_2d` see no variable of their caller, `device=` evaluates only what the check allows (numpy functions, and variables that are numbers), and `gextract_to_npy`, `gextract_2d_to_npy` and `gextract_matrix` of 2D intervals take element-wise expressions only.

The language of the expression is Python's, with R's rules where the two differ silently:

- `a^b` is R's power, of doubles: `"(mytrack > 0) * 10^3"` is 0 or 1000. It binds and associates as in R (`-2^2` is -4, `2^3^2` is 512). `a ** b` is Python's: the same but for integers, which stay integers (`START^3` does not overflow, `START ** 3` does past 2^63).
- `&` and `|` bind looser than the comparisons, as in R: `"mytrack > 1 & mytrack < 2"` needs no parentheses. `~`, Python's sign for R's `!`, binds tighter: write `"~(mytrack > 1)"`.
- `<`, `<=`, `>`, `>=`, `==` and `!=` give NaN where either side is NaN, as R gives `NA`. So does `~` of such a value; `&` and `|` do unless the other side decides the result: `False & NaN` is False and `True | NaN` is True.
- `gscreen` keeps an iterator interval only where the expression is true. `"~(mytrack > 0.1)"` and `"mytrack != 0.1"` therefore leave out the intervals where `mytrack` is NaN; add `| np.isnan(mytrack)` to keep them. `gextract` gives 1, 0 and NaN for a logical expression, and `gsummary` counts the NaNs.
- In arithmetic a comparison is 1, 0 or NaN: `"(a > 0) + (b > 0)"` counts, from 0 to 2.

What is numpy's stays numpy's. A numpy function gets a comparison as 1, 0 and NaN (`np.isnan(mytrack > 1)` is true where `mytrack` is NaN; `np.logical_and`, `np.logical_or` and `np.logical_not` follow the rules of `&`, `|` and `~`), but what it reads as a condition counts as true only where it is true: `np.where(mytrack > 1, a, b)` gives `b` where `mytrack` is NaN, where R's `ifelse` gives `NA`. `gextract`, `gscreen` and `gextract_variants` take `ifelse` itself, with a numeric test or a single comparison. `np.greater` and the other comparison functions of numpy, `and`, `or`, `not`, `in`, `is`, and a chained comparison (`0 < k < 1`, of numbers only) are Python's: no NaN.

R's other spellings are errors that name the Python one:

| R | track expression |
|---|---|
| `!x`, `&&`, `\|\|` | `~(x)`, `&`, `\|` |
| `is.na(x)`, `is.finite(x)` | `np.isnan(x)`, `np.isfinite(x)` |
| `log2(x)`, `sqrt(x)`, `ceiling(x)` | `np.log2(x)`, `np.sqrt(x)`, `np.ceil(x)` |
| `ifelse(test, yes, no)` | `np.where(test, yes, no)`, which gives `no` where `test` is NaN |
| `pmin(x, y)`, `pmax(x, y)` | `np.minimum(x, y)`, `np.maximum(x, y)` |
| `x %% y`, `x %/% y` | `x % y`, `x // y` |
| `TRUE`, `FALSE`, `NA`, `Inf` | `True`, `False`, `np.nan`, `np.inf` |

How does a track expression get evaluated? A track expression is accompanied by an *iterator* that determines a set of intervals the expression iterates over. For each iterator interval, the track expression is evaluated. The value of a track expression `"np.mean([1, 2, 3])"` is constant regardless of the iterator interval. However, suppose the track expression contains a track name `mytrack`, like `"mytrack * 3"` -- then the story becomes very different. The library first recognizes that `mytrack` is not a regular Python variable but rather a track name. A new variable named `mytrack` is made available in the expression's evaluation context. For each iterator interval, this variable is assigned the corresponding value of the track. This value obviously depends on the iterator interval. Once `mytrack` is assigned the corresponding value, the track expression is evaluated.

So how exactly is the value of the `mytrack` variable determined given the iterator interval? We will demonstrate by example. Suppose the track `mytrack` is in sparse format. It consists of a single chromosome with the following values:

| chrom | start | end | value |
|-------|-------|-----|-------|
| chr1  | 100   | 200 | 10    |
| chr1  | 200   | 250 | 25    |
| chr1  | 500   | 560 | 17    |
| chr1  | 600   | 700 | 44    |

What would be the value of the variable `mytrack` for a given iterator interval? The resulting value is an average of all values of track `mytrack` covered by the iterator interval. For example, if the iterator interval is `[230, 620)`, the result is an average of 25, 17, and 44. If the iterator interval is `[0, 300)`, the result is an average of 10 and 25. If the iterator interval is `[300, 400)`, the result is NaN.

Each value counts once, however much of its interval lies inside the iterator interval: `[230, 620)` holds 20 bp of the first of its three intervals, 60 bp of the second and 20 bp of the third, and the result is their plain mean. The same holds for the bins of a Dense track when the iterator is not aligned with them, in every function that evaluates expressions, as in R misha. For the mean over the bases, divide a `weighted.sum` virtual track by the width.

The same evaluation logic applies for Dense tracks. For Rectangles (2D) tracks, the value is calculated as a *weighted* average of the values covered by the iterator interval, where the weight equals the intersection area of the iterator interval and the 2D interval containing the value.

| Track Type | Value |
|---|---|
| Dense | Plain average of the non-NaN values of the bins the iterator interval touches |
| Sparse | Plain average of the non-NaN values of the track intervals the iterator interval touches |
| Rectangles | Weighted average of non-NaN values covered by iterator interval. Each weight equals the intersection area between the iterator interval and the track interval containing the value. |

### Virtual Tracks

So far we have shown that the value of a `mytrack` variable is set to the average (or weighted average) of the track values covered by the iterator interval. But what if we do not want to average the values but rather pick the maximal or minimal value? What if we want to use the percentile of a track value rather than the value itself? And maybe we even want to alter the iterator interval itself on the fly? This is where virtual tracks become useful.

A virtual track is a set of rules that describe how the "source" (a real track, intervals, or a value-based DataFrame) should be processed, and how the iterator interval should be modified. Virtual tracks are created with `pm.gvtrack_create()`:

```python
pm.gvtrack_create("myvtrack", "dense_track")
```

This creates a new virtual track named `myvtrack`. It can be used in track expressions instead of the real track `dense_track`. In this example, `myvtrack` is just an alias of `dense_track`. But we can create a more sophisticated virtual track by specifying a "function":

```python
pm.gvtrack_create("myvtrack", "dense_track", "global.percentile")
```

In this example, when `myvtrack` is evaluated in a track expression, it will return the percentile of V_avg among all values of `dense_track`, where V_avg is an average (or weighted average) of the track values covered by the iterator interval. The percentile is read from a table of the track's quantiles (steps of 1e-4, finer towards 0 and 1), as in R misha: from the track's `pv.percentiles` variable if R stored one, else from the same table, computed when the session first needs it. pymisha does not store it in the track, as R does.

Virtual tracks also allow altering the iterator interval "on the fly":

```python
pm.gvtrack_iterator("myvtrack", sshift=-100, eshift=200)
```

This expands each iterator interval by adding -100 to its `start` coordinate and 200 to its `end` coordinate.

Similarly, iterator modifiers can be defined for 2D intervals. Moreover, an iterator modifier can create a 1D interval from a 2D iterator interval by projecting one of its axes:

```python
pm.gvtrack_create("myvtrack", "dense_track")
pm.gvtrack_iterator("myvtrack", dim=2)
```

!!! tip
    Iterator modifiers transform the iterator interval only for the given virtual track. If you have two virtual tracks V0 and V1, each can have different iterator modifications applied to the same base iterator interval.

You can also use intervals as a source for a virtual track. In this case, the value of the virtual track will be some function that takes into account the "source" intervals and the current iterator interval:

```python
pm.gvtrack_create("myvtrack", "annotations", "distance")
intervs = pm.gscreen("dense_track > 0.45")
pm.gextract("myvtrack", pm.gintervals_all(), iterator=intervs)
```

In this example, `myvtrack` returns the minimal distance between intervals from the interval set `annotations` and the center of the current iterator interval from `intervs`.

#### Value-Based Tracks

In addition to database tracks and interval sets, virtual tracks can use **value-based tracks** as sources. Value-based tracks are DataFrames containing genomic intervals with associated numeric values. They function as in-memory sparse tracks without requiring track creation in the database.

To create a value-based virtual track, provide a DataFrame with columns `chrom`, `start`, `end`, and one numeric value column:

```python
import pandas as pd

# Create a DataFrame with intervals and numeric values
intervals_with_values = pd.DataFrame({
    "chrom": ["chr1", "chr1", "chr1"],
    "start": [100, 300, 500],
    "end": [200, 400, 600],
    "score": [10, 20, 30],
})

# Use as value-based sparse track
pm.gvtrack_create("myvtrack", intervals_with_values, "avg")
pm.gvtrack_create("myvtrack_max", intervals_with_values, "max")
```

The value column may have any name. If there are several numeric columns, the first one that is not `strand` or `intervalID` is used; strings and booleans are not values, and a track summarizer of a DataFrame with no numeric column is an error.

Value-based tracks support all track-based summarizer functions (e.g., `avg`, `min`, `max`, `sum`, `stddev`, `quantile`, `nearest`, `exists`, `size`, `first`, `last`, `sample`, and position functions). However, they have one important restriction: **intervals must not overlap**. Value-based tracks behave like sparse tracks and require non-overlapping intervals.

!!! info
    Value-based tracks use count-based averaging (each interval contributes equally regardless of length), matching the behavior of sparse tracks.

For a full list of supported functions, see the API reference for `pm.gvtrack_create()`.

### Administrating Virtual Tracks

Virtual tracks define a set of rules for how to access and process the values of the "source" object. The connection between the virtual track and the source object is done via "soft link" -- by name, not by reference. For example, a virtual track will continue to exist until explicitly removed by `pm.gvtrack_rm()` even if the physical track it points to is deleted or renamed.

Operations such as `pm.gdb_init()` and `pm.gdir_cd()` alter the list of available tracks and interval sets. Since these objects are referenced by virtual tracks, virtual tracks are always defined in the context of the current working directory in the Genomic Database (not to be confused with the shell's current working directory). Changing the current working directory will also change the list of available virtual tracks.

Unlike regular tracks whose data is stored on disk, virtual tracks are non-persistent objects in the current Python session. They are stored internally in the `pm._VTRACKS` dictionary. You can also use `pm.gvtrack_info()` for a more convenient way to access virtual track definitions.

```python
# List all virtual tracks
pm.gvtrack_ls()

# Get info about a virtual track
pm.gvtrack_info("myvtrack")

# Remove a virtual track
pm.gvtrack_rm("myvtrack")

# Clear all virtual tracks
pm.gvtrack_clear()
```

!!! warning
    Virtual tracks are stored in Python memory and do not persist between sessions. If you need to preserve virtual track definitions, you must serialize them yourself (e.g., using `pickle` or `json` on the `pm._VTRACKS` dictionary).

### Track Expression Evaluation under Optimization

Previously we described how a track expression `"mytrack * 3"` (where `mytrack` is a track name) leads to an implicit definition of a `mytrack` variable. To simplify the explanation, we presented this variable as a scalar whose value changes with each iterator interval. In reality, the library defines `mytrack` as a NumPy array (vector), not a single scalar. The array is filled with the corresponding values of the track, then the track expression is evaluated, and the result is expected to also be an array of the same size. Working with arrays rather than single scalars reduces the number of evaluations and hence improves run-times.

The size of the array is controlled via `pm.CONFIG['eval_buf_size']`. By default it equals 1000. Altering this value (for instance setting it to 1) might significantly affect the run-time of various functions.

```python
# Change buffer size (not generally recommended)
pm.CONFIG['eval_buf_size'] = 1
```

One might wonder why we should care about `mytrack` being an array rather than a scalar. In many cases it does not matter. For example, `mytrack * 3` produces exactly the same results regardless of whether `mytrack` is an array or a scalar, because NumPy multiplies element-wise.

However, some functions accept an array but return a scalar rather than an array. For example, `np.min()`:

```python
# WRONG: np.min returns a scalar from the entire buffer
"track1 + np.min(np.column_stack([track1, track2]))"

# CORRECT: np.minimum operates element-wise
"track1 + np.minimum(track1, track2)"
```

!!! warning "Ensure your track expressions work correctly on arrays"
    The expression `track1 + np.min(...)` was probably meant to produce a sum of `track1` and the minimum between `track1` and `track2` for each iterator interval. However, since `np.min()` returns a single scalar from the entire buffer, the result would be meaningless. Use element-wise operations like `np.minimum()`, `np.maximum()`, etc.

### Iterators

So far we have discussed in detail how the track expression is evaluated given the *iterator interval*. But how are the iterator intervals controlled?

Most functions that accept track expressions have an additional parameter named `iterator`. The value of this parameter determines the iterator intervals, which is also sometimes called an *iterator policy*:

| Value | Iterator Policy Type | Example | Description |
|---|---|---|---|
| Integer | Fixed Bin | `50` | Iterator intervals advance by a fixed step starting from zero: `[0,50), [50,100), [100,150), ...` |
| Dense track name | Fixed Bin | `"dense_track"` | Use the bin size of the track as a fixed step |
| 1D intervals | 1D Intervals | `"annotations"` | Iterate over the supplied intervals. *Note: intervals are sorted and overlapping intervals are unified.* |
| Sparse track name | 1D Intervals | `"sparse_track"` | Iterate over the intervals of a sparse track |
| `[int, int]` | 2D Intervals | `[1000, 2000]` | 2D iterator intervals cover the whole 2D chromosomal space by rectangles of fixed size: Width x Height |
| 2D intervals | 2D Intervals | `pm.gintervals_2d(1, 2)` | Iterate over the supplied 2D intervals, one row for each, overlapping ones too. |
| Rectangles track name | 2D Intervals | `"rects_track"` | Iterate over the intervals of a Rectangles track |
| Cartesian grid iterator | 2D Intervals | `pm.giterator_cartesian_grid(...)` | Iterate over a 2D cartesian grid (see `pm.giterator_cartesian_grid()`) |
| `None` | Implicit | `None` | Implicitly determine the iterator policy from the tracks in the expression and the source tracks of its virtual tracks. If there are none, or two of them determine different policies (tracks of different formats or bin sizes), an error is raised. |

!!! warning
    Small 2D rectangles used without a limiting scope might result in an immense number of iterator intervals.

A Rectangles or Points track used as the iterator, including as the implicit iterator of an expression of a 2D track (`pm.gextract("hic_track", region)`), reads in each chromosome pair only the parts of the track that hold objects the scope intervals of that pair meet. The rows and their order are those of reading the whole pair, but the time and memory follow the rows rather than the size of the pair, also when the intervals are far apart: 2,000 random 100 kb x 100 kb squares of chr19 of an hg38 Hi-C track (100 million points on the pair, 0.6 million in the squares) take 0.2 s and 0.2 GB.

The objects are read one after another and are not collected first. `gextract(..., file=)`, `gquantiles`, `gsummary`, `gcis_decay`, `gdist`, `gscreen`, `gpartition` and `glookup` of a 2D track over whole chromosome pairs take the rows a million at a time: on that pair of 100 million points `gcis_decay` takes 9 s and 0.3 GB, and `gquantiles`, which keeps the 100 million values, 6 s and 1.1 GB; `gdist` of a pair of 52 million points takes 3 s and 0.3 GB. `gextract(..., file=)`, `gdist`, `gscreen`, `gpartition` and `glookup` read in the same way an expression of 2D tracks whose value for a row does not depend on the other rows, such as `track * 2` or `t1 > t2`. A `gextract` that returns a DataFrame holds its rows once, `gscreen`, `gpartition` and `glookup` the rows they return, and an expression such as `track - np.mean(track)` all the rows.

Use `pm.giterator_intervals()` to retrieve the iterator intervals given a track expression, scope, and an iterator:

```python
# See what intervals the iterator will produce
itr_intervals = pm.giterator_intervals(
    "dense_track", pm.gintervals(1, 0, 1000), iterator=200
)
```

### Scope

Many functions that accept track expressions and iterator policies also accept an additional set of intervals that limit the **scope** of the function. This scope also limits the iterator intervals.

```python
result = pm.gextract("dense_track", pm.gintervals(2, 340, 520))
```

As one can notice, the first and last intervals in the result are truncated by the scope `[340, 520)`.

In some cases, the combination of iterator policy and scope might result in a nontrivial set of iterator intervals. Use `pm.giterator_intervals()` to retrieve the iterator intervals given a track expression, scope, and an iterator.

### Band

As explained before, the track expression iterator can be determined implicitly or through the `iterator` parameter. If the iterator intervals are 2D, an additional filter can be applied: a *band*.

A band is a pair of integers: (D1, D2). We say that a 2D iterator interval `(chrom1, x1, x2, chrom2, y1, y2)` intersects a band if and only if:

1. `chrom1 == chrom2`
2. There exist x, y such that `x1 <= x < x2` and `y1 <= y < y2` and `D1 <= x - y < D2`.

Informally, a band can be seen as the space S between two 45-degree diagonals, where D1 and D2 determine where these diagonals cross the X axis. An iterator interval represents a rectangle in 2D space and can be intersected with S. The result of the intersection can be a rectangle, a trapezoid, a triangle, a hexagon, or it can be empty if the interval does not intersect with the band.

If the intersection is non-empty, the *minimal rectangle* bounding the intersected shape replaces the original iterator interval. Otherwise, the iterator interval is skipped.

The `pm.gintervals_2d_band_intersect()` function can help illustrate this concept:

```python
import pandas as pd

intervs = pm.gintervals_2d(1, 200, 800, 1, 100, 1000)
intervs = pd.concat([
    intervs,
    pm.gintervals_2d(1, 900, 950, 1, 0, 200),
    pm.gintervals_2d(1, 0, 100, 1, 0, 400),
    pm.gintervals_2d(1, 900, 950, 2, 0, 200),
], ignore_index=True)

# Intersect with band [500, 1000)
result = pm.gintervals_2d_band_intersect(intervs, band=[500, 1000])
```

In this example:

- The first interval `(chr1, 200, 800, chr1, 100, 1000)` intersects the band and is shrunk to its minimal rectangle.
- The second interval lies entirely within the band and is returned unchanged.
- The third interval lies entirely outside the band and is eliminated.
- The fourth interval has different chromosomes and is filtered out.

The band also affects the result of 2D tracks. When an iterator interval is intersected with a band, the weighted average for the 2D track value uses the actual intersection area -- not the area of the minimal bounding rectangle:

```python
intervs = pm.gintervals_2d(1, [100, 400], [300, 490], 1, [120, 180], [200, 500])
pm.gtrack_2d_create("test2d", "test 2D track", intervs, [10, 20])

# Without band
pm.gextract(
    "test2d",
    pm.gintervals_2d_all(),
    iterator=pm.gintervals_2d(1, 0, 1000, 1, 0, 1000),
)

# With band
pm.gextract(
    "test2d",
    pm.gintervals_2d_all(),
    iterator=pm.gintervals_2d(1, 0, 1000, 1, 0, 1000),
    band=[150, 1000],
)

# Clean up
pm.gtrack_rm("test2d", force=True)
```

!!! note
    The space used in the calculation of the weighted average is the actual space of the intersection, not the space occupied by the minimal rectangles.

## Random Algorithms

Various functions in the library such as `pm.gsample()` make use of a pseudo-random number generator. Each time the function is invoked, a unique series of random numbers is generated. Hence two identical calls might produce different results. To guarantee reproducible results, set the seed before invoking the function:

```python
import numpy as np

np.random.seed(60427)
r1 = pm.gsample("dense_track", 10)
r2 = pm.gsample("dense_track", 10)  # r2 differs from r1

np.random.seed(60427)
r3 = pm.gsample("dense_track", 10)  # r3 == r1
```

## Multitasking

### Controlling the Number of Processes

To boost runtime performance, various functions in the library support multitasking mode -- parallel computation of the result by several concurrent processes.

The multitasking behavior is controlled through the `pm.CONFIG` dictionary:

```python
# View current settings
print(pm.CONFIG['multitasking'])    # True/False -- enable/disable parallelism
print(pm.CONFIG['max_processes'])   # Upper bound on worker processes, 1 to 32 (see below)

# Adjust settings
pm.CONFIG['multitasking'] = True
pm.CONFIG['max_processes'] = 8
```

Multitasking can be completely switched off:

```python
pm.CONFIG['multitasking'] = False
```

To set the number of processes for one call, or a few, and not for the rest of the session, use `pm.gwith_config()`. It sets `CONFIG` values inside a `with` block and restores the previous ones when the block ends, also if it raises:

```python
with pm.gwith_config(max_processes=4):          # at most 4 processes
    df = pm.gextract("dense_track", pm.gintervals_all(), iterator=100)

with pm.gwith_config(multitasking=False):       # one process
    q = pm.gquantiles("dense_track", [0.5, 0.9])
```

The functions take no argument for the number of processes; the block is the per-call control. It also bounds the functions that import several files at once: `pm.gtrack_import_set()` imports its files in up to `max_processes` processes, one file at a time each.

The default of `max_processes` is 70% of the machine's cores, as in R misha, when the process may run on all of them. When it may run on fewer - by its CPU affinity (`taskset`, the CPUs of a batch job) or its cgroup's CPU limit (a container's `--cpus`) - the default is all of those: 4 processes for a job of 4 cores. It is at least 1 and at most 32 either way. R misha counts all the cores of the machine whatever the process may use. The default is set when pymisha is imported; a later change of the affinity does not change it. A call divides its scope among at most `min(2 * cores, max_processes)` processes, as R misha does, where the cores are those the process may run on: by whole chromosomes, or, with a bin size as the iterator, into ranges of at least 500 kb and 50,000 bins each (`gextract`, `gscreen`, `gsummary`, `gdist` and Pearson's `gcor`). A process takes whole chromosomes until it holds more than `pm.CONFIG['min_scope4process']` bp (10,000). The rows come back in the order one process gives them. Each process is a fork of the Python session, and the functions the session registered with `os.register_at_fork(after_in_child=...)` run in it when it starts; it then evaluates the expressions without Python: names of tracks and virtual tracks, numbers, `np.nan` and `np.inf`, `+ - * /`, comparisons, `& | ~` of comparisons, and the functions that fill missing values: `np.where` with a logical condition, `np.isnan`, `np.isinf`, `np.isfinite` and `np.nan_to_num` (with numbers as its `nan=`, `posinf=` and `neginf=`), with numpy's values and result types (`np.where` of two integers gives integers). An expression with anything else (another numpy function, `abs`, `^`, `**`, arithmetic on a comparison, `CHROM`, `START`, `END`, or integers of `np.where` that may reach 2^53, where numpy's int64 and a double differ) is computed in one process. So is a call whose processes' shared memory (sized by `max_data_size`, or half the RAM or the job's memory limit) cannot be mapped, where R misha reports an error.

`max_processes` also bounds the threads that compress the columns of a Parquet file written by `gextract(..., file="x.parquet")`: as many as the cores above, counted when the file is opened, at most `max_processes` and 8. With more than one, the rows of a part of the scope are compressed and written while the next part is computed. The file is the same, byte for byte, for any number of threads, and with multitasking on or off.

### Finding Calls That Ran in One Process

A call that could have used several processes and ran in one is recorded, with the reason, by the `pymisha.multitasking` logger at level `INFO`. Nothing is printed unless you ask for it:

```python
import logging
logging.basicConfig()                                             # a handler that prints, if the session has none
logging.getLogger("pymisha.multitasking").setLevel(logging.INFO)

pm.gextract("np.log(dense_track + 1)", pm.gintervals_all(), iterator=10)
# INFO:pymisha.multitasking:gextract ran in one process, not 8: Python evaluates the expression 'np.log(dense_track + 1)'
```

`gextract`, `gscreen`, `gsummary`, `gquantiles`, `gdist`, `gintervals_quantiles`, `glookup`, `gtrack_create` and `gtrack_smooth` record it. A call is not recorded when it would run in one process anyway: multitasking is off, `max_processes` is 1, or the scope is too small to divide.

The usual reasons, and what to write instead when the scan is heavy enough for the processes to matter:

| Reason | Instead |
|---|---|
| A function in the expression: `"np.log(t + 1)"` | Extract the part the processes evaluate and apply the function to the result: `np.log(pm.gextract("t + 1", ...)["t + 1"])` |
| A function in a `gscreen` condition: `"np.log2(t) > 3"` | Move it to the threshold: `"t > 8"` |
| A function in `gquantiles` or `gdist` | For an increasing function, the quantiles of `f(t)` are `f` of the quantiles of `t` (between two values they are interpolated before `f`, not after), and `gdist` of `f(t)` with breaks `f(b)` is `gdist` of `t` with breaks `b` |
| A Python variable: `"t * scale"` | Write its value into the expression: `f"t * {scale}"` |
| `CHROM`, `START` or `END` in the expression | Compute from the `chrom`, `start` and `end` columns of the result |

### Limiting the Memory Consumption

For certain functions, multitasking might result in higher memory consumption. The `pm.CONFIG['max_data_size']` parameter is the maximal number of records (rows of a result, values) that a call holds in memory: `gextract`, `gscreen` and the like fail above it, and `gquantiles` samples. It is a count, not a size in bytes. pymisha sets it at import as R misha sets `gmax.data.size`, from RAM and cores: `min(RAM in bytes * 0.7 / (70% of the machine's cores), 1e10)`, so the same calls fail or sample on the same host (about 2.8e9 on a 4-core, 8 GB laptop). A result too big for memory can be written to a file instead (`gextract(..., file="x.tsv")` or `file="x.parquet"`), which the limit does not bound.

```python
# View the current limit, in records
print(pm.CONFIG['max_data_size'])   # Default: as R misha's gmax.data.size, from RAM and cores

# Reduce if memory is limited
pm.CONFIG['max_data_size'] = 1000000
```

`None` or `float('inf')` means no limit. A negative or NaN value is an error, as is a `pm.CONFIG['multitasking']` that is not `True` or `False`, and a `pm.CONFIG['max_processes']` or `pm.CONFIG['eval_buf_size']` that is not a number of at least 1.

**Under a memory limit.** A batch job or a container may be given less memory than the machine has, by a memory limit of its cgroup (v1 `memory.limit_in_bytes`, v2 `memory.max`; the lowest of the process's cgroup and its ancestors). When that is below the machine's RAM, the defaults come from it:

- `max_data_size` is the lower of the value above and `limit * 0.7 / processes`, where the processes are the default of `max_processes` before its cap of 32;
- `max_mem_usage` is 80% of the limit, also when that is less than 10 GB;
- the shared memory that the processes of a call hand their results over in is at most half the limit (and at most `max_mem_usage`): a larger result is an error, and `pm.gquantiles()` samples its values, with a warning.

Values you set in `pm.CONFIG` are not changed. The limit is read once, when pymisha is imported.

`max_data_size` is a count of records, not bytes. So that the kernel does not kill the job without a Python error, a call under such a limit also compares the memory its result takes - its records times their measured size at the peak of the call, with the copies made on the way - with what `max_mem_usage` leaves beside the memory the session already holds. What does not fit is an error, before the work is done where the number of records is known in advance:

```text
gextract: the result (at least 40000000 rows, which take about 130 bytes each while it is made) needs more memory
than is left under the memory limit of the job.
The limit is 4.00 GB, of which pymisha uses at most CONFIG['max_mem_usage'] (3.12 GB); the session already holds 0.09 GB.
```

A row of `gextract` takes about 114 bytes and 16 more for each expression, an interval of `gscreen` about 110 to 125, a value of `gextract_matrix` or `gextract_windows` its own size: a job of 4 GB holds about 25 million rows of one track. `gextract(..., file=...)` writes a result of any size, a part at a time. Some calls use less memory instead of failing: `pm.gquantiles()` samples the values that do not fit (about 200 million in 4 GB with several processes and 400 million in one), with a warning, and `gquantiles`, `gdist` and scans of large sparse tracks run in one process where several do not fit.

The check counts this process and those it forks. It does not count other processes of the same job, nor calls that hold data other than their result, such as the import of a large bedGraph, bigWig or BED file or a liftover: such a job can still be killed. `max_mem_usage` is the setting that moves the check; `None` turns it off.

Under a limit of the address space (`ulimit -v`), the memory in which the processes hand over their results is at most a quarter of what the session has left of it. A call whose result does not fit in that runs in one process, or, where the number of rows is not known in advance, is an error that names the limit; a warning says so once a session.

Some functions such as `pm.gscreen()` or `pm.gextract()` consume memory proportional to `max_data_size` in multitasking mode.

!!! tip
    To limit memory consumption in multitasking mode, lower `max_data_size` or switch off multitasking entirely.

### Multitasking from a Large Python Session

Each child process is a fork of the Python session. A fork copies the page tables of the session, once per child, so its cost grows with the memory the session holds. When that memory is in 4 KB pages (not transparent huge pages), forking many children from a session that holds tens of GB can take longer than the call itself. pymisha warns once per session when this is likely; such calls are then better run with fewer processes (`pm.CONFIG['max_processes'] = 4`) or with `pm.CONFIG['multitasking'] = False`, and freeing large objects before them also helps.

### Other Considerations

A multitasked call returns the same values as a call in one process, except the sums of `pm.gsummary()` and of Pearson's `pm.gcor()`, merged across the processes in R misha's order (they can differ in the last digits). `pm.gquantiles()` of more than `max_data_size` values is computed from a random sample of them, except the quantiles among the 100,000 lowest or highest values, which are exact; a warning says when a quantile is approximate. Up to `max_data_size` values it is exact, also with multitasking, where each process holds up to that many values (R misha gives a process `max_data_size` divided by the number of processes). Where the scope may have more values than fit in half the RAM, or half the job's memory limit (at most `max_mem_usage`), a process holds at most its share of that, and samples beyond it. Under a memory limit the share is that of the memory `max_mem_usage` leaves, and values that fit in one process only are read in one.

## Progress

The functions with a `progress` argument (`gextract`, `gscreen`, `gsummary`, `gquantiles` and others) show their progress as that argument says, and by default as `pm.CONFIG['progress']` says: `True` for the bar of `pm.CONFIG['progress_style']` (`'rich'` by default), `'tqdm'`, `'rich'` or `'text'` for that style, or a function, which is called as `f(done, total, percent)`; another value in `pm.CONFIG['progress']` is an error. The bar appears at the call's first report before its end (about 3 seconds into a scan), so a call that ends sooner shows none. The other calls that scan print their progress as R misha does: `N%...` on stderr, about every 3 seconds once the scan has run for a second, also when it runs in several processes.

`pm.CONFIG['progress'] = False` turns off both, and `progress=False` does so for one call:

```python
pm.CONFIG['progress'] = False                                   # no progress, no "N%..." either
pm.gsummary("dense_track", pm.gintervals_all(), iterator=1, progress=False)   # for this call only
```

## Configuration Reference

### `CONFIG`

`pm.CONFIG` is a plain dictionary, read by each call when it starts. `pm.CONFIG[key] = value` changes a setting for the rest of the session, `with pm.gwith_config(key=value):` for a block, which is the safer form in library code. A value that `multitasking`, `max_processes`, `max_data_size`, `max_mem_usage`, `eval_buf_size`, `validate_expressions`, `progress`, `permissions_umask`, `multicontig_2d_mode` or `model_cache_size` does not accept is a `ValueError` of the first call that reads it. An assignment to a key that is not in this table has no effect and gives no error (a typo goes unnoticed), while `gwith_config` raises `KeyError` for one.

| Key | Default | Accepted values | Meaning |
|---|---|---|---|
| `multitasking` | `True` | `True`, `False` | Compute in several processes. See [Multitasking](#multitasking). |
| `max_processes` | All the cores the process may run on when they are fewer than the machine's, else 70% of the machine's; from 1 to 32 | number of at least 1 | The most processes a call may use, and the most threads that compress a Parquet file. `pm.gmax_processes(n)` sets it too. |
| `multitasking_strategy` | `"auto"` | `"auto"`, `"tiles"`, `"tracks"` | How a `gextract` of several expressions is divided: `"tiles"` gives each process a part of the scope, `"tracks"` some of the expressions. `"auto"` takes `"tracks"` for at least 8 expressions over at least 1,000 intervals with an iterator of intervals. |
| `min_scope4process` | `10000` | integer, in bp | A process takes whole chromosomes until it holds more than this many bp; with a bin size as the iterator it gets at least the larger of this and 500,000 bp. `0` also divides 2D scopes however small. |
| `max_data_size` | `min(RAM * 0.7 / (70% of the machine's cores), 1e10)`, as R misha's `gmax.data.size` (over `max_processes` where that is more: a process given more than 70% of the cores and not all); under a cgroup memory limit below the RAM at most `limit * 0.7 / processes` | non-negative number; `None` or `float("inf")` for no limit | The most records (rows of a result, values) a call holds in memory. See [Limiting the Memory Consumption](#limiting-the-memory-consumption). |
| `max_mem_usage` | 80% of the RAM, at least 10,000,000; under a cgroup memory limit below the RAM, 80% of the limit | non-negative number, in KB; `None` or `float("inf")` for no limit | Memory for the shared memory of a multitasked call, and for the chromosome pairs that the 2D imports write at once. Under a cgroup memory limit, also the most a call may take together with what the session holds. |
| `eval_buf_size` | `1000` | number of at least 1 | The iterator intervals an expression is evaluated on at a time. See [Track Expression Evaluation under Optimization](#track-expression-evaluation-under-optimization). |
| `validate_expressions` | `True` | `True`, `False` | Refuse an expression that holds more than the [listed names, operators and functions](#track-expressions). |
| `progress` | `True` | `True`, `False`, `"rich"`, `"tqdm"`, `"text"`, a function `f(done, total, percent)` | What the functions with a `progress` argument show when it is not given. `False` also silences the `N%...` lines. See [Progress](#progress). |
| `progress_style` | `"rich"` | `"rich"`, `"tqdm"`, `"text"` | The bar that `progress=True` shows. A package that is not installed is replaced by text. |
| `permissions_umask` | `0o007` | integer umask, a string of octal digits (`"0007"`), or `None` | The umask held while files of the database are written: by default the group may write them and others have no access. `None` leaves the umask of the process, for the files Python writes. |
| `multicontig_2d_threshold` | `100` | integer | The number of chromosomes above which the whole-genome 2D scope is no longer every pair of chromosomes. |
| `multicontig_2d_mode` | `None` | `None`, `"full"`, `"diagonal"` | That scope above the threshold: every pair, or the pairs of a chromosome with itself. With `None` a 2D computation without explicit intervals raises, and `gintervals_2d_all()` warns and returns the cis pairs. |
| `model_cache_size` | `1073741824` (1 GiB) | non-negative whole number, in bytes | Memory for the kept outputs of models with a `cache_key` ([Machine Learning](../guides/ml.md#the-cache-of-model-outputs)). `0` turns the cache off. |
| `track_create_parallel_writers` | `None` | `None`, or an integer from 1 to 16 | Threads that write the files of the chromosomes without data when a Sparse track is created in a per-chromosome database. `None` is 4, or 1 with multitasking off. |
| `multitasking_stdout` | `False` | `True`, `False` | Let the worker processes print to stdout, for debugging. |
| `debug` | `False` | `True`, `False` | Print debugging messages of the C++ code. |

### Environment Variables

| Variable | Read by | Meaning |
|---|---|---|
| `PYMISHA_DISABLE_READAHEAD` | the scans, `gextract_2d_to_npy` | `1` turns off [reading track files ahead](#reading-track-files-ahead). |
| `PYMISHA_GENOME_REGISTRY` | `gdb_build_genome`, `gdb_install_intervals`, `gdb_list_genomes`, `gdb_genome_info`, `gdb_init_genome` | Path of a YAML genome registry, looked up after `registry=` and before `./misha.yaml` and the bundled one. A path that does not exist is skipped with a warning. |
| `MISHA_GENOMES` | `gdb_init_genome` | Path of the YAML file of genome names, used when neither `./.misha.yaml` nor `~/.misha.yaml` exists (as misha.ext). |
| `PYMISHA_EXAMPLES_DB` | `gdb_examples_path`, `gdb_init_examples` | Root of the example database to use instead of the bundled one. |
| `PYMISHA_MAX_FTP_FILE_BYTES` | `gtrack_import_set` | The largest file downloaded from an `ftp://` path, in bytes: 536870912 (512 MiB) by default. A larger file is an error. |
| `PYMISHA_ALLOWED_FTP_HOSTS` | `gtrack_import_set` | Comma-separated host names; with it, an `ftp://` path on any other host is an error. |

The following choose a slower or an older way to compute the same values. They exist for tests and for tracking down a difference, and may change between releases: `PYMISHA_DISABLE_SLIDING_REDUCER` (any value: sliding windows over a Dense track are recomputed at each step), `MISHA_DISABLE_DENSE_BULK_READ=1` (Dense tracks are read one iterator interval at a time), `MISHA_DISABLE_PWM_SKIP=1` (PWM scans score every window in full), `MISHA_DISABLE_SPATIAL_SLIDING=1` (the same for spatially weighted PWM scans), `PYMISHA_USE_SCANNER_FOR_INTERVALS=1` (another code path for bare 2D tracks without an iterator), the Python implementations of liftover, `PYMISHA_FORCE_PY_CHAIN_PARSER=1`, `PYMISHA_FORCE_PY_CHAIN_INTERVALS_RESOLVE=1`, `PYMISHA_FORCE_PY_MAP_INTERVALS=1`, `PYMISHA_FORCE_PY_READ_SOURCE_TRACK=1` and `PYMISHA_FORCE_PY_LIFTOVER_TRACK=1`, and `MISHA_TEST_FORK_4K_BYTES`, which stands in for the memory of the session in the warning about [a large Python session](#multitasking-from-a-large-python-session). When pymisha is built from source, `setup.py` reads `PYMISHA_ASSERTS`, `PYMISHA_UBSAN` and `PYMISHA_COVERAGE`, which build a slower extension for debugging.
