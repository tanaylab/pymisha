# Creating Genome Databases

This tutorial covers how to create a PyMisha genomic database. There are three routes:

- `pm.gdb_create_genome()` downloads a prebuilt database for **hg19**, **hg38**, **mm9**, **mm10** or **mm39**.
- `pm.gdb_build_genome()` builds a database from the upstream source of a registered genome (UCSC, a UCSC GenArk hub or NCBI), optionally with gene, repeat, CpG-island and cytoband interval sets.
- `pm.gdb_create()` builds a database from FASTA files you already have.

## Quick Start: Prebuilt Genomes

The easiest way to create a database is with `pm.gdb_create_genome()`. This downloads a prebuilt, ready-to-use database archive from a hosted repository and initializes it automatically.

```python
import pymisha as pm

pm.gdb_create_genome("hg19")  # Human, GRCh37
pm.gdb_create_genome("hg38")  # Human, GRCh38
pm.gdb_create_genome("mm9")   # Mouse, NCBI37
pm.gdb_create_genome("mm10")  # Mouse, GRCm38
pm.gdb_create_genome("mm39")  # Mouse, GRCm39
```

By default the database directory is created under the current working directory with the genome name (e.g., `./hg38/`). You can control the location with the `path` parameter:

```python
pm.gdb_create_genome("hg38", path="/data/genomes")
# Creates /data/genomes/hg38/
```

!!! tip "Checksum verification"
    By default, `gdb_create_genome` verifies a SHA-256 checksum after downloading the archive. You can disable this with `verify_checksum=False` if needed, but it is recommended to keep it enabled.

After `gdb_create_genome` completes, the database is already initialized -- you can start querying immediately:

```python
pm.gdb_create_genome("hg38", path="/data/genomes")
pm.gintervals_all()  # One row per chromosome: its name, 0 and its size
```

## Building From Source: `gdb_build_genome`

`pm.gdb_build_genome()` looks a genome name up in a registry, downloads its sequence from the upstream source, builds the database and initializes it. With `sets=` it also installs annotation interval sets (`genes` gives `tss` / `exons` / `utr3` / `utr5`; `rmsk`, `cgi` and `cytoband` give the repeat, CpG-island and cytoband sets).

```python
import pymisha as pm

# Sequence only
pm.gdb_build_genome("hg38", path="/data/genomes/hg38")

# Sequence plus annotations
pm.gdb_build_genome(
    "mm39",
    path="/data/genomes/mm39",
    sets=("genes", "rmsk", "cgi", "cytoband"),
)
```

The bundled registry builds these names from the UCSC Golden Path: **hg19**, **hg38**, **mm9**, **mm10**, **mm39**, **rn6**, **rn7**, **dm6**, **ce11**, **sacCer3** and **danRer11**. `pm.gdb_list_genomes()` lists every name the registry chain resolves and `pm.gdb_genome_info("hg38")` shows its recipe.

For a UCSC assembly the build downloads the whole-genome `https://hgdownload.soe.ucsc.edu/goldenPath/<assembly>/bigZips/<assembly>.fa.gz` (about 1 GB for hg38) into a temporary directory. Every contig in that file is kept under its UCSC name, including the `_random`, `chrUn_` and `_alt` contigs, as R misha's `gdb.build_genome` does. Use `format="per-chromosome"` for the per-chromosome layout; the default is `"indexed"`.

!!! tip "Prebuilt or from source?"
    `gdb_create_genome("hg38")` downloads a database that is ready to use, with annotations, and is the faster choice for the five genomes it covers. `gdb_build_genome` covers the other registered genomes, genomes you add to a registry of your own, and fresh builds from the current upstream files.

### Other sources and custom registries

A registry is a YAML file mapping names to recipes. Pass one with `registry=`, set `$PYMISHA_GENOME_REGISTRY` (a file that does not exist is left out with a warning), or put a `misha.yaml` in the working directory; the bundled registry is consulted last. Each recipe names a `source`:

```yaml
version: 1
genome:
  hg38:     {source: ucsc, assembly: hg38}                  # UCSC Golden Path
  t2t:      {source: ucsc-hub, accession: GCA_009914755.4}  # UCSC GenArk hub
  grcm39:   {source: ncbi, accession: GCF_000001635.27}     # NCBI Datasets
  mm10_s3:  {source: s3, name: mm10}                        # prebuilt archive
  mydb:     /shared/genomes/mydb                            # existing groot
```

```python
pm.gdb_build_genome("t2t", registry="genomes.yaml", path="/data/genomes/t2t")
```

To add annotation sets to a database that already exists, use `pm.gdb_install_intervals(groot, source, sets=...)`. Only `ucsc`, `ucsc-hub` and `ncbi` recipes provide annotations. `naming="tgdb"` stores the sets under the Tanay lab names (`intervs.global.tss`, `intervs.global.exon`, ...), and `"blacklist"` in `sets` adds the ENCODE blacklist. `pm.gdb_install_gc_track(groot)` builds the `seq.G_or_C` track from the sequence.

To open a database by name, list the names in `~/.misha.yaml` (the file misha.ext's `gset_genome` reads) and call `pm.gdb_init_genome("hg38")`:

```yaml
genome:
  hg38: /data/genomes/hg38
  mm10: /data/genomes/mm10
```

## Manual Database Creation from UCSC

If you need to create a database for a genome not covered by `gdb_create_genome`, or if you want to build from the latest UCSC files directly, you can use `pm.gdb_create()` with local FASTA files.

The general workflow is:

1. Download chromosome FASTA files from UCSC
2. Call `pm.gdb_create()` with the paths to those files
3. Initialize the database with `pm.gdb_init()`

!!! note "FTP vs HTTPS"
    UCSC provides genome data via both FTP and HTTPS. The examples below use HTTPS URLs (`https://hgdownload.soe.ucsc.edu/...`), which work in most environments without requiring an FTP client.

### Downloading Chromosome Files

You can download chromosome FASTA files using Python directly, or with command-line tools like `wget` or `curl`.

=== "Python"

    ```python
    import urllib.request
    from pathlib import Path

    genome = "hg38"
    base_url = f"https://hgdownload.soe.ucsc.edu/goldenPath/{genome}/chromosomes"
    chroms = [f"chr{c}" for c in list(range(1, 23)) + ["X", "Y", "M"]]

    download_dir = Path(f"{genome}_fasta")
    download_dir.mkdir(exist_ok=True)

    for chrom in chroms:
        url = f"{base_url}/{chrom}.fa.gz"
        dest = download_dir / f"{chrom}.fa.gz"
        if not dest.exists():
            print(f"Downloading {chrom}...")
            urllib.request.urlretrieve(url, dest)
    ```

=== "wget"

    ```bash
    GENOME=hg38
    BASE=https://hgdownload.soe.ucsc.edu/goldenPath/${GENOME}/chromosomes
    mkdir -p ${GENOME}_fasta
    for CHR in $(seq 1 22) X Y M; do
        wget -P ${GENOME}_fasta ${BASE}/chr${CHR}.fa.gz
    done
    ```

=== "curl"

    ```bash
    GENOME=hg38
    BASE=https://hgdownload.soe.ucsc.edu/goldenPath/${GENOME}/chromosomes
    mkdir -p ${GENOME}_fasta
    for CHR in $(seq 1 22) X Y M; do
        curl -o ${GENOME}_fasta/chr${CHR}.fa.gz ${BASE}/chr${CHR}.fa.gz
    done
    ```

### Building the Database

Once the FASTA files are downloaded, create the database:

```python
import pymisha as pm
from pathlib import Path

genome = "hg38"
download_dir = Path(f"{genome}_fasta")

# Collect all chromosome FASTA files
chroms = [f"chr{c}" for c in list(range(1, 23)) + ["X", "Y", "M"]]
fasta_files = [str(download_dir / f"{chrom}.fa.gz") for chrom in chroms]

# Create the database
pm.gdb_create(genome, fasta_files, verbose=True)

# Initialize
pm.gdb_init(genome)
```

!!! info "Database format"
    By default, `gdb_create` uses the `"indexed"` format, which stores all sequences in a single `genome.seq` file with an accompanying `genome.idx` index. This is the recommended format. You can also use `db_format="per-chromosome"` to store one `.seq` file per contig, which can then be converted later with `pm.gdb_convert_to_indexed()`.

---

## Genome-Specific Examples

Below are complete examples for each supported genome. The chromosome lists differ between human (1-22, X, Y, M) and mouse (1-19, X, Y, M).

### hg19 (Human, GRCh37)

```python
import pymisha as pm
from pathlib import Path

base_url = "https://hgdownload.soe.ucsc.edu/goldenPath/hg19/chromosomes"
chroms = [f"chr{c}" for c in list(range(1, 23)) + ["X", "Y", "M"]]
fasta_files = [f"{base_url}/{chrom}.fa.gz" for chrom in chroms]

# Download locally first, then create
# (see download examples above)
download_dir = Path("hg19_fasta")
local_files = [str(download_dir / f"{chrom}.fa.gz") for chrom in chroms]

pm.gdb_create("hg19", local_files)
pm.gdb_init("hg19")
```

UCSC data URLs:

- Chromosomes: `https://hgdownload.soe.ucsc.edu/goldenPath/hg19/chromosomes/`
- Gene annotations: `https://hgdownload.soe.ucsc.edu/goldenPath/hg19/database/knownGene.txt.gz`
- Gene cross-references: `https://hgdownload.soe.ucsc.edu/goldenPath/hg19/database/kgXref.txt.gz`

### hg38 (Human, GRCh38)

```python
import pymisha as pm
from pathlib import Path

base_url = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes"
chroms = [f"chr{c}" for c in list(range(1, 23)) + ["X", "Y", "M"]]

download_dir = Path("hg38_fasta")
local_files = [str(download_dir / f"{chrom}.fa.gz") for chrom in chroms]

pm.gdb_create("hg38", local_files)
pm.gdb_init("hg38")
```

UCSC data URLs:

- Chromosomes: `https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/`
- Gene annotations: `https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/knownGene.txt.gz`
- Gene cross-references: `https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/kgXref.txt.gz`

### mm9 (Mouse, NCBI37)

```python
import pymisha as pm
from pathlib import Path

base_url = "https://hgdownload.soe.ucsc.edu/goldenPath/mm9/chromosomes"
chroms = [f"chr{c}" for c in list(range(1, 20)) + ["X", "Y", "M"]]

download_dir = Path("mm9_fasta")
local_files = [str(download_dir / f"{chrom}.fa.gz") for chrom in chroms]

pm.gdb_create("mm9", local_files)
pm.gdb_init("mm9")
```

UCSC data URLs:

- Chromosomes: `https://hgdownload.soe.ucsc.edu/goldenPath/mm9/chromosomes/`
- Gene annotations: `https://hgdownload.soe.ucsc.edu/goldenPath/mm9/database/knownGene.txt.gz`
- Gene cross-references: `https://hgdownload.soe.ucsc.edu/goldenPath/mm9/database/kgXref.txt.gz`

### mm10 (Mouse, GRCm38)

```python
import pymisha as pm
from pathlib import Path

base_url = "https://hgdownload.soe.ucsc.edu/goldenPath/mm10/chromosomes"
chroms = [f"chr{c}" for c in list(range(1, 20)) + ["X", "Y", "M"]]

download_dir = Path("mm10_fasta")
local_files = [str(download_dir / f"{chrom}.fa.gz") for chrom in chroms]

pm.gdb_create("mm10", local_files)
pm.gdb_init("mm10")
```

UCSC data URLs:

- Chromosomes: `https://hgdownload.soe.ucsc.edu/goldenPath/mm10/chromosomes/`
- Gene annotations: `https://hgdownload.soe.ucsc.edu/goldenPath/mm10/database/knownGene.txt.gz`
- Gene cross-references: `https://hgdownload.soe.ucsc.edu/goldenPath/mm10/database/kgXref.txt.gz`

### mm39 (Mouse, GRCm39)

```python
import pymisha as pm
from pathlib import Path

base_url = "https://hgdownload.soe.ucsc.edu/goldenPath/mm39/chromosomes"
chroms = [f"chr{c}" for c in list(range(1, 20)) + ["X", "Y", "M"]]

download_dir = Path("mm39_fasta")
local_files = [str(download_dir / f"{chrom}.fa.gz") for chrom in chroms]

pm.gdb_create("mm39", local_files)
pm.gdb_init("mm39")
```

UCSC data URLs:

- Chromosomes: `https://hgdownload.soe.ucsc.edu/goldenPath/mm39/chromosomes/`
- Gene annotations: `https://hgdownload.soe.ucsc.edu/goldenPath/mm39/database/knownGene.txt.gz`
- Gene cross-references: `https://hgdownload.soe.ucsc.edu/goldenPath/mm39/database/kgXref.txt.gz`

---

## Gene Annotations

!!! note "Installing gene annotations"
    The `genes_file` / `annots_file` / `annots_names` parameters of
    `pm.gdb_create()` are accepted for API compatibility but are **not** acted on
    (no gene import happens at `gdb_create` time). Install gene annotations
    instead with **`pm.gdb_install_intervals()`** (into an existing genome), or
    build a genome together with its gene sets in one step via
    **`pm.gdb_build_genome()`**. Both populate the `tss` / `exons` / `utr3` /
    `utr5` interval sets, each carrying `strand` (`1` / `-1`, `0` where
    overlapping features on opposite strands were merged), `name` (transcript
    accession) and `geneName` (gene symbol) columns.

## Restriction fragments for a new genome

Programs for 4C, Hi-C and single-cell Hi-C data that work at the level of restriction fragments (umi4cPackage, schic2, the map3c pipeline, and `pm.gtrack_2d_import_contacts()` with `fends=`) need tables of the fragments and fragment ends ("fends") of the genome for the enzyme of the experiment, kept in a directory called `redb`. `pm.gdb_install_redb()` makes them from the sequence of any database, one enzyme at a time:

```python
pm.gdb_install_redb("/data/genomes/dm6", "GATC")      # DpnII or MboI
pm.gdb_install_redb("/data/genomes/dm6", "AAGCTT")    # HindIII
```

This writes the text files `GATC.frags`, `GATC.fends`, `GATC.frags_cont`, `GATC_flen`, `GATC_gc`, `feGATC_flen` and `feGATC_gc` in `/data/genomes/dm6/seq/redb`, and the tracks `redb.GATC_flen`, `redb.GATC_gc`, `redb.feGATC_flen` and `redb.feGATC_gc`. The files are, byte for byte, those of the Perl scripts these programs came with; the columns, and the properties of the old format that are kept, are listed in the [reference][pymisha.gdb_install_redb]. The fends file is the one the contacts import takes:

```python
pm.gtrack_2d_import_contacts("hic.s2", "S2 cells", "s2.adj",
                             fends="/data/genomes/dm6/seq/redb/GATC.fends")
```

Here `s2.adj` holds counts of fend pairs (columns `fend1`, `fend2`, `count`). Read pairs in a `.pairs` file (pairtools, 4DN) need no such file: the import assigns each read to a fragment end itself.

```python
pm.gtrack_2d_import_contacts("hic.s2", "S2 cells", "s2.dedup.pairs.gz", min_mapq=30,
                             fends="/data/genomes/dm6/seq/redb/GATC.fends")
```

The assignment is that of the old script `sampair2adj.pl`: a read belongs to the fragment with the nearest end, is placed at the end it points to, and pairs with both reads in one fragment, or with a read 5 kb or more from any fragment end, are skipped. The [reference][pymisha.gtrack_2d_import_contacts] gives the rule in full. Remove duplicates first (`pairtools dedup`), as the import does not look for them, though it skips the lines pairtools marked. A track of fragment ends and a track of read positions (the same call without `fends=`) differ in where the contacts lie, so use one kind for all the samples of a comparison.

- The enzyme is given by its recognition sequence: one palindromic site of A, C, G and T. Ambiguous sites (`GANTC`) and mixes of enzymes are refused.
- Fend ids are numbered along the chromosomes in the order of the database. They have a meaning only together with the `.fends` file they came from, so contact files made with an older `.fends` file still need that file.
- A linked database (`pm.gdb_create_linked()`) shares its `seq/` with its parent, so there `redb_dir=`, a directory of your own for the text files, is required. The tracks go to the linked database.
- With the path of a FASTA genome as the first argument, only the text files are written, to `redb_dir=`.

**Mappability.** umi4cPackage also reads the mappability of the fragments, from the files `GATC_map` and `feGATC_map` and the tracks of the same name. They are made when `mapab_track` is given, a track or track expression that is averaged over each fragment:

```python
pm.gdb_install_redb("/data/genomes/hg38", "GATC", mapab_track="mapab.umap_k50 * 5")
```

umi4cPackage uses the fragment ends whose value is over 3 on a scale of 0 to 5. [A mappability track for a genome](#a-mappability-track-for-a-genome), below, says how to get a track of 0 to 1 for a genome, and what `* 5` makes of it.

If every fragment is to count as mappable, pass a number: `mapab_track=5`.

## A mappability track for a genome

Mappability is a value between 0 and 1 for each base of a genome: how much of the reads of length k that cover it have only one place to map to. pymisha does not compute it. Human, mouse and a few other assemblies have published files; for any other genome, an edited one included, a program computes it from the FASTA file.

**Which k.** The length of the part of the read that is mapped to the genome. A longer k makes more of the genome mappable: of the GATC fragments of dm6, 82% are over 3 on the 0 to 5 scale with k = 36, 84% with 50 and 87% with 100. If there is no file for your length, take the nearest shorter one.

### From a published file

[Umap](https://bismap.hoffmanlab.org) has files of hg19, hg38, mm9 and mm10 for k = 24, 36, 50 and 100, at `https://bismap.hoffmanlab.org/raw/<assembly>/k<k>.umap.<format>.gz`. Take the "multi-read" mappability, the fraction of the k-mers over a base that occur once in the genome, in one of two formats with the same values: `wg` (WIG, 61 MB for mm10 and k = 50) or `bedgraph` (1.5 GB). `bed` is another measure: whether at least one such k-mer covers the base. The WIG files are also on [Zenodo](https://zenodo.org/records/800645), under the GPL 2.0 license; the paper to cite is [Karimzadeh et al. 2018](https://doi.org/10.1093/nar/gky677).

```bash
curl -O https://bismap.hoffmanlab.org/raw/mm10/k50.umap.wg.gz
```

```python
pm.gdb_init("/data/genomes/mm10")
pm.gdir_create("mapab")
pm.gtrack_import("mapab.umap_k50", "Umap multi-read mappability, k=50",
                 "k50.umap.wg.gz", binsize=10, defval=0)
```

- The file has a line for every base, 10 GB unzipped. The import took a minute and 170 MB of memory: it reads the file as it unzips it, with no copy on disk.
- `defval=0` is needed: the files leave out the bases whose value is 0. Without it these bins are NaN, which an average skips, so a fragment that is half unmappable looks fully mappable.
- The files cover only the assembled chromosomes. With `defval=0`, the `_random` and `chrUn_` contigs get 0 throughout.
- T2T-CHM13 (hs1), mm39 and danRer11 have bigWig files only, linked from the same page; UCSC has [hg38](https://hgdownload.soe.ucsc.edu/gbdb/hg38/hoffmanMappability/) and [hs1](https://hgdownload.soe.ucsc.edu/gbdb/hs1/hoffmanMappability/) as bigWig. `pm.gtrack_import()` reads them in the same way.

### For any other genome

[GenMap](https://github.com/cpockrandt/genmap) counts, exactly and on both strands, how many times the k-mer at each position occurs in the genome, and gives 1 / count. It is no longer maintained, but version 1.3.0 installs from bioconda and runs:

```bash
conda create -n genmap -c conda-forge -c bioconda genmap
```

```python
pm.gdb_init("/data/genomes/sacCer3")
pm.gdb_export_fasta("genome.fa")
```

```bash
genmap index -F genome.fa -I genome_idx
genmap map -K 50 -E 0 -T 8 -I genome_idx -O genome_k50 -bg    # writes genome_k50.bedgraph
```

```python
pm.gdir_create("mapab")
pm.gtrack_import("mapab.genmap_k50_starts", "GenMap 1.3.0, k=50 e=0, at the start of the k-mer",
                 "genome_k50.bedgraph", binsize=10, defval=0)

# GenMap gives the value of a k-mer to the base where it starts. The mean over the k-mers
# that cover a base takes in the starts up to k - 1 = 49 bases before it.
pm.gvtrack_create("covering", "mapab.genmap_k50_starts", "avg", sshift=-49)
pm.gtrack_create("mapab.genmap_k50", "GenMap 1.3.0, k=50 e=0, average of the k-mers over a base",
                 "covering", iterator=10)
```

| Genome | `genmap index` | `genmap map`, k = 50 | `gtrack_import` |
|---|---|---|---|
| sacCer3, 12 Mb | 2 s, 0.1 GB | 0.5 s with 8 threads, 0.1 GB | seconds |
| dm6, 144 Mb | 30 s, 1 GB | 10 s with 8 threads, 0.7 GB | 5 s |
| mm10, 2.7 Gb | 15 min, 28 GB | 4.5 min with 16 threads, 13 GB | 0.5 min, 0.2 GB |

`-T` is all the CPUs of the machine unless given. `-E 2` also counts places with up to 2 mismatches, which is stricter and slower (68 seconds instead of 10 for dm6). `defval=0` is needed here too, for the k-mers that contain an N and the last k - 1 bases of each chromosome.

[Newmap](https://github.com/hoffmangroup/newmap), by the group that made Umap, is maintained and also on bioconda. It gives the same measure as the Umap files (a k-mer that occurs twice counts 0, where GenMap gives 1/2), and needs no shift. It is much slower than GenMap: 10 minutes instead of 40 seconds for dm6, with 8 threads.

```bash
newmap index genome.fa
newmap search --num-threads=8 --search-range=50 --output-directory=genome_newmap genome.fa
newmap track --multi-read=genome_newmap_k50.wig 50 genome_newmap/*.unique.uint8
```

Import `genome_newmap_k50.wig` with `binsize=10, defval=0`.

### The scale of umi4cPackage

umi4cPackage uses the fragment ends whose `redb.fe<RE>_map` is over `TG3C.map_thresh`, which is 3. That scale is a count: the old pipeline cut the genome into reads of 36 bases every 10 bp, mapped them back, kept those that came back to their own place, extended them to 50 bp, and counted them. At most 5 cover a base, so 5 is fully mappable, and over 3 means that over 60% of the reads are. A track of 0 to 1 is brought to it by `* 5`:

```python
pm.gdb_install_redb("/data/genomes/mm10", "GATC", mapab_track="mapab.umap_k50 * 5")
```

The values are not those of the old tracks, but close. Against the 2016 mm10 track, over the 6.7 million GATC fragments:

| Track, `* 5` | Correlation | Fragments over 3 | On the other side of 3 than with the old track |
|---|---|---|---|
| the old track, not multiplied | | 78.4% | |
| GenMap, k = 36 | 0.995 | 78.6% | 1.1% |
| GenMap, k = 50 | 0.974 | 82.3% | 4.0% |
| Umap, k = 50 | 0.972 | 80.9% | 3.2% |
| Umap, k = 100 | 0.855 | 86.8% | 8.6% |

So take k = 36 to continue an analysis made with an old track. The GenMap track with the values at the starts, without the shift, gives 2.1% instead of 1.1%.

## Linked Databases

If you already have a genome database and want to create a separate workspace that shares the same sequence data, use `pm.gdb_create_linked()`:

```python
pm.gdb_create_linked("~/my_project", parent="/shared/genomes/hg38")
```

This creates a new database at `~/my_project` with a writable `tracks/` directory and symlinks to the parent's `seq/` and `chrom_sizes.txt`. This is useful for maintaining separate track collections without duplicating large sequence files.

## Converting to Indexed Format

If you have an older per-chromosome database (one `.seq` file per contig), you can convert it to the more efficient indexed format:

```python
pm.gdb_convert_to_indexed(
    groot="/path/to/mydb",
    convert_tracks=True,
    convert_intervals=True,
    remove_old_files=True,
    verbose=True,
)
```

## API Reference

| Function | Description |
|---|---|
| [`pm.gdb_create_genome()`][pymisha.gdb_create_genome] | Download and initialize a prebuilt genome |
| [`pm.gdb_build_genome()`][pymisha.gdb_build_genome] | Build a registered genome from its upstream source |
| [`pm.gdb_install_intervals()`][pymisha.gdb_install_intervals] | Install annotation interval sets into an existing database |
| [`pm.gdb_install_redb()`][pymisha.gdb_install_redb] | Write the restriction fragment files and tracks of an enzyme |
| [`pm.gdb_list_genomes()`][pymisha.gdb_list_genomes] | List the genomes the registry chain resolves |
| [`pm.gdb_create()`][pymisha.gdb_create] | Create a database from local FASTA files |
| [`pm.gdb_create_linked()`][pymisha.gdb_create_linked] | Create a linked database sharing sequence data |
| [`pm.gdb_convert_to_indexed()`][pymisha.gdb_convert_to_indexed] | Convert per-chromosome format to indexed |
| [`pm.gdb_init()`][pymisha.gdb_init] | Initialize a database connection |
