<table><tr>
<td>

# PyMisha

[![PyPI](https://img.shields.io/pypi/v/pymisha.svg)](https://pypi.org/project/pymisha/)
[![CI](https://github.com/tanaylab/pymisha/actions/workflows/ci.yml/badge.svg)](https://github.com/tanaylab/pymisha/actions/workflows/ci.yml)

Python interface for [misha](https://github.com/tanaylab/misha) genomic databases. PyMisha provides full read/write access to misha track databases with C++ streaming backends for genome-scale operations.

</td>
<td>
<img src="docs/assets/logo.png" alt="PyMisha" width="300">
</td>
</tr></table>

## Use it from Claude Code or Codex

Install the pymisha plugin from inside your agent, then ask it for what you need in plain words: it installs pymisha, sets up a genome and writes the code, following the pymisha guides.

**Claude Code** (type in the session):

```
/plugin install pymisha --marketplace tanaylab/pymisha
/reload-plugins
```

(Before Claude Code 2.1.275: `/plugin marketplace add tanaylab/pymisha`, then `/plugin install pymisha@pymisha`.)

**Codex**: type `/plugins`, choose *Add marketplace*, enter `tanaylab/pymisha` and install `pymisha`. Or from a shell: `codex plugin marketplace add tanaylab/pymisha && codex plugin add pymisha@pymisha`. Start a new session to load it.

Then, for example:

> Install pymisha in this project's environment and open the example database.
>
> Get hg38 into /data/genomes and plot the GC content around TSSs.

The plugin's `using-pymisha` skill has the agent read the guides that match your installed pymisha before it writes code; `importing-tracks` covers bringing bigWig, BED, BAM and other files in. More in [Using pymisha with an LLM agent](#using-pymisha-with-an-llm-agent).

## Features

- **1D and 2D track support:** Dense, sparse, array, and 2D (rectangle/point) tracks with full CRUD operations.
- **C++ streaming backends:** Extraction, summary, quantiles, distribution, lookup, segmentation, Wilcoxon tests, correlation, and sampling all stream through C++ for performance.
- **Virtual tracks:** Computed-on-the-fly track views with filtering, shifting, and 30+ aggregation functions.
- **Interval operations:** Union, intersection, difference, canonicalization, neighbors, annotation, normalization, random generation, and liftover.
- **Sequence analysis:** Extraction, k-mer counting, PWM/PSSM scoring, and Markov-chain synthesis (`gsynth`).
- **Database management:** Create, link, convert, and manage misha-compatible genomic databases.
- **R misha compatibility:** Reads and writes the same on-disk formats as R misha (208 of the 213 functions R misha 5.24 exports, [counted by name](https://tanaylab.github.io/pymisha/guides/parity/#coverage)).

## Installation

```bash
pip install pymisha
```

Pre-built wheels are available for Linux (x86_64) and macOS (x86_64 and arm64), Python 3.10-3.14.

Reading and writing figwig (`.fw`) multi-track files (`gtrack_import_figwig`, `gtrack_export_figwig`) needs the optional [figwig](https://github.com/jmschrei/figwig) package:

```bash
pip install "pymisha[figwig]"
```

Writing cooler files (`.cool`, `.mcool`) of 2D contact tracks (`gtrack_2d_export_cool`) and importing them (`gtrack_2d_import_cool`) needs the optional [h5py](https://www.h5py.org) package:

```bash
pip install "pymisha[cool]"
```

To install from source (requires a C++17 compiler and the zlib headers, `zlib1g-dev` on Debian and Ubuntu; pip fetches the numpy it builds against):

```bash
pip install -e ".[dev]"
```

Contributors: enable the repo's pre-push hook, which runs the `ruff` and `mypy` checks CI runs:

```bash
git config core.hooksPath .githooks
```

## Quick start

PyMisha ships with a built-in examples database so you can start exploring immediately -- no external data needed:

```python
import pymisha as pm

# Option 1: one-liner to load the bundled examples database
pm.gdb_init_examples()

# Option 2: equivalent explicit form
pm.gsetroot(pm.gdb_examples_path())

# List available tracks and extract data
print(pm.gtrack_ls())
print(pm.gextract("dense_track", pm.gintervals("chr1", 0, 1000)))
```

To connect to your own misha database, use `gsetroot`:

```python
import pymisha as pm

# Initialize the database
pm.gsetroot("/path/to/misha_db")

# Create intervals and extract data
intervals = pm.gintervals_from_strings(["chr1:0-1000", "chr1:2000-2600"])
out = pm.gextract("track1", intervals, iterator=100)

# Filter and summarize
filtered = pm.gscreen("track1 > 0.5", intervals)
stats = pm.gsummary("track1", intervals)
```

## Thread safety

PyMisha inherits R misha's single-threaded design. Keep the following constraints in mind:

- **Calls run one at a time.** All module-level state (`_GROOT`, `_UROOT`, `_VTRACKS`, `CONFIG`) is process-global. Calls from different threads do not run in parallel: a call waits until the call of another thread has ended. So a call must not wait on another thread's call: a progress callback that waits for a pymisha call running in another thread (for example through a thread pool) never returns. Changing the database, virtual tracks or `CONFIG` in one thread affects the calls of the others.
- **One database per process.** You cannot have two databases open simultaneously; `gsetroot()` replaces the active database globally.
- **`CONFIG` is global.** Changing settings like `max_processes` affects every subsequent operation in the process.
- **Multiprocessing uses `fork()`.** The C++ backend parallelizes via `fork()` with shared memory (mmap) and semaphores. This is transparent to the caller but means PyMisha should not be used inside already-forked worker processes or with `fork`-unsafe libraries.

## Examples

Using the built-in example database:

```python
import pymisha as pm

# Quickest way to get started
pm.gdb_init_examples()

# Or equivalently, using gsetroot with the examples path
pm.gsetroot(pm.gdb_examples_path())

print(pm.gtrack_ls())
print(pm.gextract("dense_track", pm.gintervals("chr1", 0, 1000)))
```

## Creating a genome database

PyMisha ships prebuilt genome databases for common assemblies. Download and set up with a single call:

```python
import pymisha as pm

# Download a prebuilt genome (mm9, mm10, mm39, hg19, hg38)
pm.gdb_create_genome("hg38", path="/data/genomes")   # creates /data/genomes/hg38/
pm.gsetroot("/data/genomes/hg38")

pm.gintervals_all()  # verify it worked: one row per chromosome
```

To build a database from your own FASTA files (e.g. a custom assembly):

```python
pm.gdb_create("/data/my_genome", "genome.fa.gz", verbose=True)
pm.gsetroot("/data/my_genome")
```

See the [Creating Genome Databases](https://tanaylab.github.io/pymisha/tutorials/genomes/) tutorial for UCSC download workflows and advanced options.

## Optional dependencies

pip installs numpy, pandas and PyYAML with pymisha. The packages below are imported only by the functions that need them:

- `torch`: the functions that take `device=`, `gextract_torch`, `GpuWindows`, `gseq_extract_edited` and `ml.torch_loader`.
- `h5py`: `gtrack_2d_export_cool` and `gtrack_2d_import_cool` (`pip install "pymisha[cool]"`).
- `figwig`: `gtrack_import_figwig` and `gtrack_export_figwig` (`pip install "pymisha[figwig]"`).
- `zarr` (version 3 or later): `gextract_to_npy` to a path ending in `.zarr`.
- `rich` or `tqdm`: the progress bars; without them progress is printed as text.

R is not needed: files that R misha wrote are read by pymisha itself. When `Rscript` is installed, `gdb_set_readonly_attrs` uses it to write the list in R's format.

## Using pymisha with an LLM agent

Coding agents (Claude Code, Codex, Copilot, Cursor) writing pymisha analysis code can pre-load these reference docs into context for fewer hallucinated APIs and more idiomatic recipes:

- [agent-guides/pymisha-core.md](agent-guides/pymisha-core.md) — concepts, chooser tables, everyday recipes.
- [agent-guides/pymisha-advanced.md](agent-guides/pymisha-advanced.md) — 2D/Hi-C, PWM, import/export, new genomes, gsynth.
- [agent-guides/pymisha-anti-patterns.md](agent-guides/pymisha-anti-patterns.md) — silent footguns cross-referenced from the above.
- [agent-guides/skills/importing-tracks/SKILL.md](agent-guides/skills/importing-tracks/SKILL.md) — full track-import reference.

**Install as a skill (Claude Code, Codex):** see [Use it from Claude Code or Codex](#use-it-from-claude-code-or-codex). The plugin adds the skills `using-pymisha` (the guides that match your installed pymisha, or the plugin's own copy for pymisha older than 0.28.0, plus how to install pymisha and a genome) and `importing-tracks`.

**Without the plugin.** Paste the block below into your agent at the start of a pymisha task. It points the agent at the raw files on GitHub, so it works without a local checkout:

```
Before writing any pymisha code, fetch and read:

- https://raw.githubusercontent.com/tanaylab/pymisha/main/agent-guides/pymisha-core.md  (mandatory: concepts + everyday recipes)
- https://raw.githubusercontent.com/tanaylab/pymisha/main/agent-guides/pymisha-anti-patterns.md  (silent footguns; cross-referenced from core)
- https://raw.githubusercontent.com/tanaylab/pymisha/main/agent-guides/pymisha-advanced.md  (consult on demand: 2D/Hi-C, PWM, import/export, new genomes)

Follow the conventions in those files. When you hit a recipe with an
"Avoid:" block, treat it as a hard rule.
```

The guides are also installed with the package, in the directory `pm.gagent_guides_path()` returns (`python -c "import pymisha; print(pymisha.gagent_guides_path())"`); that copy matches the installed version, where `main` may be ahead of it.

Pin to a release tag for stability by replacing `main` with any tag that contains `agent-guides/`. The `skills/importing-tracks/SKILL.md` guide listed above is load-on-demand; pull it in only when the task specifically calls for track import.

The guides mirror the equivalent set in [R misha](https://github.com/tanaylab/misha/tree/master/agent-guides) — same section numbering, same recipes, translated to the pymisha API.

## Missing features

Compared to R misha, the following are not yet implemented:

- **Legacy conversion:** `gtrack.convert` (for migrating old 2D formats).
- **R-specific helpers**, which are not planned: `gcluster.run`, `gwget`, `gdb.install_gff3_converter` and `gdb.install_gtf_converter`.

The [parity notes](https://tanaylab.github.io/pymisha/guides/parity/) list every known difference.

## License

MIT. See [LICENSE](LICENSE) for details.
