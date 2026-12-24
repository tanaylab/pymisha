<div style="display: flex; align-items: center; gap: 2em; margin-bottom: 1em;" markdown>
<div markdown>

# PyMisha

Python interface for [misha](https://github.com/tanaylab/misha) genomic databases with C++ streaming backends.

</div>
<div>
<img src="assets/logo.png" alt="PyMisha" width="300">
</div>
</div>

---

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

- **1D and 2D track support** - Dense, sparse, array, and 2D (rectangle/point) tracks with full CRUD
- **C++ streaming backends** - Extraction, summary, quantiles, distribution, lookup, and more
- **Virtual tracks** - Computed-on-the-fly views with 30+ aggregation functions
- **Interval operations** - Union, intersection, difference, neighbors, liftover, and more
- **Sequence analysis** - K-mer counting, PWM/PSSM scoring, Markov-chain synthesis
- **R misha compatibility** - Reads and writes the same on-disk formats (208 of the 213 functions R misha 5.24 exports, [counted by name](guides/parity.md#coverage))

## Quick Start

Get started instantly with the bundled examples database:

```python
import pymisha as pm

pm.gdb_init_examples()
# or equivalently: pm.gsetroot(pm.gdb_examples_path())

print(pm.gtrack_ls())
print(pm.gextract("dense_track", pm.gintervals("chr1", 0, 1000)))
```

To connect to your own misha database:

```python
import pymisha as pm

pm.gsetroot("/path/to/misha_db")
intervals = pm.gintervals_from_strings(["chr1:0-1000", "chr1:2000-2600"])
out = pm.gextract("track1", intervals, iterator=100)
```

## Installation

```bash
pip install pymisha
```

Pre-built wheels available for Linux (x86_64) and macOS (x86_64, arm64), Python 3.10--3.14.

Reading and writing figwig (`.fw`) multi-track files (`gtrack_import_figwig`, `gtrack_export_figwig`) needs the optional [figwig](https://github.com/jmschrei/figwig) package:

```bash
pip install "pymisha[figwig]"
```

Writing cooler files (`.cool`, `.mcool`) of 2D contact tracks (`gtrack_2d_export_cool`) and importing them (`gtrack_2d_import_cool`) needs the optional [h5py](https://www.h5py.org) package:

```bash
pip install "pymisha[cool]"
```

## Using pymisha with an LLM agent

Coding agents (Claude Code, Codex, Copilot, Cursor) writing pymisha code can pre-load these guides for fewer hallucinated APIs and more idiomatic recipes:

- [pymisha-core.md](https://github.com/tanaylab/pymisha/blob/main/agent-guides/pymisha-core.md) - concepts, chooser tables, everyday recipes. Start here.
- [pymisha-advanced.md](https://github.com/tanaylab/pymisha/blob/main/agent-guides/pymisha-advanced.md) - 2D/Hi-C, PWM, import/export, new genomes, gsynth.
- [pymisha-anti-patterns.md](https://github.com/tanaylab/pymisha/blob/main/agent-guides/pymisha-anti-patterns.md) - silent footguns cross-referenced from the above.
- [skills/importing-tracks](https://github.com/tanaylab/pymisha/blob/main/agent-guides/skills/importing-tracks/SKILL.md) - track import, loaded only when the task calls for it.

**Install as a skill (Claude Code, Codex):** see [Use it from Claude Code or Codex](#use-it-from-claude-code-or-codex).

**Without the plugin.** Paste this into your agent at the start of a pymisha task:

```
Before writing any pymisha code, fetch and read:

- https://raw.githubusercontent.com/tanaylab/pymisha/main/agent-guides/pymisha-core.md  (mandatory: concepts + everyday recipes)
- https://raw.githubusercontent.com/tanaylab/pymisha/main/agent-guides/pymisha-anti-patterns.md  (silent footguns; cross-referenced from core)
- https://raw.githubusercontent.com/tanaylab/pymisha/main/agent-guides/pymisha-advanced.md  (consult on demand: 2D/Hi-C, PWM, import/export, new genomes)

Follow the conventions in those files. When you hit a recipe with an
"Avoid:" block, treat it as a hard rule.
```

The guides are also installed with the package: `pymisha.gagent_guides_path()` returns their directory, and that copy matches the installed version. The docs site serves an [llms.txt](https://tanaylab.github.io/pymisha/llms.txt) index and the whole documentation as one Markdown file, [llms-full.txt](https://tanaylab.github.io/pymisha/llms-full.txt).

For Claude Code-style setups, putting `pymisha-core.md` (or all three) into the project's `CLAUDE.md` / `AGENTS.md` works too. The guides mirror [R misha's](https://github.com/tanaylab/misha/tree/master/agent-guides), translated to the pymisha API.
