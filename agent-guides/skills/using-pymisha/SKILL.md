---
name: using-pymisha
description: Read BEFORE writing, reviewing, or debugging any pymisha (Python misha) genomic analysis code. Triggers - 'pymisha', 'import pymisha', pm.gextract, pm.gscreen, pm.gtrack_create, pm.gvtrack_create, pm.gintervals, 'misha in Python', 'install pymisha', 'set up pymisha', 'get hg38 / mm10 in pymisha'. The installed pymisha API differs from R misha and from memory; load this skill first, even for short snippets.
---

# using-pymisha

Before writing or reviewing pymisha code, read the pymisha agent guides in full. Prefer the copy installed with pymisha, which matches the installed version:

```bash
guides=$(python -c "import pymisha; print(pymisha.gagent_guides_path())" 2>/dev/null)
echo "${guides:-not installed}"
```

If that prints a directory, read `pymisha-core.md` and `pymisha-anti-patterns.md` from it. Otherwise (pymisha not importable here, or older than 0.28.0) read the copies that ship with this skill, two directories above this file (`../../pymisha-core.md`, `../../pymisha-anti-patterns.md`).

Mandatory on every pymisha task:

- `pymisha-core.md` - concepts, session bootstrap, everyday recipes.
- `pymisha-anti-patterns.md` - silent pitfalls, cross-referenced from core.

Load on demand:

- `pymisha-advanced.md` - 2D / Hi-C, PWM, import and export, new genomes, gsynth.
- `pymisha-advanced.md` §6d - a sequence model or a Python function as a virtual track source, the session cache of model outputs (`cache_key`), and variant effects with `gextract_variants`.
- `pymisha-advanced.md` §6e - virtual tracks on an edited genome (`gvtrack_create(edits=, anchor=)`): knock-outs and libraries next to the reference.
- the `importing-tracks` skill - choosing a track import function.

## Installing pymisha and a genome

When pymisha is missing (`python -c "import pymisha"` fails) or the user asks to set it up, install it into the environment the project uses (its venv or conda env, not the system Python):

```bash
pip install pymisha              # wheels: Linux x86_64, macOS x86_64/arm64, Python 3.10-3.14
pip install "pymisha[figwig]"    # only for gtrack_import_figwig / gtrack_export_figwig
pip install torch                # only for the GPU functions (gextract_torch, GpuWindows, gseq_extract_edited)
```

Check it, and get a database to work in:

```python
import pymisha as pm
print(pm.__version__)

pm.gdb_init_examples()            # small bundled database: nothing to download, good for a first try
pm.gdb_init_genome("hg38")        # an existing database by name, from misha.ext's .misha.yaml (lab setups)
pm.gdb_create_genome("hg38", path="/data/genomes")  # download a prebuilt mm9, mm10, mm39, hg19 or hg38, and open it
pm.gsetroot("/data/genomes/hg38")                    # later sessions: open it by path
pm.gsetroot("/data/genomes/hg38.fa")                 # or just sequence: an indexed FASTA (.fai), no tracks
```

`gdb_create_genome` downloads a whole genome database: ask the user where to put it before running it. For other assemblies, `gdb_build_genome` builds a database from a recipe (`gdb_list_genomes()` lists them), and `gdb_create` from local FASTA files; see `pymisha-advanced.md`.

