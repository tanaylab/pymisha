---
name: using-pymisha
description: Read BEFORE writing, reviewing, or debugging any pymisha (Python misha) genomic analysis code. Triggers - 'pymisha', 'import pymisha', pm.gextract, pm.gscreen, pm.gtrack_create, pm.gvtrack_create, pm.gintervals, 'misha in Python'. The installed pymisha API differs from R misha and from memory; load this skill first, even for short snippets.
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
- the `importing-tracks` skill - choosing a track import function.
