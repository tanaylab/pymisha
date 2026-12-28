# Database

Functions for initializing, configuring, and managing genomic databases, including directory operations, genome creation, and exporting or editing the genome sequence.

## The cache of track names

Opening a database (`gdb_init`, `gsetroot`) reads the names of its tracks and interval sets from `<groot>/.db.cache`, the file R misha keeps them in, instead of scanning `tracks/`, which takes seconds to minutes in a database of 10^5 tracks on a network file system; the session lists the names of a dataset loaded with `gdataset_load` the same way. The cache is used only when it is not marked dirty and `<groot>/.db.cache.stamps` shows that it holds the names of the last scan and that no directory under `tracks/` changed since. A track or interval set added, removed or renamed by pymisha, by R misha or by hand therefore gives a rescan, which writes both files again; `gdb_reload` always rescans.

A session lists the names when it opens the database and at `gdb_reload`. A track that another session or process creates later, or that is copied into `tracks/` by hand, is not listed until then, as in R misha; an error that names it ends with its directory and the advice to call `gdb_reload()`. An interval set is looked for on disk by name, so one added later is loaded without a reload, though `gintervals_ls` lists it only after one.

The two packages share the cache: pymisha writes in `.db.cache` the names R misha's own scan finds, marks the cache dirty (`.db.cache.dirty.<token>` and `.db.cache.dirty`) after each write to the database, and takes R misha's lock (`.db.cache.lock`) to write it. A lock older than 30 seconds, left by a session that was killed, is broken; its age is taken by the clock of the file system that holds it, not by the clock of the machine, which may disagree with it. Nothing is written to a database root that cannot be written; such a database is scanned at each open unless a session that can write it left valid stamps. A database with a directory under `tracks/` on another file system than its root (`tracks/` itself, or a directory of tracks, linked from elsewhere) is scanned at each open too: the stamps are timed by the clock of the root's file system, which may disagree with the other one's.

## Leftovers of interrupted writes

A track writer builds the track in a hidden staging directory, `.<name>.tmp.<host>-<pid>.<random>`, and renames it into place once it is complete; a removed track or interval set is renamed to `.trash.<name>.<pid>.<random>` and deleted in the background. A process that is killed leaves these behind, hidden from the track lists. `gdb_init` and `gsetroot` remove them from `tracks/` when the current user owns it: those older than 24 hours, and a staging directory at once when the process that made it on this machine is gone. Opening a database of another user's, to read it, removes nothing in it, and `gdir_cd`, `gdataset_load` and `gdb_reload` remove nothing in any database. `gtrack_modify`, `gtrack_copy` and the Parquet and figwig imports also remove them from the directory they write into, whoever owns it.

::: pymisha.gdb_init
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gsetroot
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gdb_reload
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gdb_mark_cache_dirty
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gdb_unload
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gwith_db
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gwith_config
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gmax_processes
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gdb_info
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gdb_examples_path
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gagent_guides_path
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gchrom_names
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gdb_init_examples
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gdb_create
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gdb_create_genome
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gdb_create_linked
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gdb_convert_to_indexed
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gdb_subset
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gdb_export_fasta
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.ggenome_implant
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.ggenome_transplant
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gdb_list_genomes
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gdb_genome_info
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gdb_build_genome
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gdb_install_intervals
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gdb_install_gc_track
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gdb_install_redb
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gdb_init_genome
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gdb_get_readonly_attrs
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gdb_set_readonly_attrs
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gdir_cwd
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gdir_cd
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gdir_create
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gdir_rm
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gtrack_create_dirs
    options:
      show_root_heading: true
      heading_level: 3
