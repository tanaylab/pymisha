# Database

Functions for initializing, configuring, and managing genomic databases, including directory operations, genome creation, and exporting or editing the genome sequence.

## The cache of track names

Opening a database (`gdb_init`, `gsetroot`) reads the names of its tracks and interval sets from `<groot>/.db.cache`, the file R misha keeps them in, instead of scanning `tracks/`, which takes seconds to minutes in a database of 10^5 tracks on a network file system; the session lists the names of a dataset loaded with `gdataset_load` the same way. The cache is used only when it is not marked dirty and `<groot>/.db.cache.stamps` shows that it holds the names of the last scan and that no directory under `tracks/` changed since. A track or interval set added, removed or renamed by pymisha, by R misha or by hand therefore gives a rescan, which writes both files again; `gdb_reload` always rescans.

The two packages share the cache: pymisha writes in `.db.cache` the names R misha's own scan finds, marks the cache dirty (`.db.cache.dirty.<token>` and `.db.cache.dirty`) after each write to the database, and takes R misha's lock (`.db.cache.lock`) to write it. Nothing is written to a database root that cannot be written; such a database is scanned at each open unless a session that can write it left valid stamps.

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
