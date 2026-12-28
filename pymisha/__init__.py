"""
PyMisha - Python wrapper for the misha Genomic Data Analysis Toolkit
"""

from __future__ import annotations

from typing import Any

# Make numpy available for expressions
import numpy as np  # noqa: F401

from . import _shared, ml
from ._gpu import GpuWindows, gextract_torch, gpu_clear
from ._gpu_edit import (
    gseq_edit_delete,
    gseq_edit_implant,
    gseq_edit_insert,
    gseq_edit_ism,
    gseq_edit_revcomp,
    gseq_edit_shuffle,
    gseq_edit_transplant,
    gseq_extract_edited,
    gseq_pwm_sample,
)
from ._iterator_policy import CartesianGridSpec, FixedRectPolicy, IntervalsPolicy, TrackRectsPolicy
from ._log import PymishaWarning
from ._model_bins import gseq_model_observed, gseq_model_to_intervals
from ._model_score import (
    gseq_model_info,
    gseq_model_intervals,
    gseq_model_score,
    gseq_model_score_iter,
    gtrack_create_from_model,
    gtrack_create_from_model_finish,
)
from ._shared import (  # noqa: F401 — imported for _PMLOCALS C++ bridge
    CONFIG,
    _checkroot,
    _chunk_slices,
    _df2pymisha,
    _iterated_intervals,
    _itr2pymisha,
    _make_progress_callback,
    _progress_context,
    _pymisha,
    _pymisha2df,
    gmax_processes,
    gwith_config,
)
from ._version import __version__ as __version__
from .analysis import gcis_decay, gcompute_strands_autocorr, gsegment, gwilcox
from .cool import gtrack_2d_export_cool, gtrack_2d_import_cool
from .dataset import (
    gdataset_example_path,
    gdataset_info,
    gdataset_load,
    gdataset_ls,
    gdataset_save,
    gdataset_unload,
)
from .db import (
    gagent_guides_path,
    gdb_examples_path,
    gdb_export_fasta,
    gdb_info,
    gdb_init,
    gdb_init_examples,
    gdb_mark_cache_dirty,
    gdb_reload,
    gdb_unload,
    gsetroot,
    gwith_db,
)
from .db_attrs import gdb_get_readonly_attrs, gdb_set_readonly_attrs
from .db_create import gdb_convert_to_indexed, gdb_create, gdb_create_genome, gdb_create_linked, gdb_subset
from .expr import _scan_namespace  # noqa: F401 - the C++ scan's namespace, through _PMLOCALS
from .extract import (
    gextract,
    gextract_2d_to_npy,
    gextract_matrix,
    gextract_to_npy,
    giterator_intervals_2d,
    gscreen,
)
from .figwig import gtrack_export_figwig, gtrack_import_figwig
from .gdir import (
    gdir_cd,
    gdir_create,
    gdir_cwd,
    gdir_rm,
    gtrack_create_dirs,
)
from .genome import gdb_build_genome, gdb_install_gc_track, gdb_install_intervals, gdb_install_redb
from .genome.registry import gdb_genome_info, gdb_init_genome, gdb_list_genomes
from .genome_edit import (
    ggenome_implant,
    ggenome_transplant,
)
from .gsynth import (
    GsynthModel,
    gsynth_bin_map,
    gsynth_cell_merge,
    gsynth_convert,
    gsynth_forbid_kmer,
    gsynth_load,
    gsynth_random,
    gsynth_replace_kmer,
    gsynth_sample,
    gsynth_save,
    gsynth_score,
    gsynth_train,
)
from .intervals import (
    gchrom_names,
    gintervals,
    gintervals_2d,
    gintervals_2d_all,
    gintervals_2d_band_intersect,
    gintervals_2d_convert_to_indexed,
    gintervals_2d_intersect,
    gintervals_2d_union,
    gintervals_all,
    gintervals_annotate,
    gintervals_canonic,
    gintervals_chrom_sizes,
    gintervals_convert_to_indexed,
    gintervals_coverage_fraction,
    gintervals_covered_bp,
    gintervals_dataset,
    gintervals_dbs,
    gintervals_diff,
    gintervals_exists,
    gintervals_expand,
    gintervals_force_range,
    gintervals_from_bed,
    gintervals_from_strings,
    gintervals_from_tuples,
    gintervals_import_bed,
    gintervals_import_bigwig,
    gintervals_import_genes,
    gintervals_import_gff,
    gintervals_import_vcf,
    gintervals_intersect,
    gintervals_is_bigset,
    gintervals_is_indexed,
    gintervals_load,
    gintervals_ls,
    gintervals_mapply,
    gintervals_mark_overlaps,
    gintervals_neighbors,
    gintervals_neighbors_directional,
    gintervals_neighbors_downstream,
    gintervals_neighbors_upstream,
    gintervals_normalize,
    gintervals_path,
    gintervals_promoters,
    gintervals_random,
    gintervals_rbind,
    gintervals_remove_overlaps,
    gintervals_repeat,
    gintervals_rm,
    gintervals_save,
    gintervals_union,
    gintervals_update,
    gintervals_window,
    giterator_cartesian_grid,
    giterator_intervals,
)
from .intervals_attr import (
    gintervals_attr_export,
    gintervals_attr_get,
    gintervals_attr_import,
    gintervals_attr_set,
)
from .intervals_mat import gintervals_from_mat, gintervals_to_mat
from .liftover import (
    gintervals_as_chain,
    gintervals_liftover,
    gintervals_load_chain,
    gtrack_liftover,
)
from .lookup import glookup, gtrack_lookup
from .ml import ChromSplit, gsample_matched, gsample_random, gsample_tiles, gsplit_chroms
from .motif_export import gseq_write_homer, gseq_write_jaspar, gseq_write_meme
from .motif_import import gseq_read_homer, gseq_read_jaspar, gseq_read_meme
from .pileup import gpileup
from .sequence import (
    gintervals_pwm_hits,
    grevcomp,
    gseq_comp,
    gseq_extract,
    gseq_kmer,
    gseq_kmer_dist,
    gseq_potts,
    gseq_pwm,
    gseq_pwm_edits,
    gseq_pwm_hits,
    gseq_rev,
    gseq_revcomp,
    gseq_shuffle,
)
from .summary import (
    gbins_quantiles,
    gbins_summary,
    gcor,
    gdist,
    gintervals_quantiles,
    gintervals_summary,
    gpartition,
    gquantiles,
    gsample,
    gsummary,
)
from .track_export import gtrack_export_bedgraph, gtrack_export_bigwig
from .track_fragments import gtrack_import_fragments
from .tracks import (
    gtrack_2d_convert_to_indexed,
    gtrack_2d_create,
    gtrack_2d_gen_insu_track,
    gtrack_2d_get_insu_borders,
    gtrack_2d_get_insu_doms,
    gtrack_2d_import,
    gtrack_2d_import_contacts,
    gtrack_array_create,
    gtrack_array_extract,
    gtrack_array_get_colnames,
    gtrack_array_import,
    gtrack_array_set_colnames,
    gtrack_attr_export,
    gtrack_attr_get,
    gtrack_attr_import,
    gtrack_attr_set,
    gtrack_convert_to_indexed,
    gtrack_copy,
    gtrack_create,
    gtrack_create_dense,
    gtrack_create_dense_direct,
    gtrack_create_empty_indexed,
    gtrack_create_pwm_energy,
    gtrack_create_sparse,
    gtrack_dataset,
    gtrack_dbs,
    gtrack_exists,
    gtrack_import,
    gtrack_import_mappedseq,
    gtrack_import_parquet,
    gtrack_import_set,
    gtrack_info,
    gtrack_ls,
    gtrack_modify,
    gtrack_mv,
    gtrack_path,
    gtrack_prefetch,
    gtrack_rm,
    gtrack_smooth,
    gtrack_var_get,
    gtrack_var_ls,
    gtrack_var_rm,
    gtrack_var_set,
    gtrack_writer,
    gtrack_writer_finish,
)
from .variants import gextract_variants
from .vtracks import (
    gvtrack_array_slice,
    gvtrack_cache_clear,
    gvtrack_clear,
    gvtrack_create,
    gvtrack_filter,
    gvtrack_info,
    gvtrack_iterator,
    gvtrack_iterator_2d,
    gvtrack_ls,
    gvtrack_rm,
    gwith_vtracks,
)
from .windows import ExtractedWindows, gextract_windows, gseq_onehot

# The C extension names this class "pymisha.error", so pickle (and hence
# multiprocessing error propagation) looks it up here. Without the alias any
# misha error raised inside a worker is replaced by an opaque PicklingError.
error = _pymisha.error

# Monkey-patch _pymisha.pm_dbreload so ANY caller (including tests that
# import the C extension directly) triggers Python-side cache
# invalidation.  The C++ side never mutates the track scan without
# pm_dbreload (or pm_dbinit / pm_dbunload) being called, so wrapping
# this entry point keeps the Python caches (track_names, computed-track
# types, expr-validation set) consistent with the C++ track_cache.
_original_pm_dbreload = _pymisha.pm_dbreload


def _pm_dbreload_with_invalidation(*args: Any, **kwargs: Any) -> Any:
    result = _original_pm_dbreload(*args, **kwargs)
    _shared._clear_track_names_cache()
    # Track *content* caches (computed-track types, global.percentile ranks, the 2D reader's
    # mmaps): see _shared._clear_track_content_caches.
    _shared._clear_track_content_caches()
    return result


_pymisha.pm_dbreload = _pm_dbreload_with_invalidation


def __getattr__(name: str) -> Any:
    # Expose live DB state variables instead of stale import-time snapshots.
    if name in {"_GROOT", "_UROOT", "_VTRACKS"}:
        return getattr(_shared, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    # Configuration
    'CONFIG',
    'gmax_processes',
    'gwith_config',
    'gwith_db',
    'gwith_vtracks',
    'PymishaWarning',
    'error',

    # Machine learning: splits and samplers; the dataset and loader are in the submodule
    'ml',
    'ChromSplit',
    'gsplit_chroms',
    'gsample_tiles',
    'gsample_random',
    'gsample_matched',

    # Database functions
    'gdb_init',
    'gdb_reload',
    'gdb_unload',
    'gdb_info',
    'gdb_mark_cache_dirty',
    'gdb_export_fasta',
    'gagent_guides_path',
    'gdb_examples_path',
    'gdb_init_examples',
    'gsetroot',
    'gdb_create',
    'gdb_create_genome',
    'gdb_create_linked',
    'gdb_build_genome',
    'gdb_genome_info',
    'gdb_init_genome',
    'gdb_install_gc_track',
    'gdb_install_intervals',
    'gdb_install_redb',
    'gdb_list_genomes',
    'gdb_convert_to_indexed',
    'gdb_subset',
    'gdb_get_readonly_attrs',
    'gdb_set_readonly_attrs',
    'gdataset_example_path',
    'gdataset_load',
    'gdataset_unload',
    'gdataset_ls',
    'gdataset_save',
    'gdataset_info',

    # Track functions
    'gextract',
    'gextract_matrix',
    'gextract_to_npy',
    'gextract_2d_to_npy',
    'gpileup',
    'gextract_windows',
    'gextract_torch',
    'gseq_extract_edited',
    'gseq_edit_implant',
    'gseq_edit_insert',
    'gseq_edit_delete',
    'gseq_edit_transplant',
    'gseq_edit_revcomp',
    'gseq_edit_shuffle',
    'gseq_edit_ism',
    'gseq_pwm_sample',
    'GpuWindows',
    'gpu_clear',
    'ExtractedWindows',
    'gextract_variants',
    'gscreen',
    'gsummary',
    'gquantiles',
    'gdist',
    'gpartition',
    'gsample',
    'gcor',
    'gbins_summary',
    'gbins_quantiles',
    'gcis_decay',
    'gcompute_strands_autocorr',
    'gsegment',
    'gwilcox',
    'gtrack_dbs',
    'gtrack_ls',
    'gtrack_info',
    'gtrack_exists',
    'gtrack_path',
    'gtrack_prefetch',
    'gtrack_dataset',
    'gtrack_create',
    'gtrack_create_dense',
    'gtrack_create_dense_direct',
    'gtrack_writer',
    'gtrack_writer_finish',
    'gtrack_create_sparse',
    'gtrack_import',
    'gtrack_import_mappedseq',
    'gtrack_import_fragments',
    'gtrack_import_parquet',
    'gtrack_import_figwig',
    'gtrack_import_set',
    'gtrack_rm',
    'gtrack_mv',
    'gtrack_copy',
    'gtrack_convert_to_indexed',
    'gtrack_create_empty_indexed',
    'gtrack_attr_get',
    'gtrack_attr_set',
    'gtrack_attr_export',
    'gtrack_attr_import',
    'gtrack_var_ls',
    'gtrack_var_get',
    'gtrack_var_set',
    'gtrack_var_rm',
    'gtrack_modify',
    'gtrack_smooth',
    'gtrack_2d_convert_to_indexed',
    'gtrack_2d_create',
    'gtrack_2d_export_cool',
    'gtrack_2d_gen_insu_track',
    'gtrack_2d_get_insu_borders',
    'gtrack_2d_get_insu_doms',
    'gtrack_2d_import',
    'gtrack_2d_import_contacts',
    'gtrack_2d_import_cool',
    'gtrack_array_create',
    'gtrack_array_extract',
    'gtrack_array_get_colnames',
    'gtrack_array_import',
    'gtrack_array_set_colnames',
    'gtrack_create_pwm_energy',
    'gtrack_export_bedgraph',
    'gtrack_export_bigwig',
    'gtrack_export_figwig',

    # Interval functions
    'gintervals',
    'gintervals_all',
    'gintervals_2d',
    'gintervals_2d_all',
    'gintervals_2d_band_intersect',
    'gintervals_2d_intersect',
    'gintervals_2d_union',
    'gintervals_union',
    'gintervals_intersect',
    'gintervals_diff',
    'gintervals_canonic',
    'gintervals_force_range',
    'gintervals_summary',
    'gintervals_quantiles',
    'gintervals_covered_bp',
    'gintervals_coverage_fraction',
    'gintervals_neighbors',
    'gintervals_neighbors_upstream',
    'gintervals_neighbors_downstream',
    'gintervals_neighbors_directional',
    'gintervals_from_tuples',
    'gintervals_from_strings',
    'gintervals_from_bed',
    'gintervals_import_bed',
    'gintervals_import_bigwig',
    'gintervals_import_genes',
    'gintervals_import_gff',
    'gintervals_import_vcf',
    'gintervals_window',
    'gintervals_dbs',
    'gintervals_ls',
    'gintervals_exists',
    'gintervals_path',
    'gintervals_is_bigset',
    'gintervals_dataset',
    'gchrom_names',
    'gintervals_chrom_sizes',
    'gintervals_load',
    'gintervals_convert_to_indexed',
    'gintervals_2d_convert_to_indexed',
    'gintervals_is_indexed',
    'gintervals_save',
    'gintervals_update',
    'gintervals_mapply',
    'gintervals_rm',
    'gintervals_attr_get',
    'gintervals_attr_set',
    'gintervals_attr_export',
    'gintervals_attr_import',
    'giterator_cartesian_grid',
    'giterator_intervals',
    'giterator_intervals_2d',
    'CartesianGridSpec',
    'FixedRectPolicy',
    'IntervalsPolicy',
    'TrackRectsPolicy',
    'gintervals_rbind',
    'gintervals_mark_overlaps',
    'gintervals_remove_overlaps',
    'gintervals_annotate',
    'gintervals_normalize',
    'gintervals_expand',
    'gintervals_promoters',
    'gintervals_random',
    'gintervals_repeat',
    'gintervals_to_mat',
    'gintervals_from_mat',

    # Virtual track functions
    'gvtrack_array_slice',
    'gvtrack_create',
    'gvtrack_ls',
    'gvtrack_info',
    'gvtrack_iterator',
    'gvtrack_iterator_2d',
    'gvtrack_filter',
    'gvtrack_rm',
    'gvtrack_clear',
    'gvtrack_cache_clear',

    # Sequence functions
    'grevcomp',
    'gseq_extract',
    'gseq_model_score',
    'gseq_model_score_iter',
    'gseq_model_intervals',
    'gseq_model_info',
    'gseq_model_observed',
    'gseq_model_to_intervals',
    'gtrack_create_from_model',
    'gtrack_create_from_model_finish',
    'gseq_onehot',
    'gseq_rev',
    'gseq_comp',
    'gseq_revcomp',
    'gseq_kmer',
    'gseq_kmer_dist',
    'gseq_potts',
    'gseq_pwm',
    'gseq_pwm_edits',
    'gseq_shuffle',
    'gseq_pwm_hits',
    'gintervals_pwm_hits',
    'gseq_read_meme',
    'gseq_read_jaspar',
    'gseq_read_homer',
    'gseq_write_meme',
    'gseq_write_jaspar',
    'gseq_write_homer',

    # Lookup functions
    'glookup',
    'gtrack_lookup',

    # Liftover functions
    'gintervals_load_chain',
    'gintervals_as_chain',
    'gintervals_liftover',
    'gtrack_liftover',

    # Directory management
    'gdir_cwd',
    'gdir_cd',
    'gdir_create',
    'gdir_rm',
    'gtrack_create_dirs',

    # Genome synthesis functions
    'GsynthModel',
    'gsynth_bin_map',
    'gsynth_cell_merge',
    'gsynth_train',
    'gsynth_sample',
    'gsynth_score',
    'gsynth_random',
    'gsynth_replace_kmer',
    'gsynth_forbid_kmer',
    'gsynth_save',
    'gsynth_load',
    'gsynth_convert',

    # Genome editing functions
    'ggenome_implant',
    'ggenome_transplant',

]

# Bridge the Python module namespace to the C++ extension. The C++ side
# looks up Python functions by name at runtime (e.g., for interval callbacks
# and expression evaluation). locals() captures every public function, class,
# and import defined above. Monkeypatching after import will be visible to C++.
# This line MUST remain at the end of the file — moving it earlier means the
# C++ extension sees an incomplete namespace.
_pymisha._PMLOCALS = locals()
