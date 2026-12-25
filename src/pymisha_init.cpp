#include <time.h>

// This must be undefined before "#include <numpy/arrayobject.h>" in the file that calls import_array
#ifdef NO_IMPORT_ARRAY
    #undef NO_IMPORT_ARRAY
#endif

#ifndef PY_ARRAY_UNIQUE_SYMBOL
    #define PY_ARRAY_UNIQUE_SYMBOL pymisha_ARRAY_API
#endif

#include <Python.h>
#include <numpy/arrayobject.h>
#include <numpy/npy_math.h>
#include <stdlib.h>
#include <exception>
#include <pthread.h>
#include <string>
#include "BufferedFile.h"
#include "FileClock.h"
#include "GenomeTrack.h"
#include "PMDb.h"
#include "pmutils.h"
#include "pymisha.h"
#include "GenomeTrackFixedBin.h"

PyObject *g_module;
PyObject *s_pm_err;

// Every entry point runs through gcall(), as every misha .Call runs through .gcall() in R. It
// raises a file the call failed to finish writing (see BufferedFile::write_error): the last
// buffer is written when C++ closes the file, often in a destructor that runs after the entry
// point has chosen its return value. Taken on every exit, so a failed call does not leave it
// behind for the next one; raised only when the call had otherwise succeeded, so that a writer
// staged by the caller (_atomic_track_create) is discarded. The outer call's error is put back,
// so a call nested in a writer (a Python function in a track expression) neither raises nor
// drops it.
// The extension keeps its state in globals (g_pymisha, the database, the options): calls from
// different threads run one at a time. While a call evaluates a track expression in Python, other
// threads run Python and wait here with the GIL released, taking it back every 50 ms to run the
// signal handlers, so that Ctrl-C stops the wait. A call nested in it (a function of the
// expression calling pymisha) is in the same thread. The lock belongs to a thread, not a kernel
// task: a process forked by the thread that holds it (a multitasking kid) still holds it, and one
// forked by another thread starts with it free (call_lock_after_fork_child).
static pthread_mutex_t s_call_state = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t s_call_free = PTHREAD_COND_INITIALIZER;
static pthread_t s_call_owner;
static unsigned s_call_depth = 0;
static unsigned s_call_waiters = 0;     // threads waiting in call_lock_acquire

// Takes the lock for this thread if it is this thread's, or free with no thread waiting for it
// (a thread that calls in a loop would otherwise take it again before a waiting thread wakes, and
// the waiting thread would never run); true if taken
static bool call_lock_take(pthread_t self)
{
    pthread_mutex_lock(&s_call_state);
    bool taken = s_call_depth ? pthread_equal(s_call_owner, self) : !s_call_waiters;
    if (taken) {
        s_call_owner = self;
        ++s_call_depth;
    }
    pthread_mutex_unlock(&s_call_state);
    return taken;
}

// false (with the exception of a signal handler set) if a signal handler raised while waiting
static bool call_lock_acquire()
{
    pthread_t self = pthread_self();
    while (!call_lock_take(self)) {
        bool taken;
        Py_BEGIN_ALLOW_THREADS
        struct timespec deadline;
        clock_gettime(CLOCK_REALTIME, &deadline);
        deadline.tv_nsec += 50000000;
        if (deadline.tv_nsec >= 1000000000) {
            deadline.tv_nsec -= 1000000000;
            ++deadline.tv_sec;
        }
        // the waiting thread takes the lock here, without the GIL: it need not win the GIL from
        // the thread that released the lock
        pthread_mutex_lock(&s_call_state);
        ++s_call_waiters;
        if (s_call_depth)
            pthread_cond_timedwait(&s_call_free, &s_call_state, &deadline);
        --s_call_waiters;
        taken = !s_call_depth;
        if (taken) {
            s_call_owner = self;
            s_call_depth = 1;
        }
        pthread_mutex_unlock(&s_call_state);
        Py_END_ALLOW_THREADS
        if (taken)
            return true;
        if (PyErr_CheckSignals())
            return false;
    }
    return true;
}

static void call_lock_release()
{
    pthread_mutex_lock(&s_call_state);
    if (s_call_depth && !--s_call_depth)
        pthread_cond_signal(&s_call_free);
    pthread_mutex_unlock(&s_call_state);
}

static void call_lock_before_fork() { pthread_mutex_lock(&s_call_state); }

static void call_lock_after_fork_parent() { pthread_mutex_unlock(&s_call_state); }

// The child has only the thread that forked: the lock of another thread is free, and the call that
// thread was in is dropped
static void call_lock_after_fork_child()
{
    pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t c = PTHREAD_COND_INITIALIZER;
    s_call_state = m;
    s_call_free = c;
    s_call_waiters = 0;
    if (s_call_depth && !pthread_equal(s_call_owner, pthread_self())) {
        s_call_depth = 0;
        PyMisha::drop_call_after_fork();
    }
}

struct CallLock {
    bool ok;
    CallLock() : ok(call_lock_acquire()) {}
    ~CallLock()
    {
        if (ok)
            call_lock_release();
    }
};

template <PyCFunction F>
static PyObject *gcall(PyObject *self, PyObject *args)
{
    CallLock lock;
    if (!lock.ok)
        return NULL;
    const std::string outer = BufferedFile::write_error();
    BufferedFile::set_write_error("");

    PyObject *res;
    try {
        res = F(self, args);
    } catch (const std::exception &e) {
        // Entry points catch TGLException and bad_alloc; anything else (a
        // length_error, out_of_range, ...) must not reach std::terminate.
        PyMisha::handle_error(e.what());
        res = NULL;
    } catch (...) {
        PyMisha::handle_error("Unknown C++ exception");
        res = NULL;
    }

    const std::string mine = BufferedFile::write_error();
    BufferedFile::set_write_error(outer.c_str());
    if (res && !mine.empty()) {
        Py_DECREF(res);
        PyMisha::set_error(mine.c_str());
        return NULL;
    }
    return res;
}

static void pymisha_module_free(void *m)
{
    if (g_pmdb) {
        delete g_pmdb;
        g_pmdb = nullptr;
    }
    s_pm_err = nullptr;
}

// Forward declarations of functions to be implemented
PyObject *pm_dbinit(PyObject *self, PyObject *args);
PyObject *pm_gdb_chrom_order(PyObject *self, PyObject *args);
PyObject *pm_gdb_check_genome_idx(PyObject *self, PyObject *args);
PyObject *pm_chrom_files(PyObject *self, PyObject *args);
PyObject *pm_chrom_ids(PyObject *self, PyObject *args);
PyObject *pm_dbreload(PyObject *self, PyObject *args);
PyObject *pm_dbunload(PyObject *self, PyObject *args);
PyObject *pm_dbsetdatasets(PyObject *self, PyObject *args);
PyObject *pm_dbgetdatasets(PyObject *self, PyObject *args);
PyObject *pm_dbsetgwd(PyObject *self, PyObject *args);
PyObject *pm_gwd_is_subdir(PyObject *self, PyObject *args);
PyObject *pm_new_track_path(PyObject *self, PyObject *args);
PyObject *pm_extract(PyObject *self, PyObject *args);
PyObject *pm_screen(PyObject *self, PyObject *args);
PyObject *pm_summary(PyObject *self, PyObject *args);
PyObject *pm_quantiles(PyObject *self, PyObject *args);
PyObject *pm_intervals_summary(PyObject *self, PyObject *args);
PyObject *pm_intervals_quantiles(PyObject *self, PyObject *args);
PyObject *pm_track_names(PyObject *self, PyObject *args);
PyObject *pm_interv_names(PyObject *self, PyObject *args);
PyObject *pm_interv_register(PyObject *self, PyObject *args);
PyObject *pm_interv_unregister(PyObject *self, PyObject *args);
PyObject *pm_tracks_refresh(PyObject *self, PyObject *args);
PyObject *pm_unlisted_hint(PyObject *self, PyObject *args);
PyObject *pm_track_info(PyObject *self, PyObject *args);
PyObject *pm_track_dimensions(PyObject *self, PyObject *args);
PyObject *pm_track_path(PyObject *self, PyObject *args);
PyObject *pm_track_dataset(PyObject *self, PyObject *args);
PyObject *pm_normalize_chroms(PyObject *self, PyObject *args);
PyObject *pm_track_convert_to_indexed(PyObject *self, PyObject *args);
PyObject *pm_track_split_indexed_to_per_chrom(PyObject *self, PyObject *args);
PyObject *pm_track_pack_per_chrom_to_indexed(PyObject *self, PyObject *args);
PyObject *pm_track_create_empty_indexed(PyObject *self, PyObject *args);
PyObject *pm_track_create_sparse(PyObject *self, PyObject *args);
PyObject *pm_track_create_dense(PyObject *self, PyObject *args);
PyObject *pm_track_create_expr(PyObject *self, PyObject *args);
PyObject *pm_set_create_dir_override(PyObject *self, PyObject *args);
PyObject *pm_invalidate_dir_cache(PyObject *self, PyObject *args);
PyObject *pm_test_set_mmap_idle(PyObject *self, PyObject *args);
PyObject *pm_test_dbcache_clock_shift(PyObject *self, PyObject *args);
PyObject *pm_test_file_settled(PyObject *self, PyObject *args);
PyObject *pm_test_kept_mmaps(PyObject *self, PyObject *args);
PyObject *pm_clear_dir_caches(PyObject *self, PyObject *args);
PyObject *pm_readahead_stats(PyObject *self, PyObject *args);
PyObject *pm_clear_create_dir_override(PyObject *self, PyObject *args);
PyObject *pm_set_create_parallel_writers(PyObject *self, PyObject *args);
PyObject *pm_intervals_all(PyObject *self, PyObject *args);
PyObject *pm_iterate(PyObject *self, PyObject *args);
PyObject *pm_implicit_iterator(PyObject *self, PyObject *args);
PyObject *pm_seed(PyObject *self, PyObject *args);
PyObject *pm_rng_stream(PyObject *self, PyObject *args);
PyObject *pm_test_df(PyObject *self, PyObject *args);
PyObject *pm_read_df(PyObject *self, PyObject *args);
PyObject *pm_vtrack_compute(PyObject *self, PyObject *args);
PyObject *pm_find_neighbors(PyObject *self, PyObject *args);
PyObject *pm_seq_extract(PyObject *self, PyObject *args);
PyObject *pm_seq_complement(PyObject *self, PyObject *args);
PyObject *pm_seq_kmer_dist(PyObject *self, PyObject *args);
PyObject *pm_seq_onehot(PyObject *self, PyObject *args);
PyObject *pm_seq_onehot_strings(PyObject *self, PyObject *args);
PyObject *pm_seq_codes(PyObject *self, PyObject *args);
PyObject *pm_seq_edited(PyObject *self, PyObject *args);
PyObject *pm_partition(PyObject *self, PyObject *args);
PyObject *pm_dist(PyObject *self, PyObject *args);
PyObject *pm_intervals_union(PyObject *self, PyObject *args);
PyObject *pm_intervals_intersect(PyObject *self, PyObject *args);
PyObject *pm_intervals_diff(PyObject *self, PyObject *args);
PyObject *pm_intervals_canonic(PyObject *self, PyObject *args);
PyObject *pm_intervals_covered_bp(PyObject *self, PyObject *args);
PyObject *pm_sample(PyObject *self, PyObject *args);
PyObject *pm_cor(PyObject *self, PyObject *args);
PyObject *pm_lookup(PyObject *self, PyObject *args);
PyObject *pm_track_lookup(PyObject *self, PyObject *args);
PyObject *pm_segment(PyObject *self, PyObject *args);
PyObject *pm_wilcox(PyObject *self, PyObject *args);
PyObject *pm_modify(PyObject *self, PyObject *args);
PyObject *pm_smooth(PyObject *self, PyObject *args);
PyObject *pm_gsynth_train(PyObject *self, PyObject *args);
PyObject *pm_gsynth_sample(PyObject *self, PyObject *args);
PyObject *pm_gsynth_replace_kmer(PyObject *self, PyObject *args);
PyObject *pm_quadtree_query_stats(PyObject *self, PyObject *args);
PyObject *pm_quadtree_query_objects(PyObject *self, PyObject *args);
PyObject *pm_quadtree_query_stats_batch(PyObject *self, PyObject *args);
PyObject *pm_neighbors_2d(PyObject *self, PyObject *args);
PyObject *pm_r_2d_sort_order(PyObject *self, PyObject *args);
PyObject *pm_verify_max_data_size(PyObject *self, PyObject *args);
PyObject *pm_memory_budget(PyObject *self, PyObject *args);
PyObject *pm_verify_memory(PyObject *self, PyObject *args);
PyObject *pm_verify_no_overlaps_2d(PyObject *self, PyObject *args);
PyObject *pm_2d_known_disjoint(PyObject *self, PyObject *args);
PyObject *pm_track2d_convert_to_indexed(PyObject *self, PyObject *args);
PyObject *pm_track2d_index_info(PyObject *self, PyObject *args);
PyObject *pm_gseq_pwm_edits(PyObject *self, PyObject *args);
PyObject *pm_pwm_score_strings(PyObject *self, PyObject *args);
PyObject *pm_pwm_seq_hits(PyObject *self, PyObject *args);
PyObject *pm_gintervals_pwm_hits(PyObject *self, PyObject *args);
PyObject *pm_gseq_potts(PyObject *self, PyObject *args);
PyObject *pm_gvariants_reach(PyObject *self, PyObject *args);
PyObject *pm_potts_score_codes_cmp(PyObject *self, PyObject *args);
PyObject *pm_gextract_variants(PyObject *self, PyObject *args);
PyObject *pm_kmer_count_strings(PyObject *self, PyObject *args);
PyObject *pm_pwm_windows(PyObject *self, PyObject *args);
PyObject *pm_pwm_score_roi(PyObject *self, PyObject *args);
PyObject *pm_gseq_shuffle(PyObject *self, PyObject *args);
PyObject *pm_crc64_update(PyObject *self, PyObject *args);
PyObject *pm_crc64_finalize(PyObject *self, PyObject *args);
PyObject *pm_process_cpu_count(PyObject *self, PyObject *args);
PyObject *pm_cgroup_memory_limit(PyObject *self, PyObject *args);
PyObject *pm_compute_strands_autocorr(PyObject *self, PyObject *args);
PyObject *pm_ggenome_implant(PyObject *self, PyObject *args);
PyObject *pm_intervals_random(PyObject *self, PyObject *args);
PyObject *pm_import_track(PyObject *self, PyObject *args);
PyObject *pm_is_bigwig(PyObject *self, PyObject *args);
PyObject *pm_parse_bigwig(PyObject *self, PyObject *args);
PyObject *pm_parse_bigbed(PyObject *self, PyObject *args);
PyObject *pm_parquet_columns(PyObject *self, PyObject *args);
PyObject *pm_parquet_import(PyObject *self, PyObject *args);
PyObject *pm_parquet_write(PyObject *self, PyObject *args);
PyObject *pm_parquet_field_metadata(PyObject *self, PyObject *args);
PyObject *pm_parquet_writer_open(PyObject *self, PyObject *args);
PyObject *pm_parquet_writer_add(PyObject *self, PyObject *args);
PyObject *pm_parquet_writer_close(PyObject *self, PyObject *args);
PyObject *pm_bedgraph_lines(PyObject *self, PyObject *args);
PyObject *pm_bigwig_create(PyObject *self, PyObject *args);
PyObject *pm_bigwig_append(PyObject *self, PyObject *args);
PyObject *pm_bigwig_finish(PyObject *self, PyObject *args);
PyObject *pm_test_2d_iterator(PyObject *self, PyObject *args);
PyObject *pm_test_fixed_rect_iterator(PyObject *self, PyObject *args);
PyObject *pm_test_fixed_rect_scanner(PyObject *self, PyObject *args);
PyObject *pm_test_scanner_reuse(PyObject *self, PyObject *args);
PyObject *pm_test_2d_scanner(PyObject *self, PyObject *args);
PyObject *pm_split_by_range_shares(PyObject *self, PyObject *args);
PyObject *pm_test_track_rects_iterator(PyObject *self, PyObject *args);
PyObject *pm_test_track_rects_whole_pair(PyObject *self, PyObject *args);
PyObject *pm_test_cartesian_grid_iterator(PyObject *self, PyObject *args);
PyObject *pm_extract_2d(PyObject *self, PyObject *args);
PyObject *pm_pileup(PyObject *self, PyObject *args);
PyObject *pm_gen_insu_track(PyObject *self, PyObject *args);
PyObject *pm_track_2d_cool_open(PyObject *self, PyObject *args);
PyObject *pm_track_2d_cool_read(PyObject *self, PyObject *args);
PyObject *pm_track_2d_cool_coarsen(PyObject *self, PyObject *args);
PyObject *pm_extract_2d_objects(PyObject *self, PyObject *args);
PyObject *pm_extract_2d_scanner(PyObject *self, PyObject *args);
PyObject *pm_scan_2d_open(PyObject *self, PyObject *args);
PyObject *pm_scan_2d_next(PyObject *self, PyObject *args);
PyObject *pm_tsv_rows(PyObject *self, PyObject *args);
PyObject *pm_r_strings(PyObject *self, PyObject *args);
PyObject *pm_r_strings_bytes(PyObject *self, PyObject *args);
PyObject *pm_names_text(PyObject *self, PyObject *args);
PyObject *pm_liftover_aggregate(PyObject *self, PyObject *args);
PyObject *pm_parse_chain_file(PyObject *self, PyObject *args);
PyObject *pm_read_source_track_1d(PyObject *self, PyObject *args);
PyObject *pm_chain_intervals_resolve(PyObject *self, PyObject *args);
PyObject *pm_map_intervals(PyObject *self, PyObject *args);
PyObject *pm_liftover_track(PyObject *self, PyObject *args);
PyObject *pm_liftover_track_2d(PyObject *self, PyObject *args);
PyObject *pm_track_2d_create(PyObject *self, PyObject *args);
PyObject *pm_track_2d_import_files(PyObject *self, PyObject *args);
PyObject *pm_track_2d_import_contacts_files(PyObject *self, PyObject *args);
PyObject *pm_track_2d_import_cool_pixels(PyObject *self, PyObject *args);
PyObject *pm_import_mappedseq(PyObject *self, PyObject *args);

static PyMethodDef module_methods[] = {
    {"pm_dbinit", gcall<pm_dbinit>, METH_VARARGS, "Initialize database connection"},
    {"pm_gdb_chrom_order", gcall<pm_gdb_chrom_order>, METH_VARARGS, "Chromosomes of a database by chrom id"},
    {"pm_gdb_check_genome_idx", gcall<pm_gdb_check_genome_idx>, METH_VARARGS, "Check a database's genome.idx against its chromosomes"},
    {"pm_chrom_files", gcall<pm_chrom_files>, METH_VARARGS, "Per-chromosome files of a track or intervals set directory"},
    {"pm_chrom_ids", gcall<pm_chrom_ids>, METH_VARARGS, "Chrom ids of chromosome names"},
    {"pm_dbreload", gcall<pm_dbreload>, METH_VARARGS, "Reload database"},
    {"pm_dbunload", gcall<pm_dbunload>, METH_VARARGS, "Unload database"},
    {"pm_dbsetdatasets", gcall<pm_dbsetdatasets>, METH_VARARGS, "Set loaded dataset roots"},
    {"pm_dbgetdatasets", gcall<pm_dbgetdatasets>, METH_VARARGS, "Get loaded dataset roots"},
    {"pm_dbsetgwd", gcall<pm_dbsetgwd>, METH_VARARGS, "Set the working directory (takes effect at the next pm_dbreload)"},
    {"pm_gwd_is_subdir", gcall<pm_gwd_is_subdir>, METH_VARARGS, "Whether the working directory is a subdirectory"},
    {"pm_new_track_path", gcall<pm_new_track_path>, METH_VARARGS, "Directory a new track of this name is created in"},
    {"pm_extract", gcall<pm_extract>, METH_VARARGS, "Extract track values"},
    {"pm_screen", gcall<pm_screen>, METH_VARARGS, "Screen intervals by expression"},
    {"pm_summary", gcall<pm_summary>, METH_VARARGS, "Summarize expression values"},
    {"pm_quantiles", gcall<pm_quantiles>, METH_VARARGS, "Compute expression quantiles"},
    {"pm_intervals_summary", gcall<pm_intervals_summary>, METH_VARARGS, "Summarize expression values per interval"},
    {"pm_intervals_quantiles", gcall<pm_intervals_quantiles>, METH_VARARGS, "Compute expression quantiles per interval"},
    {"pm_track_names", gcall<pm_track_names>, METH_VARARGS, "Get track names"},
    {"pm_interv_names", gcall<pm_interv_names>, METH_VARARGS, "Get interval-set names"},
    {"pm_interv_register", gcall<pm_interv_register>, METH_VARARGS, "Register an interval-set name in the cache"},
    {"pm_interv_unregister", gcall<pm_interv_unregister>, METH_VARARGS, "Remove an interval-set name from the cache"},
    {"pm_tracks_refresh", gcall<pm_tracks_refresh>, METH_VARARGS, "List or drop track names as a rescan would, without rescanning the others"},
    {"pm_unlisted_hint", gcall<pm_unlisted_hint>, METH_VARARGS, "The end of an error message about names that are tracks on disk the session does not list"},
    {"pm_track_info", gcall<pm_track_info>, METH_VARARGS, "Get track information"},
    {"pm_track_dimensions", gcall<pm_track_dimensions>, METH_VARARGS, "The dimensions of a track, as pm_track_info gives them"},
    {"pm_track_path", gcall<pm_track_path>, METH_VARARGS, "Get track path on disk"},
    {"pm_track_dataset", gcall<pm_track_dataset>, METH_VARARGS, "Get track dataset root"},
    {"pm_normalize_chroms", gcall<pm_normalize_chroms>, METH_VARARGS, "Normalize chromosome names"},
    {"pm_track_convert_to_indexed", gcall<pm_track_convert_to_indexed>, METH_VARARGS, "Convert track to indexed format"},
    {"pm_track_split_indexed_to_per_chrom", gcall<pm_track_split_indexed_to_per_chrom>, METH_VARARGS, "Split indexed track back into per-chromosome files"},
    {"pm_track_pack_per_chrom_to_indexed", gcall<pm_track_pack_per_chrom_to_indexed>, METH_VARARGS, "Pack per-chromosome files into indexed format (explicit args)"},
    {"pm_track_create_empty_indexed", gcall<pm_track_create_empty_indexed>, METH_VARARGS, "Create empty indexed track"},
    {"pm_track_create_sparse", gcall<pm_track_create_sparse>, METH_VARARGS, "Create sparse track from intervals+values"},
    {"pm_track_create_dense", gcall<pm_track_create_dense>, METH_VARARGS, "Create dense track from intervals+values"},
    {"pm_track_create_expr", gcall<pm_track_create_expr>, METH_VARARGS, "Create track from expression in streaming mode"},
    {"pm_set_create_dir_override", gcall<pm_set_create_dir_override>, METH_VARARGS, "Set thread-local override path for next pm_track_create_*"},
    {"pm_invalidate_dir_cache", gcall<pm_invalidate_dir_cache>, METH_VARARGS, "Drop the memoised track index for one or more track directories"},
    {"pm_test_dbcache_clock_shift", pm_test_dbcache_clock_shift, METH_VARARGS, "Test-only: shifts this host's clock, as the lock of a database's .db.cache and the stamps of files read it, by ns against the file systems' clocks"},
    {"pm_test_file_settled", pm_test_file_settled, METH_VARARGS, "Test-only: whether the file at a path changed long enough ago for what is read of it to be kept between calls"},
    {"pm_test_set_mmap_idle", pm_test_set_mmap_idle, METH_VARARGS, "Test-only: the idle seconds after which the kept dense track mappings are dropped"},
    {"pm_test_kept_mmaps", pm_test_kept_mmaps, METH_VARARGS, "Test-only: the number of kept dense track mappings; with a number of ms, a thread holds their lock that long"},
    {"pm_clear_dir_caches", gcall<pm_clear_dir_caches>, METH_VARARGS, "Drop every memoised track index"},
    {"pm_readahead_stats", gcall<pm_readahead_stats>, METH_VARARGS, "WILLNEED calls and bytes asked for by the scans"},
    {"pm_clear_create_dir_override", gcall<pm_clear_create_dir_override>, METH_VARARGS, "Clear thread-local create_dir_override"},
    {"pm_set_create_parallel_writers", gcall<pm_set_create_parallel_writers>, METH_VARARGS, "Set thread-local worker count for empty-chrom file dispatch in pm_track_create_sparse"},
    {"pm_intervals_all", gcall<pm_intervals_all>, METH_VARARGS, "Get all genome intervals"},
    {"pm_iterate", gcall<pm_iterate>, METH_VARARGS, "Iterate intervals with iterator policy"},
    {"pm_implicit_iterator", gcall<pm_implicit_iterator>, METH_VARARGS, "Iterator of an implicit policy"},
    {"pm_seed", gcall<pm_seed>, METH_VARARGS, "Set random seed"},
    {"pm_rng_stream", gcall<pm_rng_stream>, METH_VARARGS, "Let the following calls continue one random stream"},
    {"pm_vtrack_compute", gcall<pm_vtrack_compute>, METH_VARARGS, "Compute virtual track values"},
    {"pm_find_neighbors", gcall<pm_find_neighbors>, METH_VARARGS, "Find nearest neighbor intervals"},
    {"pm_seq_extract", gcall<pm_seq_extract>, METH_VARARGS, "Extract DNA sequences for intervals"},
    {"pm_seq_complement", gcall<pm_seq_complement>, METH_VARARGS, "Complements, or reverse complements, of a list of sequences"},
    {"pm_seq_kmer_dist", gcall<pm_seq_kmer_dist>, METH_VARARGS, "Count the k-mers of the sequences of intervals"},
    {"pm_seq_onehot", gcall<pm_seq_onehot>, METH_VARARGS, "One-hot encode genomic windows into an array"},
    {"pm_seq_onehot_strings", gcall<pm_seq_onehot_strings>, METH_VARARGS, "One-hot encode strings into an array"},
    {"pm_seq_codes", gcall<pm_seq_codes>, METH_VARARGS, "Base codes of genomic windows into an array"},
    {"pm_seq_edited", gcall<pm_seq_edited>, METH_VARARGS, "Codes of genomic windows with edits applied"},
    {"pm_partition", gcall<pm_partition>, METH_VARARGS, "Partition track values into bins"},
    {"pm_dist", gcall<pm_dist>, METH_VARARGS, "Calculate distribution of track values over bins"},
    {"pm_lookup", gcall<pm_lookup>, METH_VARARGS, "Lookup table transform on binned track values"},
    {"pm_track_lookup", gcall<pm_track_lookup>, METH_VARARGS, "Write a dense track of lookup table values in streaming mode"},
    {"pm_intervals_union", gcall<pm_intervals_union>, METH_VARARGS, "Union of two interval sets"},
    {"pm_intervals_intersect", gcall<pm_intervals_intersect>, METH_VARARGS, "Intersection of two interval sets"},
    {"pm_intervals_diff", gcall<pm_intervals_diff>, METH_VARARGS, "Difference of two interval sets"},
    {"pm_intervals_canonic", gcall<pm_intervals_canonic>, METH_VARARGS, "Canonicalize intervals"},
    {"pm_intervals_covered_bp", gcall<pm_intervals_covered_bp>, METH_VARARGS, "Count total covered basepairs"},
    {"pm_sample", gcall<pm_sample>, METH_VARARGS, "Sample values from track expression"},
    {"pm_cor", gcall<pm_cor>, METH_VARARGS, "Compute correlation between expression pairs"},
    {"pm_segment", gcall<pm_segment>, METH_VARARGS, "Segment track expression using Wilcoxon test"},
    {"pm_wilcox", gcall<pm_wilcox>, METH_VARARGS, "Sliding-window Wilcoxon test on track expression"},
    {"pm_modify", gcall<pm_modify>, METH_VARARGS, "Modify dense track values in-place"},
    {"pm_smooth", gcall<pm_smooth>, METH_VARARGS, "Create smoothed track from expression"},
    {"__pm_test_df", gcall<pm_test_df>, METH_VARARGS, "Test DataFrame conversion"},
    {"__read_df", gcall<pm_read_df>, METH_VARARGS, "Read DataFrame from internal format"},
    {"pm_gsynth_train", gcall<pm_gsynth_train>, METH_VARARGS, "Train stratified Markov-5 model"},
    {"pm_gsynth_sample", gcall<pm_gsynth_sample>, METH_VARARGS, "Sample synthetic genome"},
    {"pm_gsynth_replace_kmer", gcall<pm_gsynth_replace_kmer>, METH_VARARGS, "Replace k-mers iteratively"},
    {"pm_quadtree_query_stats", gcall<pm_quadtree_query_stats>, METH_VARARGS, "Query quad-tree for aggregated stats"},
    {"pm_quadtree_query_objects", gcall<pm_quadtree_query_objects>, METH_VARARGS, "Query quad-tree for matching objects"},
    {"pm_quadtree_query_stats_batch", gcall<pm_quadtree_query_stats_batch>, METH_VARARGS, "Batch query quad-tree stats for N rectangles"},
    {"pm_neighbors_2d", gcall<pm_neighbors_2d>, METH_VARARGS, "2D NN iteration on one chrom-pair via in-memory quadtree (Phase NN)"},
    {"pm_r_2d_sort_order", gcall<pm_r_2d_sort_order>, METH_VARARGS, "Row order of R's sort of 2D intervals by chromosome pair"},
    {"pm_memory_budget", gcall<pm_memory_budget>, METH_VARARGS, "The bytes a call may add under the job's memory limit"},
    {"pm_verify_memory", gcall<pm_verify_memory>, METH_VARARGS, "The error of a result that does not fit in the job's memory"},
    {"pm_verify_max_data_size", gcall<pm_verify_max_data_size>, METH_VARARGS, "The error of a result over CONFIG['max_data_size']"},
    {"pm_verify_no_overlaps_2d", gcall<pm_verify_no_overlaps_2d>, METH_VARARGS, "Error on overlapping 2D intervals given in R's sorted order (GIntervals2D::verify_no_overlaps)"},
    {"pm_2d_known_disjoint", gcall<pm_2d_known_disjoint>, METH_VARARGS, "True if 2D intervals are known to be disjoint without a quad tree"},
    {"pm_track2d_convert_to_indexed", gcall<pm_track2d_convert_to_indexed>, METH_VARARGS, "Convert 2D track per-pair files to indexed format"},
    {"pm_track2d_index_info", gcall<pm_track2d_index_info>, METH_VARARGS, "Get 2D track index info"},
    {"pm_gseq_pwm_edits", gcall<pm_gseq_pwm_edits>, METH_VARARGS, "Get detailed PWM edit distance information"},
    {"pm_pwm_score_strings", gcall<pm_pwm_score_strings>, METH_VARARGS, "Score sequences with PWM scorer"},
    {"pm_pwm_seq_hits", gcall<pm_pwm_seq_hits>, METH_VARARGS, "PWM hit positions in sequences"},
    {"pm_gintervals_pwm_hits", gcall<pm_gintervals_pwm_hits>, METH_VARARGS, "PWM hit positions in genomic intervals"},
    {"pm_gseq_potts", gcall<pm_gseq_potts>, METH_VARARGS, "Score sequences under a Potts (pairwise energy) model"},
    {"pm_potts_score_codes_cmp", gcall<pm_potts_score_codes_cmp>, METH_VARARGS, "Test only: score code windows with both Potts kernels"},
    {"pm_gvariants_reach", gcall<pm_gvariants_reach>, METH_VARARGS, "Sequence reach of each sequence vtrack in an expression"},
    {"pm_gextract_variants", gcall<pm_gextract_variants>, METH_VARARGS, "Evaluate an expression with one base substituted per row"},
    {"pm_pwm_score_roi", gcall<pm_pwm_score_roi>, METH_VARARGS, "PSSM scores of strings with a region of interest, in double"},
    {"pm_pwm_windows", gcall<pm_pwm_windows>, METH_VARARGS, "Window scores of a PSSM over strings, in double"},
    {"pm_kmer_count_strings", gcall<pm_kmer_count_strings>, METH_VARARGS, "Count k-mer occurrences in sequences"},
    {"pm_gseq_shuffle", gcall<pm_gseq_shuffle>, METH_VARARGS, "Shuffle sequences keeping their k-mer counts"},
    {"pm_crc64_update", gcall<pm_crc64_update>, METH_VARARGS, "CRC64-ECMA incremental update"},
    {"pm_crc64_finalize", gcall<pm_crc64_finalize>, METH_VARARGS, "CRC64-ECMA finalize"},
    {"pm_process_cpu_count", pm_process_cpu_count, METH_VARARGS, "The CPUs this process may run on: its affinity mask, at most its cgroup's CPU limit"},
    {"pm_cgroup_memory_limit", pm_cgroup_memory_limit, METH_VARARGS, "The memory limit of this process's cgroup in bytes; 0 for none"},
    {"pm_compute_strands_autocorr", gcall<pm_compute_strands_autocorr>, METH_VARARGS, "Compute strand cross-correlation"},
    {"pm_ggenome_implant", gcall<pm_ggenome_implant>, METH_VARARGS, "Implant donor sequences into reference FASTA (C++ fast path)"},
    {"pm_intervals_random", gcall<pm_intervals_random>, METH_VARARGS, "Generate random non-overlapping genomic intervals (C++ fast path)"},
    {"pm_import_track", gcall<pm_import_track>, METH_VARARGS, "Create a track from the records of a file as they are read"},
    {"pm_is_bigwig", gcall<pm_is_bigwig>, METH_VARARGS, "True if a file is a bigWig: its magic number or a .bw/.bigWig name"},
    {"pm_parse_bigwig", gcall<pm_parse_bigwig>, METH_VARARGS, "Read the full-resolution records of a bigWig, all or those overlapping intervals, into chrom/start/end/value arrays"},
    {"pm_parse_bigbed", gcall<pm_parse_bigbed>, METH_VARARGS, "Read all the records of a bigBed into chrom/start/end arrays and one array per field"},
    {"pm_parquet_columns", gcall<pm_parquet_columns>, METH_VARARGS, "Names and types of the columns of a Parquet file"},
    {"pm_parquet_import", gcall<pm_parquet_import>, METH_VARARGS, "Import value columns of Parquet files as dense track files"},
    {"pm_parquet_write", gcall<pm_parquet_write>, METH_VARARGS, "Write intervals and values to a Parquet file"},
    {"pm_parquet_field_metadata", gcall<pm_parquet_field_metadata>, METH_VARARGS, "The Arrow field metadata of the columns of a Parquet file"},
    {"pm_parquet_writer_open", gcall<pm_parquet_writer_open>, METH_VARARGS, "Open a Parquet file written a part of the rows at a time"},
    {"pm_parquet_writer_add", gcall<pm_parquet_writer_add>, METH_VARARGS, "Add rows to a Parquet file opened by pm_parquet_writer_open"},
    {"pm_parquet_writer_close", gcall<pm_parquet_writer_close>, METH_VARARGS, "Finish a Parquet file opened by pm_parquet_writer_open"},
    {"pm_bedgraph_lines", gcall<pm_bedgraph_lines>, METH_VARARGS, "bedGraph lines of rows, formatted as R misha writes them"},
    {"pm_bigwig_create", gcall<pm_bigwig_create>, METH_VARARGS, "Create a bigWig file with its chromosomes; returns the writer's state"},
    {"pm_bigwig_append", gcall<pm_bigwig_append>, METH_VARARGS, "Append records to a bigWig file being written; returns the writer's state"},
    {"pm_bigwig_finish", gcall<pm_bigwig_finish>, METH_VARARGS, "Write the index, zoom levels and header of a bigWig file; returns the number of records"},
    {"pm_liftover_aggregate", gcall<pm_liftover_aggregate>, METH_VARARGS, "Aggregate overlapping intervals per chrom (C++ fast path for liftover)"},
    {"pm_parse_chain_file", gcall<pm_parse_chain_file>, METH_VARARGS, "Parse a UCSC chain file into 10 columns (C++ fast path for gintervals_load_chain)"},
    {"pm_read_source_track_1d", gcall<pm_read_source_track_1d>, METH_VARARGS, "Read a 1D source-track directory into a (type, df_dict) tuple (C++ fast path for gtrack_liftover)"},
    {"pm_chain_intervals_resolve", gcall<pm_chain_intervals_resolve>, METH_VARARGS, "Resolve src+tgt overlap policies on a chain DataFrame (C++ fast path for gintervals_load_chain)"},
    {"pm_map_intervals", gcall<pm_map_intervals>, METH_VARARGS, "Map source intervals through a resolved chain (G1.P3.B.2 fast path)"},
    {"pm_liftover_track", gcall<pm_liftover_track>, METH_VARARGS, "Lift + aggregate a 1D source track to the current target DB (G1.P3.C fast path for gtrack_liftover)"},
    {"pm_liftover_track_2d", gcall<pm_liftover_track_2d>, METH_VARARGS, "Lift a 2D source track into the directory of a new track (gtrack_liftover)"},
    {"pm_track_2d_create", gcall<pm_track_2d_create>, METH_VARARGS, "Write the pair files of a 2D track from intervals (gtrack_2d_create)"},
    {"pm_track_2d_import_files", gcall<pm_track_2d_import_files>, METH_VARARGS, "Read 2D intervals files and write the pair files of a 2D track (gtrack_2d_import)"},
    {"pm_track_2d_import_contacts_files", gcall<pm_track_2d_import_contacts_files>, METH_VARARGS, "Read contacts files and write the pair files of a points track (gtrack_2d_import_contacts)"},
    {"pm_track_2d_import_cool_pixels", gcall<pm_track_2d_import_cool_pixels>, METH_VARARGS, "Write the pair files of a rectangles track from the pixels of a cooler file (gtrack_2d_import_cool)"},
    {"pm_test_2d_iterator", gcall<pm_test_2d_iterator>, METH_VARARGS, "Test-only: drive PMTrackExpressionIntervals2DIterator and return emissions"},
    {"pm_test_fixed_rect_iterator", gcall<pm_test_fixed_rect_iterator>, METH_VARARGS, "Test-only: walk a FixedRect 2D iterator. Args: width, height, intervals_dict, band|None."},
    {"pm_test_fixed_rect_scanner", gcall<pm_test_fixed_rect_scanner>, METH_VARARGS, "Test-only: FixedRect iterator + 2D scanner end-to-end. Args: width, height, track, func, intervals_dict, band|None."},
    {"pm_test_scanner_reuse", gcall<pm_test_scanner_reuse>, METH_VARARGS, "Test-only: call run() twice on the same scanner to verify state reset. Args: width, height, track, func, intervals1_dict, intervals2_dict."},
    {"pm_test_2d_scanner", gcall<pm_test_2d_scanner>, METH_VARARGS, "Test-only: drive PMTrackExpr2DScanner over a 2D track + intervals"},
    {"pm_split_by_range_shares", gcall<pm_split_by_range_shares>, METH_VARARGS, "Test-only: the bp each process gets from the multitask range split"},
    {"pm_test_track_rects_iterator", gcall<pm_test_track_rects_iterator>, METH_VARARGS, "Test-only: walk a TrackRects 2D iterator. Args: track_name, intervals_dict, band|None."},
    {"pm_test_track_rects_whole_pair", pm_test_track_rects_whole_pair, METH_VARARGS, "Test-only: True makes 2D track iterators read all the objects of each chromosome pair; returns the previous setting"},
    {"pm_test_cartesian_grid_iterator", gcall<pm_test_cartesian_grid_iterator>, METH_VARARGS, "Walk a CartesianGrid 2D iterator. Args: intervals1, expansion1, intervals2|None, expansion2|None, band_idx|None, scope, band|None."},
    {"pm_cartesian_grid_intervals", gcall<pm_test_cartesian_grid_iterator>, METH_VARARGS, "Enumerate the cells of a CartesianGrid 2D iterator over a 2D scope (used by giterator_intervals). Same args as pm_test_cartesian_grid_iterator."},
    {"pm_extract_2d", gcall<pm_extract_2d>, METH_VARARGS, "Extract objects from a 2D RECTS/POINTS track for 2D intervals"},
    {"pm_pileup", gcall<pm_pileup>, METH_VARARGS, "Accumulate cis point weights around anchors"},
    {"pm_gen_insu_track", gcall<pm_gen_insu_track>, METH_VARARGS, "Write the Dense files of the insulation of 2D tracks (gtrack_2d_gen_insu_track)"},
    {"pm_track_2d_cool_open", gcall<pm_track_2d_cool_open>, METH_VARARGS, "Open the pairs of POINTS tracks whose points give the pixels of one chromosome's rows of a cooler file"},
    {"pm_track_2d_cool_read", gcall<pm_track_2d_cool_read>, METH_VARARGS, "The pixels of a strip of rows of a cooler file, combined and sorted, from a reader of pm_track_2d_cool_open"},
    {"pm_track_2d_cool_coarsen", gcall<pm_track_2d_cool_coarsen>, METH_VARARGS, "The pixels of a cooler file at a coarser resolution, combined from sorted pixels of one chromosome's rows"},
    {"pm_extract_2d_objects", gcall<pm_extract_2d_objects>, METH_VARARGS, "Reduce a 2D RECTS/POINTS track to a per-interval scalar via exists/size/first/last/sample/quantile"},
    {"pm_scan_2d_open", gcall<pm_scan_2d_open>, METH_VARARGS, "Open a scan of pm_extract_2d_scanner in one process, whose rows pm_scan_2d_next returns a part at a time"},
    {"pm_scan_2d_next", gcall<pm_scan_2d_next>, METH_VARARGS, "The next rows of a scan of pm_scan_2d_open, or None at its end"},
    {"pm_tsv_rows", gcall<pm_tsv_rows>, METH_VARARGS, "Rows of columns as tab-delimited text, as pandas' to_csv writes them with float_format=\"%.15g\""},
    {"pm_r_strings", gcall<pm_r_strings>, METH_VARARGS, "The strings of a character vector in an R serialization"},
    {"pm_r_strings_bytes", gcall<pm_r_strings_bytes>, METH_VARARGS, "The records of a character vector in an R serialization"},
    {"pm_names_text", gcall<pm_names_text>, METH_VARARGS, "The strings names[codes] as the offsets and text buffers of an Arrow large_string array"},
    {"pm_extract_2d_scanner", gcall<pm_extract_2d_scanner>, METH_VARARGS,
     "Run the 2D scanner with an iterator policy. Args: policy_dict, intervals_dict, vars_list, colnames_list, band|None. Returns dict of per-colname value arrays plus _chrom1/_start1/_end1/_chrom2/_start2/_end2 coord arrays."},
    {"pm_import_mappedseq", gcall<pm_import_mappedseq>, METH_VARARGS, "Import mapped sequences (SAM/tab) into a sparse or dense track"},
    {NULL, NULL, 0, NULL}
};

PyMODINIT_FUNC PyInit__pymisha(void)
{
    static struct PyModuleDef moduledef = {
        PyModuleDef_HEAD_INIT,
        "_pymisha",
        "PyMisha genomics toolkit - C++ extension module",
        -1,
        module_methods,
        NULL,
        NULL,
        NULL,
        pymisha_module_free
    };

    g_module = PyModule_Create(&moduledef);

    if (!g_module)
        return NULL;

    // a ValueError: what the documentation of a function calls a ValueError may be raised here in C++
    s_pm_err = PyErr_NewExceptionWithDoc("pymisha.error", "An error reported by pymisha's C++ code (a ValueError).",
                                         PyExc_ValueError, NULL);
    if (!s_pm_err) {
        Py_DECREF(g_module);
        return NULL;
    }
    if (PyModule_AddObject(g_module, "error", s_pm_err) < 0) {
        Py_DECREF(s_pm_err);
        s_pm_err = NULL;
        Py_DECREF(g_module);
        return NULL;
    }

    import_array();

    static bool s_atfork_set = false;
    if (!s_atfork_set) {
        pthread_atfork(call_lock_before_fork, call_lock_after_fork_parent, call_lock_after_fork_child);
        FileClock::register_fork_handlers();     // (before those of the lock that is taken outside its own)
        GenomeTrackFixedBin::register_mmap_fork_handlers();
        s_atfork_set = true;
    }

    struct timespec tm;
    clock_gettime(CLOCK_MONOTONIC, &tm);
    srand48(tm.tv_sec ^ tm.tv_nsec);
    // the tracks' "sample" and "quantile" draws follow numpy's generator too (pm::pm_rnd_func)
    GenomeTrack::set_rnd_func(pm::pm_rnd_func);

    return g_module;
}
