/*
 * Drops the process-static per-directory index caches for a track or interval
 * set directory. Exposed to Python as pm_invalidate_dir_cache(paths) and
 * pm_clear_dir_caches().
 *
 * GenomeTrack::get_track_index memoises a TrackIndex per track directory and
 * TrackIndex2D does the same for 2D tracks. Neither had any invalidation, so a
 * directory that is removed, recreated, renamed or converted under the same path
 * left every later read routed through an index describing a layout that is no
 * longer there: "Cannot open .../track.dat" at best, silently wrong values at
 * worst. Unlike R misha there is no gdb_reload(rescan=True) escape hatch here, so
 * a poisoned session could only be fixed by restarting the interpreter.
 *
 * Negative lookups are never cached, so the only stale state is "cache says
 * indexed" - per-chrom -> indexed conversion is structurally safe.
 *
 * Both also drop what PMDb keeps between calls about the files of tracks (directory
 * listings, mapped dense track files: PMDb::clear_file_caches), all of it.
 *
 * Mirrors misha's src/GdbInvalidateCaches.cpp (defect F, 5.11.20).
 */

#include <string>

#include "FileClock.h"
#include "GenomeTrack.h"
#include "GenomeTrackFixedBin.h"
#include "PMDb.h"
#include "TrackIndex2D.h"
#include "pymisha.h"

PyObject *pm_invalidate_dir_cache(PyObject *self, PyObject *args)
{
    (void)self;
    try {
        PyObject *py_paths = nullptr;
        if (!PyArg_ParseTuple(args, "O", &py_paths))
            return NULL;

        // Accept a single str or any sequence of str.
        if (PyUnicode_Check(py_paths)) {
            const char *path = PyUnicode_AsUTF8(py_paths);
            if (!path)
                return NULL;
            if (*path) {
                GenomeTrack::invalidate_index_cache(path);
                TrackIndex2D::invalidate_cache(path);
                if (g_pmdb)
                    g_pmdb->clear_file_caches();
            }
            Py_RETURN_NONE;
        }

        PMPY seq(PySequence_Fast(py_paths, "expected a str or a sequence of str"), true);
        if (!seq)
            return NULL;

        Py_ssize_t n = PySequence_Fast_GET_SIZE(*seq);
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject *item = PySequence_Fast_GET_ITEM(*seq, i);
            if (!PyUnicode_Check(item)) {
                PyErr_SetString(PyExc_TypeError, "paths must be str");
                return NULL;
            }
            const char *path = PyUnicode_AsUTF8(item);
            if (!path)
                return NULL;
            if (*path) {
                GenomeTrack::invalidate_index_cache(path);
                TrackIndex2D::invalidate_cache(path);
                if (g_pmdb)
                    g_pmdb->clear_file_caches();
            }
        }
        Py_RETURN_NONE;
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    }
}

PyObject *pm_clear_dir_caches(PyObject *self, PyObject *args)
{
    (void)self;
    (void)args;
    try {
        GenomeTrack::clear_index_cache();
        TrackIndex2D::clear_cache();
        if (g_pmdb)
            g_pmdb->clear_file_caches();
        Py_RETURN_NONE;
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    }
}


// Test-only: shifts this host's clock, as the lock of a database's .db.cache and the stamps of
// files read it, by ns against the file systems' clocks (FileClock::set_test_shift); 0 undoes it
PyObject *pm_test_dbcache_clock_shift(PyObject *self, PyObject *args)
{
    (void)self;
    long long ns;
    if (!PyArg_ParseTuple(args, "L", &ns))
        return NULL;
    FileClock::set_test_shift((int64_t)ns);
    Py_RETURN_NONE;
}

// Test-only: whether the file or directory at a path last changed long enough ago for what is read of
// it now to be kept (FileStamp::settled)
PyObject *pm_test_file_settled(PyObject *self, PyObject *args)
{
    (void)self;
    const char *path;
    if (!PyArg_ParseTuple(args, "s", &path))
        return NULL;
    FileStamp stamp;
    if (!stamp.read(path))
        return PyErr_SetFromErrnoWithFilename(PyExc_OSError, path);
    return PyBool_FromLong(stamp.settled());
}

// Test-only: the idle spell, in seconds, after which the mapped dense track files kept between
// reads are dropped (GenomeTrackFixedBin::set_mmap_idle_ms); returns the previous one.
PyObject *pm_test_set_mmap_idle(PyObject *self, PyObject *args)
{
    (void)self;
    double seconds;
    if (!PyArg_ParseTuple(args, "d", &seconds))
        return NULL;
    return PyFloat_FromDouble(GenomeTrackFixedBin::set_mmap_idle_ms((int64_t)(seconds * 1000)) / 1000.);
}

// Test-only: the number of kept dense track mappings. With a number of milliseconds instead, a thread
// holds their lock that long (it holds it when this returns None): a fork meanwhile must not deadlock.
PyObject *pm_test_kept_mmaps(PyObject *self, PyObject *args)
{
    (void)self;
    long long hold_ms = 0;
    if (!PyArg_ParseTuple(args, "|L", &hold_ms))
        return NULL;
    if (hold_ms > 0) {
        GenomeTrackFixedBin::hold_mmap_cache(hold_ms);
        Py_RETURN_NONE;
    }
    return PyLong_FromSize_t(GenomeTrackFixedBin::num_kept_mmaps());
}
