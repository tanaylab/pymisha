// Stub implementations for pymisha functions
// These will be replaced with full implementations as the project progresses

#include "CpuCount.h"
#include "pymisha.h"
#include "PMDataFrame.h"
#include "PMDirectAccumulator.h"
#include "PMMultitask.h"
#include "PMTrackCreate.h"
#include "PMDb.h"
#include "PMTrackExpressionScanner.h"
#include "PMTrackExpressionIterator.h"
#include "GenomeTrackFixedBin.h"
#include "TrackIndex.h"
#include "TrackIndex2D.h"
#include "GenomeSeqFetch.h"
#include "ReadAhead.h"
#include "IOThreads.h"
#include "StreamPercentiler.h"
#include "StreamSampler.h"
#include "RandomShuffle.h"
#include "BinFinder.h"
#include "BinsManager.h"
#include "QuadTreeReader.h"
#include "MemQuadTree.h"
#include "GInterval2D.h"
#include "PMTrackExpression2DIterator.h"
#include "PMTrackExpression2DIteratorPolicy.h"
#include "PMTrackExpressionFixedRectIterator.h"
#include "PMTrackExpressionTrackRectsIterator.h"
#include "PMTrackExpressionCartesianGridIterator.h"
#include "PMGenomeTrack2D.h"
#include "PMTrackExpression2DScanner.h"
#include "PMTrackExpression2DVars.h"
#include "pmutils.h"
#include <new>
#include <numeric>
#include <tuple>
#include <vector>
#include <string>
#include <algorithm>
#include <limits>
#include <climits>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <unordered_map>
#include <unistd.h>
#include <sys/stat.h>

// Whether a Python value is missing: None, NaN or pandas.NA.
bool py_is_missing(PyObject *val)
{
    if (val == Py_None)
        return true;
    if (PyFloat_Check(val))
        return std::isnan(PyFloat_AS_DOUBLE(val));
    if (PyArray_IsScalar(val, Floating)) {
        double v = PyFloat_AsDouble(val);
        if (PyErr_Occurred()) {
            PyErr_Clear();
            return false;
        }
        return std::isnan(v);
    }
    const char *type_name = Py_TYPE(val)->tp_name;
    const char *dot = strrchr(type_name, '.');
    return !strcmp(dot ? dot + 1 : type_name, "NAType");
}

// The chromosome name of a chrom value, as R misha's IntervalConverter reads it: a string is
// the name, and a number is printed as as.character() prints a whole number (1 and 1.0 are "1",
// -0 is "0"), for the chromosome aliases to resolve as gintervals(1, ...) does. A missing value or
// a fraction is an error at row i (reported 1-based, as R does); a bool or another type is too.
std::string py_chrom_name(PyObject *val, Py_ssize_t i)
{
    if (PyUnicode_Check(val)) {
        Py_ssize_t len = 0;
        const char *name = PyUnicode_AsUTF8AndSize(val, &len);
        // a name with a NUL inside is not a prefix of itself
        if (name && (size_t)len == strlen(name))
            return name;
        PyErr_Clear();
        TGLError("Invalid format of interval at index %ld", (long)i + 1);
    }
    if (!PyBool_Check(val) && !PyArray_IsScalar(val, Bool)) {
        if (PyIndex_Check(val)) {
            PMPY num(PyNumber_Index(val), true);
            int overflow = 0;
            long long n = num ? PyLong_AsLongLongAndOverflow(num, &overflow) : -1;
            if (!num || overflow || (n == -1 && PyErr_Occurred())) {
                PyErr_Clear();
                TGLError("Invalid format of interval at index %ld", (long)i + 1);
            }
            return std::to_string(n);
        }
        if (PyFloat_Check(val) || PyArray_IsScalar(val, Floating)) {
            double v = PyFloat_AsDouble(val);
            if (PyErr_Occurred())
                PyErr_Clear();
            if (!std::isfinite(v) || v != std::floor(v) || std::fabs(v) > 1e15)
                TGLError("Invalid format of interval at index %ld", (long)i + 1);
            char buf[32];
            snprintf(buf, sizeof(buf), "%.0f", v == 0 ? 0.0 : v);  // -0 is "0"
            return buf;
        }
        if (py_is_missing(val))
            TGLError("Invalid format of interval at index %ld", (long)i + 1);
    }
    TGLError("Invalid format of intervals argument: column chrom must be character, factor or numeric");
    return "";
}

// A strand label R's GInterval::str2strand reads: "+", "-", ".", "*" or "".
static bool is_strand_label(const char *s)
{
    return s && (!s[0] || (!s[1] && (s[0] == '+' || s[0] == '-' || s[0] == '.' || s[0] == '*')));
}

static void bad_strand_label(PyObject *label)
{
    const char *s = PyUnicode_AsUTF8(label);
    TGLError("Bad strand value \"%s\" (expected \"+\", \"-\", \".\", \"*\" or \"\")", s ? s : "");
}

// R misha's check of a strand column: a boolean column (or a categorical of booleans) is not a
// strand column ("Invalid format of intervals argument", as R says of a logical one), and the first
// row with a missing strand (None, NaN or pandas.NA; not strand 0), a number other than -1, 0 or 1,
// or a label other than "+", "-", ".", "*" or "" is an error. A categorical column arrives from _df2pymisha as
// [categories, codes], NA as code -1.
void check_strand_column(PyObject *py_strand)
{
    if (!py_strand)
        return;
    PMPY values;
    if (PyList_Check(py_strand) && PyList_Size(py_strand) == 2 && PyArray_Check(PyList_GET_ITEM(py_strand, 1))) {
        PyObject *cats = PyList_GET_ITEM(py_strand, 0);
        if (PyArray_Check(cats) && PyArray_TYPE((PyArrayObject *)cats) == NPY_BOOL)
            TGLError("Invalid format of intervals argument");
        PMPY codes(PyArray_FROM_OTF(PyList_GET_ITEM(py_strand, 1), NPY_INT64, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST), true);
        if (!codes) {
            PyErr_Clear();
            return;
        }
        PMPY cat_objs;
        if (PyArray_Check(cats) && PyArray_TYPE((PyArrayObject *)cats) == NPY_OBJECT)
            cat_objs.assign(PyArray_FROM_OTF(cats, NPY_OBJECT, NPY_ARRAY_IN_ARRAY), true);
        const int64_t *c = (const int64_t *)PyArray_DATA((PyArrayObject *)*codes);
        for (npy_intp k = 0; k < PyArray_SIZE((PyArrayObject *)*codes); ++k) {
            if (c[k] < 0)
                TGLError("Invalid strand value (NA) at index %ld", (long)k + 1);
            if (cat_objs && c[k] < PyArray_SIZE((PyArrayObject *)*cat_objs)) {
                PyObject *label = *(PyObject **)PyArray_GETPTR1((PyArrayObject *)*cat_objs, c[k]);
                if (label && PyUnicode_Check(label) && !is_strand_label(PyUnicode_AsUTF8(label)))
                    bad_strand_label(label);
            }
        }
        PyErr_Clear();
        return;
    }
    values.assign(PyArray_FROM_O(py_strand), true);
    if (!values || PyArray_NDIM((PyArrayObject *)*values) != 1) {
        PyErr_Clear();
        return;
    }
    PyArrayObject *arr = (PyArrayObject *)*values;
    npy_intp n = PyArray_SIZE(arr);
    if (PyArray_TYPE(arr) == NPY_BOOL)
        TGLError("Invalid format of intervals argument");
    if (PyTypeNum_ISFLOAT(PyArray_TYPE(arr)) || PyTypeNum_ISINTEGER(PyArray_TYPE(arr))) {
        PMPY as_double(PyArray_FROM_OTF((PyObject *)arr, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST), true);
        if (!as_double) {
            PyErr_Clear();
            return;
        }
        // -1, 0 or 1 only; a missing float is a bad interval, as R says of NA_real_
        const double *d = (const double *)PyArray_DATA((PyArrayObject *)*as_double);
        for (npy_intp k = 0; k < n; ++k) {
            if (std::isnan(d[k]))
                TGLError("Invalid format of interval at index %ld", (long)k + 1);
            if (d[k] != -1 && d[k] != 0 && d[k] != 1)
                TGLError("Invalid strand value %g at index %ld", d[k], (long)k + 1);
        }
    } else if (PyArray_TYPE(arr) == NPY_OBJECT) {
        // booleans with missing values (an object or a pandas "boolean" column) are logical too
        for (npy_intp k = 0; k < n; ++k) {
            PyObject *v = *(PyObject **)PyArray_GETPTR1(arr, k);
            if (v && (PyBool_Check(v) || PyArray_IsScalar(v, Bool)))
                TGLError("Invalid format of intervals argument");
        }
        for (npy_intp k = 0; k < n; ++k) {
            PyObject *v = *(PyObject **)PyArray_GETPTR1(arr, k);
            if (!v || py_is_missing(v))
                TGLError("Invalid strand value (NA) at index %ld", (long)k + 1);
            if (PyUnicode_Check(v) && !is_strand_label(PyUnicode_AsUTF8(v)))
                bad_strand_label(v);
            if (PyLong_Check(v) || PyFloat_Check(v) || PyArray_IsScalar(v, Number)) {
                double x = PyFloat_AsDouble(v);
                if (PyErr_Occurred())
                    PyErr_Clear();
                else if (x != -1 && x != 0 && x != 1)
                    TGLError("Invalid strand value %g at index %ld", x, (long)k + 1);
            }
        }
        PyErr_Clear();
    }
}

// Resolve a Python chrom value to a chromid. Helper used by the vectorized parser below; not
// inlined into the hot loop so the loop stays compact.
static int resolve_chrom_id(PyObject *chrom_val, const GenomeChromKey &chromkey, Py_ssize_t i)
{
    if (PyUnicode_Check(chrom_val)) {
        const char *name = PyUnicode_AsUTF8(chrom_val);
        if (name)
            return chromkey.chrom2id(name);
        PyErr_Clear();
    }
    return chromkey.chrom2id(py_chrom_name(chrom_val, i));
}

// Bring the raw chrom / start / end columns into the shape the converters
// below expect: a chrom sequence of strings and int64 coordinate arrays.
void normalize_interval_columns(PMPY &py_chrom, PMPY &py_start, PMPY &py_end)
{
    // A categorical chrom column arrives from _df2pymisha as the 2-element
    // list [categories, codes]. Materialize it with numpy fancy indexing.
    // A missing value is code -1, which would index the last category.
    if (PyList_Check((PyObject *)py_chrom) && PyList_Size((PyObject *)py_chrom) == 2) {
        PyObject *cats = PyList_GetItem((PyObject *)py_chrom, 0);
        PyObject *codes = PyList_GetItem((PyObject *)py_chrom, 1);
        if (cats && codes && PyArray_Check(cats) && PyArray_Check(codes)) {
            PMPY codes64(PyArray_FROM_OTF(codes, NPY_INT64, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST), true);
            if (codes64) {
                const int64_t *c = (const int64_t *)PyArray_DATA((PyArrayObject *)*codes64);
                for (npy_intp k = 0; k < PyArray_SIZE((PyArrayObject *)*codes64); ++k) {
                    if (c[k] < 0)
                        TGLError("Invalid format of interval at index %ld", (long)k + 1);
                }
            } else
                PyErr_Clear();
            PyObject *expanded = PyObject_GetItem(cats, codes);
            if (expanded)
                py_chrom.assign(expanded, true);
            else
                PyErr_Clear();
        }
    }

    // Coerce start/end to int64. Float coordinates are routine (a BED read
    // with any blank field, or a non-matching merge, yields float64) and R
    // misha accepts them. FORCECAST truncates toward zero like R's
    // as.integer; a no-op incref when the array is already int64.
    for (PMPY *col : {&py_start, &py_end}) {
        PyObject *obj = (PyObject *)(*col);
        if (!obj)
            continue;
        if (PyArray_Check(obj) && PyArray_TYPE((PyArrayObject *)obj) == NPY_INT64 &&
            PyArray_NDIM((PyArrayObject *)obj) == 1 && PyArray_ISCARRAY_RO((PyArrayObject *)obj))
            continue;

        // Reject NaN, infinite and out-of-range values *before* casting, as R misha's
        // convert_rintervs: "Invalid format of interval at index i". Converting them to an
        // integer is undefined behaviour and platform-dependent: x86-64 yields INT64_MIN, arm64
        // saturates, so a missing coordinate would silently become position 0 on Apple silicon.
        // Only float inputs can carry them, so the common int64 path pays nothing. (Object
        // arrays fail the int64 cast outright and fall through to the slow path.)
        if (PyArray_Check(obj) &&
            PyTypeNum_ISFLOAT(PyArray_TYPE((PyArrayObject *)obj))) {
            PMPY as_double(PyArray_FROM_OTF(obj, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY), true);
            if (as_double) {
                PyArrayObject *arr = (PyArrayObject *)(PyObject *)as_double;
                const double *d = (const double *)PyArray_DATA(arr);
                npy_intp count = PyArray_SIZE(arr);
                for (npy_intp k = 0; k < count; ++k) {
                    if (!(std::fabs(d[k]) < 9.2e18))
                        TGLError("Invalid format of interval at index %ld", (long)k + 1);
                }
            } else {
                PyErr_Clear();
            }
        }

        PyObject *casted = PyArray_FROM_OTF(obj, NPY_INT64,
                                            NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST);
        if (casted)
            col->assign(casted, true);
        else
            PyErr_Clear();  // leave it to the caller's slow path
    }
}

// R-parity: misha's IntervalConverter calls GInterval::verify() on every
// converted interval. Without it a negative start reaches
// GenomeTrackFixedBin::read_bins_bulk as a negative bin index and reads
// before the mmap (segfault, or silent garbage when it stays in-page), and
// coordinates past the end of a chromosome (a hg19 BED against an hg38 db)
// come back as plausible-looking NaN rows instead of an error.
void verify_interval_coords(const GenomeChromKey &chromkey, int chromid,
                                   int64_t start, int64_t end) {
    // NaN casts to INT64_MIN, which would otherwise be reported as a
    // nonsensical negative coordinate.
    if (start == INT64_MIN || end == INT64_MIN)
        TGLError("Interval on chromosome %s has a missing (NaN) coordinate",
                 chromkey.id2chrom(chromid).c_str());
    if (start < 0)
        TGLError("Interval (%s, %ld, %ld): start coordinate must be greater or equal than zero",
                 chromkey.id2chrom(chromid).c_str(), (long)start, (long)end);
    if (start >= end)
        TGLError("Interval (%s, %ld, %ld): start coordinate must be lesser than end coordinate",
                 chromkey.id2chrom(chromid).c_str(), (long)start, (long)end);
    if ((uint64_t)end > chromkey.get_chrom_size(chromid))
        TGLError("Interval (%s, %ld, %ld): end coordinate exceeds chromosome boundaries",
                 chromkey.id2chrom(chromid).c_str(), (long)start, (long)end);
}

// Convert Python intervals (DataFrame or _df2pymisha list) to a C++
// GInterval vector. Hot path: NPY_OBJECT chrom array of PyUnicode strings
// plus NPY_INT64 start/end arrays. The cold paths (DataFrame attribute /
// dict-like access, non-int64 numeric start/end, numeric chrom) fall back
// to PyArray_GETITEM-based reads.
//
// Optimizations:
//  - Direct PyArray_DATA buffer access for start/end when dtype == int64,
//    so the loop reads raw int64_t* (no Python C-API per row).
//  - Run-length cache for chrom -> chromid: typical input has long runs
//    of the same PyObject* (e.g. ['chr1']*N), and even when distinct
//    objects share the same interned UTF-8 we can compare pointers first.
//
// Expected impact: -200..-350 ms on a 1M-row input on hg38.
void convert_py_intervals(PyObject *py_intervals, std::vector<GInterval> &intervals) {
    PMPY py_chrom;
    PMPY py_start;
    PMPY py_end;
    PMPY py_strand;

    // Check if it's the internal list format from _df2pymisha
    if (PyList_Check(py_intervals) && PyList_Size(py_intervals) >= 2) {
        // First element is column names array
        PyObject *colnames = PyList_GetItem(py_intervals, 0);
        if (colnames && PyArray_Check(colnames)) {
            // Find column indices
            Py_ssize_t num_cols = PyArray_SIZE((PyArrayObject *)colnames);
            int chrom_idx = -1, start_idx = -1, end_idx = -1, strand_idx = -1;

            for (Py_ssize_t i = 0; i < num_cols; ++i) {
                PyObject *name = PyArray_GETITEM((PyArrayObject *)colnames,
                    (const char *)PyArray_GETPTR1((PyArrayObject *)colnames, i));
                if (name && PyUnicode_Check(name)) {
                    const char *name_str = py_column_name(name);
                    if (strcmp(name_str, "chrom") == 0) chrom_idx = i;
                    else if (strcmp(name_str, "start") == 0) start_idx = i;
                    else if (strcmp(name_str, "end") == 0) end_idx = i;
                    else if (strcmp(name_str, "strand") == 0) strand_idx = i;
                }
                Py_XDECREF(name);
            }

            if (chrom_idx >= 0 && start_idx >= 0 && end_idx >= 0) {
                // Column values are at list indices 1, 2, 3, ... (offset by 1 from column index)
                py_chrom.assign(PyList_GetItem(py_intervals, chrom_idx + 1), false);
                py_start.assign(PyList_GetItem(py_intervals, start_idx + 1), false);
                py_end.assign(PyList_GetItem(py_intervals, end_idx + 1), false);
                if (strand_idx >= 0)
                    py_strand.assign(PyList_GetItem(py_intervals, strand_idx + 1), false);
            }
        }
    }

    // Fallback: try DataFrame-like attribute access
    if (!py_chrom || !py_start || !py_end) {
        PyErr_Clear();
        py_chrom.assign(PyObject_GetAttrString(py_intervals, "chrom"), true);
        py_start.assign(PyObject_GetAttrString(py_intervals, "start"), true);
        py_end.assign(PyObject_GetAttrString(py_intervals, "end"), true);
        if (py_chrom && py_start && py_end) {
            py_strand.assign(PyObject_GetAttrString(py_intervals, "strand"), true);
            PyErr_Clear();  // strand may not exist
        }
    }

    // Fallback: try dict-like access
    if (!py_chrom || !py_start || !py_end) {
        PyErr_Clear();
        // Use PMPY to manage reference counting for temporary keys
        PMPY key_chrom(PyUnicode_FromString("chrom"), true);
        PMPY key_start(PyUnicode_FromString("start"), true);
        PMPY key_end(PyUnicode_FromString("end"), true);
        py_chrom.assign(PyObject_GetItem(py_intervals, key_chrom), true);
        py_start.assign(PyObject_GetItem(py_intervals, key_start), true);
        py_end.assign(PyObject_GetItem(py_intervals, key_end), true);
    }

    if (!py_chrom || !py_start || !py_end) {
        PyErr_Clear();
        TGLError("Invalid format of intervals argument: intervals must have 'chrom', 'start', and 'end' columns");
    }

    check_strand_column(py_strand);

    normalize_interval_columns(py_chrom, py_start, py_end);

    // Get length
    Py_ssize_t len = PyObject_Length(py_chrom);
    if (len < 0) {
        PyErr_Clear();
        TGLError("Cannot determine length of intervals");
    }

    intervals.clear();
    intervals.reserve(len);

    const GenomeChromKey &chromkey = g_pmdb->chromkey();

    // Fast-path: chrom is a 1D NPY_OBJECT array (most common), start/end
    // are 1D NPY_INT64 arrays (after _df2pymisha or _intervals_to_cpp).
    // Direct buffer access + run-length cache on chrom PyObject* pointer.
    PyArrayObject *chrom_arr = nullptr;
    PyArrayObject *start_arr = nullptr;
    PyArrayObject *end_arr   = nullptr;
    if (PyArray_Check((PyObject *)py_chrom)) chrom_arr = (PyArrayObject *)(PyObject *)py_chrom;
    if (PyArray_Check((PyObject *)py_start)) start_arr = (PyArrayObject *)(PyObject *)py_start;
    if (PyArray_Check((PyObject *)py_end))   end_arr   = (PyArrayObject *)(PyObject *)py_end;

    const bool fast_path =
        chrom_arr && start_arr && end_arr &&
        PyArray_NDIM(chrom_arr) == 1 && PyArray_NDIM(start_arr) == 1 && PyArray_NDIM(end_arr) == 1 &&
        PyArray_TYPE(chrom_arr) == NPY_OBJECT &&
        PyArray_TYPE(start_arr) == NPY_INT64 &&
        PyArray_TYPE(end_arr)   == NPY_INT64 &&
        PyArray_ISCARRAY_RO(chrom_arr) &&
        PyArray_ISCARRAY_RO(start_arr) &&
        PyArray_ISCARRAY_RO(end_arr);

    if (fast_path) {
        PyObject **chrom_data = (PyObject **)PyArray_DATA(chrom_arr);
        const int64_t *start_data = (const int64_t *)PyArray_DATA(start_arr);
        const int64_t *end_data   = (const int64_t *)PyArray_DATA(end_arr);

        // The chromid of each of the last objects seen, by address: a chrom column is mostly
        // a few str objects, each in many rows (the names of a categorical or coded column, or
        // the names a previous call returned), in runs or in any order. The array holds a
        // reference to each for the whole loop, so an address names one object.
        struct ChromSlot {
            PyObject *obj{nullptr};
            int       id{-1};
        };
        const size_t NUM_SLOTS = 256;
        ChromSlot slots[NUM_SLOTS];

        for (Py_ssize_t i = 0; i < len; ++i) {
            PyObject *obj = chrom_data[i];
            if (!obj) TGLError("Null chromosome at index %ld", (long)i);

            ChromSlot &slot = slots[((uintptr_t)obj >> 4) & (NUM_SLOTS - 1)];
            if (slot.obj != obj) {
                slot.id = resolve_chrom_id(obj, chromkey, i);
                slot.obj = obj;
            }
            const int id = slot.id;
            if (start_data[i] < 0 || start_data[i] >= end_data[i] ||
                (uint64_t)end_data[i] > chromkey.get_chrom_size(id))
                verify_interval_coords(chromkey, id, start_data[i], end_data[i]);
            intervals.emplace_back(id, start_data[i], end_data[i]);
        }
        return;
    }

    // Slow path: use PySequence_GetItem / PyArray_GETITEM-style reads for
    // arbitrary input layouts (non-int64 numeric, lists, integer chroms,
    // pandas Series with Arrow backing, etc.). Same semantics as the
    // original implementation.
    for (Py_ssize_t i = 0; i < len; ++i) {
        PMPY chrom_val(PySequence_GetItem(py_chrom, i), true);
        PMPY start_val(PySequence_GetItem(py_start, i), true);
        PMPY end_val(PySequence_GetItem(py_end, i), true);

        if (!chrom_val || !start_val || !end_val) {
            PyErr_Clear();
            TGLError("Failed to get interval values at index %ld", (long)i);
        }

        // No pointer cache here: chrom_val is a new reference freed at the end
        // of each row, so the next row's object can reuse its address.
        int chromid = resolve_chrom_id((PyObject *)chrom_val, chromkey, i);

        int64_t start = PyLong_AsLongLong(start_val);
        int64_t end = PyLong_AsLongLong(end_val);

        // a missing (None) or non-integer coordinate, as R says of NA
        if (PyErr_Occurred()) {
            PyErr_Clear();
            TGLError("Invalid format of interval at index %ld", (long)i + 1);
        }

        if (start < 0 || start >= end ||
            (uint64_t)end > chromkey.get_chrom_size(chromid))
            verify_interval_coords(chromkey, chromid, start, end);
        intervals.emplace_back(chromid, start, end);
    }
}

extern PyObject *s_pm_err;

// Defined further down; declared here because the aggregating entry points above
// canonicalise their 1D scope before scanning it. misha does the same in
// GenomeTrackSummary/Quantiles/Cor/Screener/Sampler/Partition/Distribution:
// an overlapping scope must be counted once, not once per covering interval.
void intervals_sort(std::vector<GInterval> &intervals);
void intervals_unify_overlaps(std::vector<GInterval> &intervals, bool merge_touching = true);

static void parse_string_list(PyObject *obj, std::vector<std::string> &out, const char *what)
{
    out.clear();
    if (!obj || obj == Py_None) {
        return;
    }

    PMPY seq(PySequence_Fast(obj, what), true);
    if (!seq) {
        verror("%s", what);
    }

    PyObject *seq_obj = (PyObject *)seq;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq_obj);
    PyObject **items = PySequence_Fast_ITEMS(seq_obj);
    out.reserve((size_t)n);

    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *item = items[i];
        if (!PyUnicode_Check(item)) {
            verror("Expected list of strings");
        }
        out.emplace_back(PyUnicode_AsUTF8(item));
    }
}

// Database initialization
PyObject *pm_dbinit(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(false);

        const char *groot = NULL;
        const char *uroot = NULL;
        PyObject *py_config = NULL;

        if (!PyArg_ParseTuple(args, "s|sO", &groot, &uroot, &py_config)) {
            verror("Invalid arguments to pm_dbinit");
        }

        // Initialize the database
        if (!g_pmdb) {
            g_pmdb = new PMDb();
        }
        g_pmdb->init(groot ? groot : "", uroot ? uroot : "");

        // Also store in pymisha for backward compat
        g_pymisha->set_db_paths(groot ? groot : "", uroot ? uroot : "");

        vdebug("Database initialized: groot=%s, uroot=%s, chroms=%lu\n",
               groot ? groot : "(null)",
               uroot ? uroot : "(null)",
               (unsigned long)g_pmdb->chromkey().get_num_chroms());

        // the warning gsetroot gives for the database's seq/genome.idx, if any
        if (!g_pmdb->init_warning().empty())
            return PyUnicode_FromString(g_pmdb->init_warning().c_str());

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }

    Py_INCREF(Py_None);
    return Py_None;
}

// The per-chromosome files of a track or intervals set directory (GenomeTrack::ChromFiles), as R's
// gchrom_files gives them: one row per file named by a chromosome (by a pair if is_2d): chrom
// (chrom1, chrom2), its canonical name(s); file; used, whether it is the file that the readers open.
// converting: the files next to an intervals set's index count as without it, as a conversion packs
// them.
PyObject *pm_chrom_files(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        const char *dir = NULL;
        int is_2d = 0;
        int converting = 0;
        if (!PyArg_ParseTuple(args, "sp|p", &dir, &is_2d, &converting)) {
            verror("Invalid arguments to pm_chrom_files");
        }

        const GenomeChromKey &chromkey = g_pmdb->chromkey();
        std::unique_ptr<GenomeTrack::ChromFiles> own;
        if (converting)
            own.reset(new GenomeTrack::ChromFiles(chromkey, dir, true));
        const GenomeTrack::ChromFiles &files = converting ? *own : g_pmdb->chrom_files(dir);

        PMPY chroms1(PyList_New(0), true);
        PMPY chroms2(PyList_New(0), true);
        PMPY names(PyList_New(0), true);
        PMPY used(PyList_New(0), true);
        PMPY unnamed(PyList_New(0), true);
        auto append = [](PMPY &list, PyObject *item) {
            if (!item || PyList_Append((PyObject *)list, item)) {
                Py_XDECREF(item);
                verror("Out of memory");
            }
            Py_DECREF(item);
        };
        for (const GenomeTrack::ChromFiles::File &file : files.files()) {
            if (is_2d ? file.chromid1 < 0 : file.chromid < 0) {
                // a file of the directory not named by a chromosome (pair); not a symlink, which
                // counts only when it is
                if (!file.link)
                    append(unnamed, PyUnicode_FromString(file.name.c_str()));
                continue;
            }
            // used: the file read for its chromosome (pair); none in a dimension whose files the
            // readers stop at (a conflict, a file that cannot be reached)
            bool is_used = false;
            try {
                is_used = is_2d ? files.filename(file.chromid1, file.chromid2) == file.name
                                : files.filename(file.chromid) == file.name;
            } catch (TGLException &) {
            }
            if (is_2d) {
                append(chroms1, PyUnicode_FromString(chromkey.id2chrom(file.chromid1).c_str()));
                append(chroms2, PyUnicode_FromString(chromkey.id2chrom(file.chromid2).c_str()));
            } else
                append(chroms1, PyUnicode_FromString(chromkey.id2chrom(file.chromid).c_str()));
            append(names, PyUnicode_FromString(file.name.c_str()));
            PyObject *flag = is_used ? Py_True : Py_False;
            Py_INCREF(flag);
            append(used, flag);
        }

        PMPY res(PyDict_New(), true);
        if (is_2d) {
            PyDict_SetItemString(res, "chrom1", chroms1);
            PyDict_SetItemString(res, "chrom2", chroms2);
        } else
            PyDict_SetItemString(res, "chrom", chroms1);
        PyDict_SetItemString(res, "file", names);
        PyDict_SetItemString(res, "used", used);
        PyDict_SetItemString(res, "unnamed", unnamed);
        res.to_be_stolen();
        return (PyObject *)res;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// R misha's .gdb.check_genome_idx for the database at groot: raises where gsetroot stops for
// its seq/genome.idx, and returns gsetroot's warning (None if none). The chromosomes are those
// gdb_init gives the database (gdb_chrom_order), or the given names and sizes by chrom id.
PyObject *pm_gdb_check_genome_idx(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(false);

        const char *groot = NULL;
        PyObject *py_names = NULL;
        PyObject *py_sizes = NULL;
        if (!PyArg_ParseTuple(args, "s|OO", &groot, &py_names, &py_sizes)) {
            verror("Invalid arguments to pm_gdb_check_genome_idx");
        }

        std::vector<std::string> names;
        std::vector<uint64_t> sizes;
        if (py_names && py_names != Py_None) {
            parse_string_list(py_names, names, "names");
            PMPY seq(PySequence_Fast(py_sizes, "sizes must be a sequence"), true);
            if (!seq || (size_t)PySequence_Fast_GET_SIZE((PyObject *)seq) != names.size())
                verror("pm_gdb_check_genome_idx: names and sizes differ in length");
            for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE((PyObject *)seq); ++i) {
                PyObject *item = PySequence_Fast_GET_ITEM((PyObject *)seq, i);
                double v = PyFloat_AsDouble(item);
                if (v == -1.0 && PyErr_Occurred()) {
                    PyErr_Clear();
                    verror("pm_gdb_check_genome_idx: sizes must be numbers");
                }
                sizes.push_back((uint64_t)v);
            }
        } else {
            std::vector<std::string> file_names;
            std::vector<uint64_t> file_sizes;
            read_chrom_sizes(groot, file_names, file_sizes);
            GdbChromOrder order = gdb_chrom_order(groot, file_names);
            for (size_t idx : order.id_order) {
                names.push_back(order.names[idx]);
                sizes.push_back(file_sizes[idx]);
            }
        }

        std::string warning = check_genome_idx(groot, names, sizes);
        if (!warning.empty())
            return PyUnicode_FromString(warning.c_str());

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }

    Py_INCREF(Py_None);
    return Py_None;
}

// The chromosomes of the database at groot by chrom id, as gdb_init gives them
// (gdb_chrom_order): (canonical names, sizes, chrom_sizes.txt names, per-chromosome flag).
// Needs no initialized database.
PyObject *pm_gdb_chrom_order(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(false);

        const char *groot = NULL;
        if (!PyArg_ParseTuple(args, "s", &groot)) {
            verror("Invalid arguments to pm_gdb_chrom_order");
        }

        std::vector<std::string> file_names;
        std::vector<uint64_t> file_sizes;
        read_chrom_sizes(groot, file_names, file_sizes);
        GdbChromOrder order = gdb_chrom_order(groot, file_names);

        const size_t n = order.id_order.size();
        PMPY names(PyList_New(n), true);
        PMPY sizes(PyList_New(n), true);
        PMPY orig(PyList_New(n), true);
        if (!names || !sizes || !orig) {
            verror("Out of memory");
        }
        for (size_t i = 0; i < n; ++i) {
            const size_t idx = order.id_order[i];
            PyObject *name = PyUnicode_FromString(order.names[idx].c_str());
            PyObject *size = PyLong_FromUnsignedLongLong(file_sizes[idx]);
            PyObject *orig_name = PyUnicode_FromString(file_names[idx].c_str());
            if (!name || !size || !orig_name) {
                Py_XDECREF(name);
                Py_XDECREF(size);
                Py_XDECREF(orig_name);
                verror("Invalid chromosome name in %s/chrom_sizes.txt", groot);
            }
            PyList_SET_ITEM((PyObject *)names, i, name);
            PyList_SET_ITEM((PyObject *)sizes, i, size);
            PyList_SET_ITEM((PyObject *)orig, i, orig_name);
        }
        PyObject *res = Py_BuildValue("(OOOO)", (PyObject *)names, (PyObject *)sizes, (PyObject *)orig,
                                      order.per_chromosome ? Py_True : Py_False);
        if (!res) {
            verror("Out of memory");
        }
        return res;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

PyObject *pm_dbsetdatasets(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        PyObject *py_datasets = NULL;
        if (!PyArg_ParseTuple(args, "O", &py_datasets)) {
            verror("Invalid arguments to pm_dbsetdatasets");
        }

        if (!g_pmdb || !g_pmdb->is_initialized()) {
            verror("Database not initialized. Call gdb_init() first.");
        }

        std::vector<std::string> datasets;
        parse_string_list(py_datasets, datasets, "datasets must be a sequence of strings");

        g_pmdb->set_datasets(datasets);

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }

    Py_INCREF(Py_None);
    return Py_None;
}

// Set the working directory (gdir_cd); the track list follows at the next pm_dbreload
PyObject *pm_dbsetgwd(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        const char *gwd = NULL;
        if (!PyArg_ParseTuple(args, "s", &gwd)) {
            verror("Invalid arguments to pm_dbsetgwd");
        }
        if (!g_pmdb || !g_pmdb->is_initialized()) {
            verror("Database not initialized. Call gdb_init() first.");
        }
        g_pmdb->set_gwd(gwd);

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
    Py_RETURN_NONE;
}

// Whether the working directory is a subdirectory, where names are relative to it
PyObject *pm_gwd_is_subdir(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        if (!g_pmdb || !g_pmdb->is_initialized()) {
            verror("Database not initialized. Call gdb_init() first.");
        }
        if (g_pmdb->gwd_is_subdir()) {
            Py_RETURN_TRUE;
        }
        Py_RETURN_FALSE;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// The directory a new track of this name is created in
PyObject *pm_new_track_path(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        const char *track_name = NULL;
        if (!PyArg_ParseTuple(args, "s", &track_name)) {
            verror("Invalid arguments to pm_new_track_path");
        }
        if (!g_pmdb) {
            verror("Database not initialized. Call gdb_init() first.");
        }
        std::string path = g_pmdb->new_track_path(track_name);
        PMPY result(PyUnicode_FromString(path.c_str()), true);
        result.to_be_stolen();
        return (PyObject *)result;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

PyObject *pm_dbgetdatasets(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        if (!g_pmdb || !g_pmdb->is_initialized()) {
            verror("Database not initialized. Call gdb_init() first.");
        }

        const auto &datasets = g_pmdb->datasets();
        PMPY list(PyList_New(datasets.size()), true);
        for (size_t i = 0; i < datasets.size(); ++i) {
            PyList_SetItem((PyObject *)list, i, PyUnicode_FromString(datasets[i].c_str()));
        }
        list.to_be_stolen();
        return (PyObject *)list;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

PyObject *pm_track_dataset(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        PyObject *py_track = NULL;
        if (!PyArg_ParseTuple(args, "O", &py_track)) {
            verror("Invalid arguments to pm_track_dataset");
        }

        if (!g_pmdb || !g_pmdb->is_initialized()) {
            verror("Database not initialized. Call gdb_init() first.");
        }

        if (!PyUnicode_Check(py_track)) {
            verror("Track name must be a string");
        }
        std::string track_name = PyUnicode_AsUTF8(py_track);

        if (!g_pmdb->track_exists(track_name)) {
            Py_RETURN_NONE;
        }

        std::string root = g_pmdb->track_dataset(track_name);
        PMPY result(PyUnicode_FromString(root.c_str()), true);
        result.to_be_stolen();
        return (PyObject *)result;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// The chrom id of each chromosome name (any of its names), -1 for a name the database
// does not know.
PyObject *pm_chrom_ids(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        PyObject *py_chroms = NULL;
        if (!PyArg_ParseTuple(args, "O", &py_chroms)) {
            verror("Invalid arguments to pm_chrom_ids");
        }
        if (!g_pmdb || !g_pmdb->is_initialized()) {
            verror("Database not initialized. Call gdb_init() first.");
        }

        std::vector<std::string> chroms;
        parse_string_list(py_chroms, chroms, "chroms must be a sequence of strings");
        PMPY out(PyList_New(chroms.size()), true);
        if (!out) {
            verror("Out of memory");
        }
        const GenomeChromKey &chromkey = g_pmdb->chromkey();
        for (size_t i = 0; i < chroms.size(); ++i) {
            long chromid = -1;
            try {
                chromid = chromkey.chrom2id(chroms[i]);
            } catch (TGLException &) {
            }
            PyObject *id = PyLong_FromLong(chromid);
            if (!id) {
                verror("Out of memory");
            }
            PyList_SET_ITEM((PyObject *)out, i, id);
        }
        out.to_be_stolen();
        return (PyObject *)out;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

PyObject *pm_normalize_chroms(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        PyObject *py_chroms = NULL;
        int unknown_none = 0;   // an unknown name gives None instead of an error
        if (!PyArg_ParseTuple(args, "O|p", &py_chroms, &unknown_none)) {
            verror("Invalid arguments to pm_normalize_chroms");
        }

        if (!g_pmdb || !g_pmdb->is_initialized()) {
            verror("Database not initialized. Call gdb_init() first.");
        }

        PMPY seq(PySequence_Fast(py_chroms, "chroms must be a sequence"), true);
        if (!seq) {
            verror("chroms must be a sequence");
        }

        PyObject *seq_obj = (PyObject *)seq;
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq_obj);
        PyObject **items = PySequence_Fast_ITEMS(seq_obj);
        PMPY out(PyList_New(n), true);

        const GenomeChromKey &chromkey = g_pmdb->chromkey();

        for (Py_ssize_t i = 0; i < n; ++i) {
            std::string name = py_chrom_name(items[i], i);
            int chromid = unknown_none ? chromkey.find_chromid(name) : chromkey.chrom2id(name);

            if (chromid < 0) {
                Py_INCREF(Py_None);
                PyList_SetItem((PyObject *)out, i, Py_None);
                continue;
            }
            PyList_SetItem((PyObject *)out, i,
                           PyUnicode_FromString(chromkey.id2chrom(chromid).c_str()));
        }

        out.to_be_stolen();
        return (PyObject *)out;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

PyObject *pm_dbreload(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        if (g_pmdb && g_pmdb->is_initialized()) {
            g_pmdb->reload();
        }
        vdebug("Database reload requested\n");
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }

    Py_INCREF(Py_None);
    return Py_None;
}

PyObject *pm_dbunload(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(false);

        if (g_pmdb) {
            g_pmdb->unload();
        }
        if (g_pymisha) {
            g_pymisha->set_db_paths("", "");
        }
        vdebug("Database unloaded\n");
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }

    Py_INCREF(Py_None);
    return Py_None;
}

// ---------------------------------------------------------------------------
//  Range-based interval splitting for intra-chromosome parallelization
// ---------------------------------------------------------------------------

// Port of R misha's split_intervals_1d_by_range: walk intervals linearly,
// accumulate range per worker, split individual intervals at bin-aligned
// boundaries.
static void split_intervals_by_range(const std::vector<GInterval> &intervals,
                                     int desired_kids,
                                     int64_t split_align,
                                     std::vector<std::vector<SplitInterval>> &out_kids)
{
    out_kids.clear();
    if (intervals.empty())
        return;

    int64_t total_range = 0;
    for (const auto &iv : intervals)
        total_range += iv.end - iv.start;

    if (total_range <= 0)
        return;

    desired_kids = std::max(1, desired_kids);
    if ((int64_t)desired_kids > total_range)
        desired_kids = (int)total_range;

    int kids_left = desired_kids;
    int64_t range_left = total_range;
    int64_t kid_range = 0;

    out_kids.emplace_back();  // first worker bucket

    for (uint64_t idx = 0; idx < intervals.size(); ++idx) {
        const GInterval &iinterv = intervals[idx];
        int64_t seg_start = iinterv.start;
        const int64_t seg_end_total = iinterv.end;

        while (seg_start < seg_end_total) {
            if (kids_left <= 1) {
                // Last worker: absorb everything remaining
                SplitInterval si;
                si.interval = GInterval(iinterv.chromid, seg_start, seg_end_total, iinterv.strand, iinterv.udata);
                si.original_idx = idx;
                out_kids.back().push_back(si);

                int64_t seg_range = seg_end_total - seg_start;
                kid_range += seg_range;
                range_left -= seg_range;
                seg_start = seg_end_total;
                continue;
            }

            // The kid's share of what was left when it started: range_left has
            // already lost the kid's own segments, so dividing it alone made each
            // kid stop at 1/(kids_left + 1) of the rest and left the last kid
            // about twice the share of the others whenever the scope has many
            // intervals (a genome of many contigs).
            int64_t target_kid_range = (range_left + kid_range + kids_left - 1) / kids_left;
            int64_t need = target_kid_range - kid_range;

            if (need <= 0 && !out_kids.back().empty()) {
                --kids_left;
                out_kids.emplace_back();
                kid_range = 0;
                continue;
            }

            int64_t chunk_end = seg_end_total;
            if (need > 0 && seg_start + need < seg_end_total)
                chunk_end = seg_start + need;

            if (split_align > 0 && chunk_end < seg_end_total) {
                int64_t aligned_end = (chunk_end / split_align) * split_align;
                if (aligned_end <= seg_start)
                    aligned_end = ((seg_start / split_align) + 1) * split_align;
                // No bin boundary left inside the interval: don't cut it at an
                // unaligned point, or one iterator bin becomes two rows.
                chunk_end = aligned_end < seg_end_total ? aligned_end : seg_end_total;
            }

            if (chunk_end <= seg_start)
                chunk_end = seg_start + 1;

            SplitInterval si;
            si.interval = GInterval(iinterv.chromid, seg_start, chunk_end, iinterv.strand, iinterv.udata);
            si.original_idx = idx;
            out_kids.back().push_back(si);

            int64_t seg_range = chunk_end - seg_start;
            kid_range += seg_range;
            range_left -= seg_range;
            seg_start = chunk_end;

            if (kid_range >= target_kid_range && kids_left > 1) {
                --kids_left;
                out_kids.emplace_back();
                kid_range = 0;
            }
        }
    }

    // Trim trailing empty workers
    while (!out_kids.empty() && out_kids.back().empty())
        out_kids.pop_back();
}

// Test only (R misha's C_split_by_range_shares): the bp each kid gets from
// split_intervals_by_range() for consecutive intervals of the given lengths on one
// chromosome. pm_split_by_range_shares(lengths, kids, align) -> list of float.
PyObject *pm_split_by_range_shares(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(false);

        PyObject *py_lengths = NULL;
        int kids = 0;
        long align = 0;
        if (!PyArg_ParseTuple(args, "Oil", &py_lengths, &kids, &align))
            verror("lengths must be a sequence of numbers, kids and align integers");

        PMPY seq(PySequence_Fast(py_lengths, "lengths must be a sequence of numbers"), true);
        if (!seq)
            verror("lengths must be a sequence of numbers");

        std::vector<GInterval> intervals;
        int64_t pos = 0;
        Py_ssize_t n = PySequence_Fast_GET_SIZE((PyObject *)seq);
        PyObject **items = PySequence_Fast_ITEMS((PyObject *)seq);
        for (Py_ssize_t i = 0; i < n; ++i) {
            double v = PyFloat_AsDouble(items[i]);
            if (PyErr_Occurred()) {
                PyErr_Clear();
                verror("lengths must be a sequence of numbers");
            }
            const int64_t len = (int64_t)v;
            if (len <= 0)
                verror("lengths must be positive");
            intervals.push_back(GInterval(0, pos, pos + len, 0));
            pos += len;
        }

        std::vector<std::vector<SplitInterval>> out_kids;
        split_intervals_by_range(intervals, kids, align, out_kids);

        PMPY result(PyList_New(out_kids.size()), true);
        for (size_t k = 0; k < out_kids.size(); ++k) {
            double r = 0;
            for (const SplitInterval &si : out_kids[k])
                r += (double)(si.interval.end - si.interval.start);
            PyList_SET_ITEM((PyObject *)result, k, PyFloat_FromDouble(r));
        }
        result.to_be_stolen();
        return (PyObject *)result;
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

void extract_sub_intervals(const std::vector<SplitInterval> &split, std::vector<GInterval> &sub,
                           std::vector<uint64_t> *id_remap)
{
    sub.clear();
    sub.reserve(split.size());
    if (id_remap) {
        id_remap->clear();
        id_remap->reserve(split.size());
    }
    for (const auto &si : split) {
        sub.push_back(si.interval);
        if (id_remap)
            id_remap->push_back(si.original_idx);
    }
}

static int64_t total_intervals_scope(const std::vector<GInterval> &intervals) {
    int64_t total = 0;
    for (const auto &iv : intervals) total += iv.end - iv.start;
    return total;
}

// See PMMultitask.h
std::vector<std::vector<SplitInterval>> plan_kids(const std::vector<GInterval> &intervals, int64_t range_split_bin,
                                                  int64_t iterator_policy, bool split_by_bp)
{
    std::vector<std::vector<SplitInterval>> kids;
    if (!g_pymisha->multitasking_avail() || intervals.empty())
        return kids;

    const int64_t num_cores = process_cpu_count();
    const int max_kids = (int)std::min<int64_t>(std::min<int64_t>(2 * num_cores, g_pymisha->max_processes()), MAX_KIDS);
    if (max_kids < 2)
        return kids;

    int64_t range = total_intervals_scope(intervals);
    const uint64_t min_scope = g_pymisha->min_scope4process();

    if (range_split_bin > 0) {
        // Below 500 kb a kid's share takes less time than the kid costs (R misha)
        const uint64_t scope_floor = std::max<uint64_t>(min_scope, 500000);
        const uint64_t total_bins = (uint64_t)((range + range_split_bin - 1) / range_split_bin);
        const uint64_t by_bins = std::max<uint64_t>(1, (total_bins + 49999) / 50000);
        // A motif scan (pwm, pwm edit distance, potts) costs per bp of the bin and its flanks, not
        // per bin: pwm.max at iterator 1000 over 40 Mb is 40000 bins, one kid by the bins cap,
        // though seconds of work. The bp floor alone sizes its kids. Not for k-mer and masked
        // counts: at 2-15 ns per bp a 500 kbp kid is less work than its fork, so they keep the
        // bins cap.
        if ((uint64_t)range > scope_floor) {
            uint64_t by_scope = ((uint64_t)range + scope_floor - 1) / scope_floor;
            int desired = (int)std::min<uint64_t>(max_kids, split_by_bp ? by_scope : std::min(by_scope, by_bins));
            if (desired >= 2)
                split_intervals_by_range(intervals, desired, range_split_bin, kids);
        }
    } else {
        // the chromosomes' runs in the scope
        int num_chroms = 1;
        for (size_t i = 1; i < intervals.size(); ++i) {
            if (!iterator_policy && intervals[i].chromid < intervals[i - 1].chromid)
                return kids;
            num_chroms += intervals[i].chromid != intervals[i - 1].chromid;
        }
        int num_avail_kids = std::min(max_kids, num_chroms) - 1;
        int num_remaining_chroms = num_chroms - 1;
        int64_t kid_range = 0;

        kids.emplace_back();
        for (size_t i = 0; i < intervals.size(); ++i) {
            if (i && intervals[i].chromid != intervals[i - 1].chromid && num_avail_kids) {
                int64_t chrom_range = 0;
                for (size_t j = i; j < intervals.size() && intervals[j].chromid == intervals[i].chromid; ++j)
                    chrom_range += intervals[j].end - intervals[j].start;

                if ((uint64_t)kid_range > min_scope && (uint64_t)range > min_scope &&
                    (uint64_t)(kid_range + chrom_range) >= (uint64_t)(range / num_avail_kids)) {
                    --num_avail_kids;
                    kid_range = 0;
                    kids.emplace_back();
                }
                --num_remaining_chroms;
                num_avail_kids = std::min(num_avail_kids, num_remaining_chroms);
            }
            const int64_t interv_range = intervals[i].end - intervals[i].start;
            kid_range += interv_range;
            range -= interv_range;
            kids.back().push_back({intervals[i], (uint64_t)i});
        }
    }

    if (kids.size() < 2)
        kids.clear();
    return kids;
}

// See PMMultitask.h
bool kids_can_hold_tracks(const std::vector<std::vector<SplitInterval>> &plan,
                          const std::vector<const PMTrackExpressionVars *> &vars, int64_t iterator_policy)
{
    const uint64_t budget = g_pymisha->memory_budget();
    if (!budget)
        return true;
    std::unordered_map<int, uint64_t> of_chrom;
    uint64_t total = 0;
    for (const auto &kid : plan) {
        uint64_t most = 0;
        int last_chromid = -1;
        for (const SplitInterval &si : kid) {
            const int chromid = si.interval.chromid;
            if (chromid == last_chromid)
                continue;
            last_chromid = chromid;
            auto it = of_chrom.find(chromid);
            if (it == of_chrom.end()) {
                uint64_t bytes = 0;
                for (const PMTrackExpressionVars *v : vars)
                    bytes += v->track_memory(chromid, !iterator_policy);
                it = of_chrom.emplace(chromid, bytes).first;
            }
            most = std::max(most, it->second);
        }
        total += most;
    }
    return total <= budget * 15 / 100;
}

// See PMMultitask.h
std::vector<std::vector<SplitInterval>> plan_scan_kids(const char *func, const PMTrackExprScanner &scanner,
                                                       const std::vector<GInterval> &intervals, int64_t range_split_bin,
                                                       int64_t iterator_policy, bool split_by_bp)
{
    std::vector<std::vector<SplitInterval>> plan = plan_kids(intervals, range_split_bin, iterator_policy, split_by_bp);
    const bool can_scan = scanner.kid_can_scan();
    if (plan.empty() || (can_scan && kids_can_hold_tracks(plan, {&scanner.get_expr_vars()}, iterator_policy)))
        return plan;

    if (PyObject *shared = PyImport_ImportModule("pymisha._shared")) {
        PyObject *res = PyObject_CallMethod(shared, "_log_one_process", "ssn", func,
                                            can_scan ? "the memory limit of the job does not hold the parts of the "
                                                       "sparse or array tracks that the processes read"
                                                     : scanner.python_scan_reason().c_str(),
                                            (Py_ssize_t)plan.size());
        Py_XDECREF(res);
        Py_DECREF(shared);
    }
    PyErr_Clear();  // the record is a courtesy: the scan goes on without it
    return {};
}

// The number of bins a fixed-bin iterator (iterator_policy > 0) gives over intervals, as R misha's
// estimate_fixed_bin_bins(); 0 for any other iterator
static uint64_t estimate_fixed_bins(const std::vector<GInterval> &intervals, int64_t iterator_policy)
{
    if (iterator_policy <= 0)
        return 0;
    uint64_t bins = 0;
    for (const GInterval &interval : intervals) {
        int64_t start_bin = (int64_t)floor(interval.start / (double)iterator_policy);
        int64_t end_bin = (int64_t)ceil(interval.end / (double)iterator_policy);
        if (end_bin > start_bin)
            bins += (uint64_t)(end_bin - start_bin);
    }
    return bins;
}

// The most iterator intervals a scan of intervals can give: the bins of a fixed-bin iterator, the
// intervals themselves (iterator_policy -1), or an interval per bp for a track's own intervals
static uint64_t max_iterator_intervals(const std::vector<GInterval> &intervals, int64_t iterator_policy)
{
    if (iterator_policy > 0)
        return estimate_fixed_bins(intervals, iterator_policy);
    if (iterator_policy < 0)
        return intervals.size();
    uint64_t bps = 0;
    for (const GInterval &interval : intervals)
        bps += interval.end - interval.start;
    return bps;
}

// The number of iterator intervals a scan of intervals gives, for prepare4multitasking(): 0 (not
// known) for the intervals of a sparse or array track
static uint64_t known_iterator_intervals(PMTrackExprScanner &scanner, const std::vector<GInterval> &intervals,
                                         int64_t iterator_policy)
{
    std::string path;
    const int64_t policy = iterator_policy ? iterator_policy : scanner.implicit_iterator(path);
    return policy ? max_iterator_intervals(intervals, policy) : 0;
}

// The scope's row (1-based) of the current interval of a kid's scan, from its intervals' rows
static inline uint64_t scope_row_id(const PMTrackExprScanner &scanner, const std::vector<uint64_t> &ids)
{
    uint64_t local_id = scanner.last_interval_id();
    return local_id >= 1 && local_id <= ids.size() ? ids[local_id - 1] + 1 : local_id;
}

// ---------------------------------------------------------------------------

static PyObject *get_progress_cb(PyObject *py_config)
{
    if (!py_config || py_config == Py_None || !PyDict_Check(py_config)) {
        return NULL;
    }

    PyObject *cb = PyDict_GetItemString(py_config, "_progress_cb");
    if (!cb)
        cb = thread_progress_cb();
    if (cb && cb != Py_None && !PyCallable_Check(cb)) {
        verror("progress callback must be callable");
    }
    return (cb && cb != Py_None) ? cb : NULL;
}

static bool get_config_bool(PyObject *py_config, const char *key, bool default_value)
{
    if (!py_config || py_config == Py_None || !PyDict_Check(py_config)) {
        return default_value;
    }

    PyObject *value = PyDict_GetItemString(py_config, key);
    if (!value || value == Py_None) {
        return default_value;
    }

    int truth = PyObject_IsTrue(value);
    if (truth < 0) {
        verror("Config key '%s' must be truthy/falsy", key);
    }
    return truth != 0;
}

long parse_iterator_policy(PyObject *py_iterator, long default_policy, const char *context)
{
    if (!py_iterator || py_iterator == Py_None) {
        return default_policy;
    }

    // A string here names no track and no intervals set (the Python side resolves those), as R
    // says of it (TrackExpressionScanner, interv2path)
    if (PyUnicode_Check(py_iterator)) {
        const char *name = PyUnicode_AsUTF8(py_iterator);
        if (!name) {
            PyErr_Clear();
            verror("%s: iterator must be an integer or float", context);
        }
        for (const char *c = name; *c; ++c) {
            if (!((*c >= 'a' && *c <= 'z') || (*c >= 'A' && *c <= 'Z') || (*c >= '0' && *c <= '9') || *c == '_' || *c == '.'))
                verror("Invalid interval name %s. Only alphanumeric characters and _ are allowed in the name.", name);
        }
        verror("%s", with_unlisted_hint(std::string("Invalid iterator: ") + name +
                                        " is neither a name of a track nor a name of an intervals set", {name}).c_str());
    }

    if (PyLong_Check(py_iterator)) {
        long val = PyLong_AsLong(py_iterator);
        if (PyErr_Occurred()) {
            verror("%s: iterator value out of range", context);
        }
        return val;
    }

    if (PyFloat_Check(py_iterator)) {
        double val = PyFloat_AsDouble(py_iterator);
        if (!std::isfinite(val)) {
            verror("%s: iterator must be a finite number", context);
        }
        if (val > (double)LONG_MAX || val < (double)LONG_MIN) {
            verror("%s: iterator value out of range", context);
        }
        return (long)val;
    }

    if (PyNumber_Check(py_iterator)) {
        PMPY as_long(PyNumber_Long(py_iterator), true);
        if (!as_long) {
            verror("%s: iterator must be an integer or float", context);
        }
        long val = PyLong_AsLong((PyObject *)as_long);
        if (PyErr_Occurred()) {
            verror("%s: iterator value out of range", context);
        }
        return val;
    }

    verror("%s: iterator must be an integer or float", context);
    return default_policy;
}

// Direct-to-NumPy extract: scans directly into PMDirectAccumulator,
// bypassing intermediate std::vector storage and the PMDataFrame copy.
static void run_extract_direct(PMDirectAccumulator &acc,
                               PMTrackExprScanner &scanner,
                               size_t num_exprs,
                               const std::vector<std::string> &colnames,
                               const std::vector<GInterval> &intervals)
{
    if (intervals.empty()) {
        return;
    }

    scanner.start(intervals);

    uint64_t est_size = scanner.get_iterator()->size();
    g_pymisha->verify_memory(est_size);     // the rows, where the iterator knows their number
    acc.init(est_size, colnames);

    // The scanner's evaluated rows, a batch at a time
    const uint64_t max_rows = g_pymisha->max_data_size();
    std::vector<const double *> values(num_exprs);

    while (!scanner.isend()) {
        const size_t n = scanner.batch_size();
        for (size_t iexpr = 0; iexpr < num_exprs; ++iexpr)
            values[iexpr] = scanner.batch_doubles(iexpr);
        acc.write_rows(n, scanner.batch_intervals(), values.data(), scanner.batch_interval_ids());

        // a check per row stops at row max_rows + 1 and names it
        g_pymisha->verify_max_data_size(std::min<uint64_t>(acc.size(), max_rows + 1), "Result", "rows");
        check_interrupt();
        scanner.skip_batch();
    }
}

// The scan of run_extract_direct() with its values written into an array, not collected as columns
// (the matrix extract). sink is (out, rows, starts, bin_size): the value of expression i in an iterator
// interval of scope interval k (intervalID k + 1) goes to
// out[rows[k], (the interval's start - starts[k]) / bin_size, i], cast to out's type. out is a 3D
// float32 or float64 array of any strides, rows and starts int64 arrays with an entry per scope
// interval.
static void run_extract_into(PMTrackExprScanner &scanner, size_t num_exprs, const std::vector<GInterval> &intervals,
                             PyObject *py_sink)
{
    PyObject *py_out = NULL, *py_rows = NULL, *py_starts = NULL;
    long long bin_size = 0;
    if (!PyTuple_Check(py_sink) || !PyArg_ParseTuple(py_sink, "OOOL", &py_out, &py_rows, &py_starts, &bin_size))
        verror("Invalid sink argument to pm_extract");

    auto is_index = [&](PyObject *obj) {
        return PyArray_Check(obj) && PyArray_NDIM((PyArrayObject *)obj) == 1 &&
               PyArray_TYPE((PyArrayObject *)obj) == NPY_INT64 && PyArray_ISCARRAY_RO((PyArrayObject *)obj) &&
               (size_t)PyArray_DIM((PyArrayObject *)obj, 0) == intervals.size();
    };
    PyArrayObject *out = (PyArrayObject *)py_out;
    if (!PyArray_Check(py_out) || PyArray_NDIM(out) != 3 || !PyArray_ISBEHAVED(out) ||
        (PyArray_TYPE(out) != NPY_FLOAT32 && PyArray_TYPE(out) != NPY_FLOAT64) ||
        (size_t)PyArray_DIM(out, 2) != num_exprs || !is_index(py_rows) || !is_index(py_starts) || bin_size <= 0)
        verror("Invalid sink argument to pm_extract");

    const int64_t *rows = (const int64_t *)PyArray_DATA((PyArrayObject *)py_rows);
    const int64_t *starts = (const int64_t *)PyArray_DATA((PyArrayObject *)py_starts);
    const int64_t num_rows = PyArray_DIM(out, 0);
    const int64_t num_bins = PyArray_DIM(out, 1);
    const npy_intp row_stride = PyArray_STRIDE(out, 0);
    const npy_intp bin_stride = PyArray_STRIDE(out, 1);
    const npy_intp expr_stride = PyArray_STRIDE(out, 2);
    const bool is_float = PyArray_TYPE(out) == NPY_FLOAT32;
    char *data = PyArray_BYTES(out);

    scanner.start(intervals);

    const uint64_t max_rows = g_pymisha->max_data_size();
    uint64_t num_written = 0;
    std::vector<npy_intp> offsets;

    while (!scanner.isend()) {
        const size_t n = scanner.batch_size();
        const GInterval *batch = scanner.batch_intervals();
        const uint64_t *ids = scanner.batch_interval_ids();

        offsets.resize(n);
        for (size_t j = 0; j < n; ++j) {
            const uint64_t k = ids[j] - 1;
            if (k >= intervals.size())
                verror("Iterator interval of an unknown scope interval");
            const int64_t row = rows[k];
            const int64_t bin = batch[j].start >= starts[k] ? (batch[j].start - starts[k]) / bin_size : -1;
            if (row < 0 || row >= num_rows || bin < 0 || bin >= num_bins)
                verror("Iterator interval outside the matrix");
            offsets[j] = row * row_stride + bin * bin_stride;
        }

        for (size_t iexpr = 0; iexpr < num_exprs; ++iexpr) {
            const double *vals = scanner.batch_doubles(iexpr);
            char *expr_data = data + iexpr * expr_stride;
            if (is_float) {
                for (size_t j = 0; j < n; ++j)
                    *(float *)(expr_data + offsets[j]) = (float)vals[j];
            } else {
                for (size_t j = 0; j < n; ++j)
                    *(double *)(expr_data + offsets[j]) = vals[j];
            }
        }

        // the limit on the rows of the result, as in run_extract_direct()
        num_written += n;
        g_pymisha->verify_max_data_size(std::min<uint64_t>(num_written, max_rows + 1), "Result", "rows");
        check_interrupt();
        scanner.skip_batch();
    }
}

// What a row of gextract takes at the peak of the call, for PyMisha::set_record_bytes(). Measured
// (cgroup v2 memory.current of jobs of 5M to 33M rows, one process and 4, pandas 3): 128 bytes
// with 1 expression, 176 with 4, 369 with 16; the peak is the data frame being made of the
// columns, in the calling process.
static inline uint64_t extract_row_bytes(size_t num_exprs)
{
    return 114 + 16 * num_exprs;
}

// The result size of a kid of gextract: a row is start, end, intervalID, the values, chromid
static inline uint64_t extract_kid_row_size(size_t num_exprs)
{
    return 3 * sizeof(int64_t) + num_exprs * sizeof(double) + sizeof(int32_t);
}

// gextract over the kids of plan (the scanner prepared, the shared memory too): each kid hands over
// its rows by columns, and the parent puts them one after another in kid order, which is the order
// of one process
static void run_extract_kids(PMDirectAccumulator &acc,
                             PMTrackExprScanner &scanner,
                             size_t num_exprs,
                             const std::vector<std::string> &colnames,
                             const std::vector<std::vector<SplitInterval>> &plan,
                             PyObject *progress_cb)
{
    static_assert(sizeof(long) == sizeof(int64_t), "intervalID is a long");
    fork_kids(plan, progress_cb, [&](int, const std::vector<GInterval> &sub, const std::vector<uint64_t> &ids) {
        std::vector<int64_t> starts, ends, row_ids;
        std::vector<int32_t> chromids;
        std::vector<std::vector<double>> values(num_exprs);

        scanner.set_scope_rows(&ids);
        scanner.start(sub);
        const uint64_t max_rows = g_pymisha->max_data_size();

        // The rows of a fixed-bin iterator, counted in advance as PMFixedBinIterator steps through the
        // bins of each interval (one row for an interval of no bin), are written straight into the
        // kid's block, a batch of each column at a time
        const PMFixedBinIterator *bin_itr = dynamic_cast<const PMFixedBinIterator *>(scanner.get_iterator());
        if (bin_itr && !bin_itr->is_interval_relative()) {
            const double binsize = (double)bin_itr->get_bin_size();
            uint64_t capacity = 0;
            for (const GInterval &interval : sub) {
                const int64_t first_bin = (int64_t)(interval.start / binsize);
                const int64_t end_bin = (int64_t)ceil(interval.end / binsize);
                capacity += end_bin > first_bin ? end_bin - first_bin : 1;
            }
            // the per-row check of the scan, made once for all the rows: it fails with the message
            // that check gives when the scan reaches the limit
            g_pymisha->verify_max_data_size(std::min<uint64_t>(capacity, max_rows + 1), "Result", "rows");

            char *res = (char *)PyMisha::allocate_res(capacity);
            int64_t *starts_col = (int64_t *)res;
            int64_t *ends_col = starts_col + capacity;
            int64_t *ids_col = ends_col + capacity;
            double *vals_col = (double *)(ids_col + capacity);
            int32_t *chroms_col = (int32_t *)(vals_col + num_exprs * capacity);
            uint64_t row = 0;
            while (!scanner.isend()) {
                const size_t n = scanner.batch_size();
                if (n > capacity - row)
                    verror("gextract: a kid's scan gave more rows than counted");
                const GInterval *intervals = scanner.batch_intervals();
                const uint64_t *local_ids = scanner.batch_interval_ids();
                for (size_t i = 0; i < n; ++i) {
                    starts_col[row + i] = intervals[i].start;
                    ends_col[row + i] = intervals[i].end;
                    chroms_col[row + i] = intervals[i].chromid;
                    ids_col[row + i] = (int64_t)(local_ids[i] >= 1 && local_ids[i] <= ids.size() ? ids[local_ids[i] - 1] + 1
                                                                                              : local_ids[i]);
                }
                for (size_t iexpr = 0; iexpr < num_exprs; ++iexpr)
                    memcpy(vals_col + iexpr * capacity + row, scanner.batch_doubles(iexpr), n * sizeof(double));
                row += n;
                scanner.skip_batch();
            }
            if (row != capacity)
                verror("gextract: a kid's scan gave fewer rows than counted");
            return;
        }

        // as many rows as the iterator's intervals (0 where they are not known), which one process
        // reserves too; more than max_data_size fail anyway
        const size_t est_rows = std::min<uint64_t>(scanner.get_iterator()->size(), g_pymisha->max_data_size());
        starts.reserve(est_rows);
        ends.reserve(est_rows);
        row_ids.reserve(est_rows);
        chromids.reserve(est_rows);
        for (auto &vals : values)
            vals.reserve(est_rows);

        // the scanner's evaluated rows, a batch at a time
        while (!scanner.isend()) {
            const size_t n = scanner.batch_size();
            const uint64_t prev_rows = starts.size();
            const GInterval *intervals = scanner.batch_intervals();
            const uint64_t *local_ids = scanner.batch_interval_ids();
            for (size_t i = 0; i < n; ++i) {
                starts.push_back(intervals[i].start);
                ends.push_back(intervals[i].end);
                chromids.push_back(intervals[i].chromid);
                // the scope's row of the interval, as scope_row_id()
                row_ids.push_back((int64_t)(local_ids[i] >= 1 && local_ids[i] <= ids.size() ? ids[local_ids[i] - 1] + 1
                                                                                         : local_ids[i]));
            }
            for (size_t iexpr = 0; iexpr < num_exprs; ++iexpr) {
                const double *vals = scanner.batch_doubles(iexpr);
                values[iexpr].insert(values[iexpr].end(), vals, vals + n);
            }
            // a check per row stops at row max_rows + 1 and names it
            g_pymisha->verify_max_data_size(std::min<uint64_t>(starts.size(), max_rows + 1), "Result", "rows");
            // the last count update_res_data_size() takes per row would have written
            if ((prev_rows >> 16) != (starts.size() >> 16))
                PyMisha::update_res_data_size(starts.size() & ~(uint64_t)0xFFFF);
            scanner.skip_batch();
        }

        const size_t n = starts.size();
        char *res = (char *)PyMisha::allocate_res(n);
        auto pack = [&](const void *src, size_t bytes) {
            if (bytes)
                memcpy(res, src, bytes);
            res += bytes;
        };
        pack(starts.data(), n * sizeof(int64_t));
        pack(ends.data(), n * sizeof(int64_t));
        pack(row_ids.data(), n * sizeof(int64_t));
        for (size_t iexpr = 0; iexpr < num_exprs; ++iexpr)
            pack(values[iexpr].data(), n * sizeof(double));
        pack(chromids.data(), n * sizeof(int32_t));
    });

    uint64_t total = 0;
    for (size_t kid = 0; kid < plan.size(); ++kid)
        total += PyMisha::get_kid_res_size(kid);
    g_pymisha->verify_max_data_size(total, "Result", "rows");

    acc.init(total, colnames);
    std::vector<const double *> values(num_exprs);
    for (size_t kid = 0; kid < plan.size(); ++kid) {
        const size_t n = PyMisha::get_kid_res_size(kid);
        const char *res = (const char *)PyMisha::get_kid_res(kid);
        const int64_t *starts = (const int64_t *)res;
        const int64_t *ends = starts + n;
        const int64_t *row_ids = ends + n;
        const double *vals = (const double *)(row_ids + n);
        for (size_t iexpr = 0; iexpr < num_exprs; ++iexpr)
            values[iexpr] = vals + iexpr * n;
        const int32_t *chromids = (const int32_t *)(vals + num_exprs * n);
        acc.append_rows(n, chromids, starts, ends, values.data(), row_ids);
    }
}

// Makes column col of df the chrom column of a result: the chromosome id of each row
// (PMDataFrame::val_long) gives its name. A str object per row costs more than the scan: the column
// is a categorical of the chromosomes or, with plain, the column of names a STR column would be.
static void init_chrom_col(PMDataFrame &df, size_t col, bool plain)
{
    const GenomeChromKey &chromkey = g_pmdb->chromkey();
    std::vector<std::string> chrom_names(chromkey.get_num_chroms());
    for (size_t id = 0; id < chrom_names.size(); ++id)
        chrom_names[id] = chromkey.id2chrom(id);
    df.init_col(col, "chrom", PMDataFrame::CAT);
    df.cats(col, chrom_names);
    if (plain)
        df.plain(col);
}

static PMPY build_intervals_df(const std::vector<GInterval> &intervals,
                               const std::vector<uint64_t> &interval_ids)
{
    size_t num_cols = 4;  // chrom, start, end, intervalID
    PMDataFrame df(intervals.size(), num_cols, "intervals");

    init_chrom_col(df, 0, false);
    df.init_col(1, "start", PMDataFrame::LONG);
    df.init_col(2, "end", PMDataFrame::LONG);
    df.init_col(3, "intervalID", PMDataFrame::LONG);

    for (size_t i = 0; i < intervals.size(); ++i) {
        df.val_long(i, 0, intervals[i].chromid);
        df.val_long(i, 1, intervals[i].start);
        df.val_long(i, 2, intervals[i].end);
        if (i < interval_ids.size()) {
            df.val_long(i, 3, interval_ids[i]);
        } else {
            df.val_long(i, 3, (uint64_t)(i + 1));
        }
    }

    return df.construct_py(true);
}

// The intervals where the expression of scanner (prepared, LOGICAL_T) is true, over intervals: runs of
// adjacent true iterator intervals are merged
static std::vector<GInterval> compute_screen(PMTrackExprScanner &scanner, const std::vector<GInterval> &intervals)
{
    std::vector<GInterval> out_intervals;
    if (intervals.empty())
        return out_intervals;

    scanner.start(intervals);

    GInterval prev_interval(-1, -1, -1);
    bool have_prev = false;

    for (; !scanner.isend(); scanner.next()) {
        bool keep = scanner.vbool(0);

        if (keep) {
            const GInterval &cur_interval = scanner.last_interval();

            if (have_prev && prev_interval.chromid == cur_interval.chromid &&
                prev_interval.end == cur_interval.start) {
                prev_interval.end = cur_interval.end;
            } else {
                if (have_prev) {
                    out_intervals.push_back(prev_interval);
                    g_pymisha->verify_max_data_size(out_intervals.size(), "Result");
                    if (PyMisha::is_kid())
                        PyMisha::update_res_data_size(out_intervals.size());
                }
                prev_interval = cur_interval;
                have_prev = true;
            }
        } else {
            if (have_prev) {
                out_intervals.push_back(prev_interval);
                g_pymisha->verify_max_data_size(out_intervals.size(), "Result");
                if (PyMisha::is_kid())
                    PyMisha::update_res_data_size(out_intervals.size());
                have_prev = false;
            }
        }
    }

    if (have_prev) {
        out_intervals.push_back(prev_interval);
    }

    return out_intervals;
}

// Track extraction - main function
// Called from Python as: pm_extract(exprs, intervals, iterator, config[, vtracks[, sink]]): the columns
// of the result, None if it has no rows, or True when the values were written into sink (run_extract_into)
PyObject *pm_extract(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        PyObject *py_exprs = NULL;
        PyObject *py_intervals = NULL;
        PyObject *py_iterator = NULL;
        PyObject *py_config = NULL;
        PyObject *py_vtracks = NULL;
        PyObject *py_sink = NULL;

        if (!PyArg_ParseTuple(args, "OO|OOOO", &py_exprs, &py_intervals, &py_iterator, &py_config, &py_vtracks,
                              &py_sink)) {
            verror("Invalid arguments to pm_extract");
        }

        // Determine iterator policy
        long iterator_policy = 0;  // 0 = auto (use track bin size)
        iterator_policy = parse_iterator_policy(py_iterator, iterator_policy, "pm_extract");

        // Convert expressions to vector of strings
        std::vector<std::string> exprs;
        if (PyUnicode_Check(py_exprs)) {
            exprs.push_back(PyUnicode_AsUTF8(py_exprs));
        } else if (PyList_Check(py_exprs)) {
            Py_ssize_t n = PyList_Size(py_exprs);
            for (Py_ssize_t i = 0; i < n; ++i) {
                PyObject *item = PyList_GetItem(py_exprs, i);
                if (!PyUnicode_Check(item)) {
                    verror("Expression list must contain only strings");
                }
                exprs.push_back(PyUnicode_AsUTF8(item));
            }
        } else {
            verror("Expressions must be a string or list of strings");
        }

        // Column names are the (full) expression strings. Duplicate/colliding
        // names are de-duplicated downstream in _pymisha2df.
        std::vector<std::string> colnames = exprs;

        // Convert intervals
        std::vector<GInterval> intervals;
        convert_py_intervals(py_intervals, intervals);

        if (intervals.empty()) {
            Py_INCREF(Py_None);
            return Py_None;
        }

        vdebug("pm_extract: %lu expressions, %lu intervals, iterator=%ld\n",
               exprs.size(), intervals.size(), iterator_policy);

        PMDirectAccumulator acc;
        PMTrackExprScanner scanner;
        scanner.prepare(exprs, PMTrackExprScanner::REAL_T, iterator_policy, py_vtracks);

        // A kid's scan does not call into Python, so a scan that evaluates an expression in Python runs here
        std::vector<std::vector<SplitInterval>> plan;
        // gextract's rows do not depend on where the scope is split, so a motif scan's kids are
        // sized by bp (plan_kids)
        plan = plan_scan_kids("gextract", scanner, intervals, iterator_policy > 0 ? iterator_policy : 0, iterator_policy,
                              scanner.get_expr_vars().has_motif_vars());

        if (!plan.empty() &&
            PyMisha::prepare4multitasking(plan.size(), 0, extract_kid_row_size(exprs.size()), 0, 1,
                                          known_iterator_intervals(scanner, intervals, iterator_policy))) {
            g_pymisha->set_record_bytes("gextract", extract_row_bytes(exprs.size()));
            run_extract_kids(acc, scanner, exprs.size(), colnames, plan, get_progress_cb(py_config));
        } else {
            PyObject *progress_cb = get_progress_cb(py_config);
            if (progress_cb) {
                scanner.set_progress_callback(progress_cb);
                scanner.report_progress(false);
            }
            // A scan in this process writes into the sink, if one is given, and True is returned;
            // the kids' rows above come back as columns in any case
            if (py_sink && py_sink != Py_None) {
                run_extract_into(scanner, exprs.size(), intervals, py_sink);
                Py_RETURN_TRUE;
            }
            g_pymisha->set_record_bytes("gextract", extract_row_bytes(exprs.size()));
            run_extract_direct(acc, scanner, exprs.size(), colnames, intervals);
        }

        if (acc.size() == 0) {
            Py_INCREF(Py_None);
            return Py_None;
        }

        g_pymisha->verify_max_data_size(acc.size(), "Result", "rows");

        vdebug("pm_extract: collected %lu results\n", acc.size());

        PMPY result_df = acc.finalize(true);
        result_df.to_be_stolen();
        return (PyObject *)result_df;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// Called from Python as: pm_implicit_iterator(exprs[, vtracks]): the iterator gextract's scan
// creates for these expressions with no iterator, raising its errors: a bin size (int), the path
// of a Sparse or Array track whose intervals are iterated (str), or None for the scope intervals
PyObject *pm_implicit_iterator(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);
        PyObject *py_exprs = NULL;
        PyObject *py_vtracks = NULL;
        if (!PyArg_ParseTuple(args, "O|O", &py_exprs, &py_vtracks) || !PyList_Check(py_exprs))
            verror("Invalid arguments to pm_implicit_iterator");
        std::vector<std::string> exprs;
        for (Py_ssize_t i = 0; i < PyList_Size(py_exprs); ++i) {
            PyObject *item = PyList_GetItem(py_exprs, i);
            if (!PyUnicode_Check(item))
                verror("Expression list must contain only strings");
            exprs.push_back(PyUnicode_AsUTF8(item));
        }
        PMTrackExprScanner scanner;
        // the expressions are not evaluated here: the caller evaluates them with its variables
        // (vars=), which the scan does not see
        scanner.set_check_names(false);
        scanner.prepare(exprs, PMTrackExprScanner::REAL_T, 0, py_vtracks == Py_None ? NULL : py_vtracks);
        std::string path;
        int64_t r = scanner.implicit_iterator(path);
        if (r > 0)
            return PyLong_FromLongLong(r);
        if (r == 0)
            return PyUnicode_FromString(path.c_str());
        Py_INCREF(Py_None);
        return Py_None;
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// Called from Python as: pm_iterate(intervals, iterator, config)
PyObject *pm_iterate(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        PyObject *py_intervals = NULL;
        PyObject *py_iterator = NULL;
        PyObject *py_config = NULL;

        if (!PyArg_ParseTuple(args, "O|OO", &py_intervals, &py_iterator, &py_config)) {
            verror("Invalid arguments to pm_iterate");
        }

        std::vector<GInterval> intervals;
        convert_py_intervals(py_intervals, intervals);

        long iterator_policy = -1;  // default: intervals iterator
        iterator_policy = parse_iterator_policy(py_iterator, iterator_policy, "pm_iterate");
        bool interval_relative = get_config_bool(py_config, "interval_relative", false);

        if (iterator_policy == 0) {
            iterator_policy = -1;
        }

        std::unique_ptr<PMTrackExpressionIterator> itr;
        if (iterator_policy > 0) {
            itr = std::make_unique<PMFixedBinIterator>(intervals, iterator_policy, interval_relative);
        } else {
            itr = std::make_unique<PMIntervalsIterator>(intervals);
        }

        itr->begin();

        std::vector<GInterval> out_intervals;
        std::vector<uint64_t> out_interval_ids;

        // measured: 94 bytes at 5M to 17M intervals
        g_pymisha->set_record_bytes("giterator_intervals", 96, "intervals");
        uint64_t est_size = itr->size();
        g_pymisha->verify_memory(est_size);
        if (est_size > 0) {
            out_intervals.reserve(est_size);
            out_interval_ids.reserve(est_size);
        }

        for (; !itr->isend(); itr->next()) {
            out_intervals.push_back(itr->last_interval());
            out_interval_ids.push_back(itr->original_interval_idx());
            g_pymisha->verify_max_data_size(out_intervals.size(), "Result");
            check_interrupt();
        }

        PMPY result_df = build_intervals_df(out_intervals, out_interval_ids);
        result_df.to_be_stolen();
        return (PyObject *)result_df;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// Screen intervals by expression - keep intervals where expression evaluates to True
// Called from Python as: pm_screen(expr, intervals[, iterator, config, vtracks])
PyObject *pm_screen(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        PyObject *py_expr = NULL;
        PyObject *py_intervals = NULL;
        PyObject *py_iterator = NULL;
        PyObject *py_config = NULL;
        PyObject *py_vtracks = NULL;

        if (!PyArg_ParseTuple(args, "OO|OOO", &py_expr, &py_intervals, &py_iterator, &py_config, &py_vtracks)) {
            verror("Invalid arguments to pm_screen");
        }

        // Check that expr is a single string
        if (!PyUnicode_Check(py_expr)) {
            verror("gscreen expression must be a string");
        }
        std::string expr = PyUnicode_AsUTF8(py_expr);

        // Determine iterator policy
        long iterator_policy = 0;  // 0 = auto (use track bin size)
        iterator_policy = parse_iterator_policy(py_iterator, iterator_policy, "pm_screen");

        // Convert intervals
        std::vector<GInterval> intervals;
        convert_py_intervals(py_intervals, intervals);

        // Canonicalise the scope: an overlapping 1D scope must contribute each
        // base once, not once per covering interval. misha unifies here
        // (GenomeTrackScreener.cpp); pymisha did not.
        // Only when these really are the caller's scope. When the iterator is a
        // DataFrame, the Python layer has already intersected it with the scope
        // and passes the resulting BINS here with iterator_policy == -1;
        // canonicalising those would merge adjacent bins into one, which is a
        // different answer from misha's. Verified against R: a two-bin touching
        // iterator must stay two bins whatever the scope looks like.
        if (iterator_policy != -1) {
            intervals_sort(intervals);
            intervals_unify_overlaps(intervals);
        }

        if (intervals.empty()) {
            Py_INCREF(Py_None);
            return Py_None;
        }

        vdebug("pm_screen: expr='%s', %lu intervals, iterator=%ld\n",
               expr.c_str(), intervals.size(), iterator_policy);

        std::vector<GInterval> out_intervals;
        PMTrackExprScanner scanner;
        scanner.prepare({expr}, PMTrackExprScanner::LOGICAL_T, iterator_policy, py_vtracks);

        // R misha splits ranges with an explicit iterator; a kid's scan does not call into Python
        std::vector<std::vector<SplitInterval>> plan;
        plan = plan_scan_kids("gscreen", scanner, intervals, iterator_policy > 0 ? iterator_policy : 0, iterator_policy);
        // measured at 9M to 33M intervals: 104 bytes in one process, 124 in 4, where the shared
        // memory is held while the data frame is made; a str object per row is half of it
        g_pymisha->set_record_bytes("gscreen", plan.empty() ? 106 : 126, "intervals", true, true);

        // a record: start, end, chromid
        if (!plan.empty() && PyMisha::prepare4multitasking(plan.size(), 0, 2 * sizeof(int64_t) + sizeof(int32_t))) {
            fork_kids(plan, get_progress_cb(py_config),
                      [&](int, const std::vector<GInterval> &sub, const std::vector<uint64_t> &) {
                std::vector<GInterval> kid_intervals = compute_screen(scanner, sub);
                const size_t n = kid_intervals.size();
                char *res = (char *)PyMisha::allocate_res(n);
                for (size_t i = 0; i < n; ++i) {
                    memcpy(res + i * sizeof(int64_t), &kid_intervals[i].start, sizeof(int64_t));
                    memcpy(res + (n + i) * sizeof(int64_t), &kid_intervals[i].end, sizeof(int64_t));
                    int32_t chromid = kid_intervals[i].chromid;
                    memcpy(res + 2 * n * sizeof(int64_t) + i * sizeof(int32_t), &chromid, sizeof(int32_t));
                }
            });

            for (size_t kid = 0; kid < plan.size(); ++kid) {
                const size_t n = PyMisha::get_kid_res_size(kid);
                const char *res = (const char *)PyMisha::get_kid_res(kid);
                for (size_t i = 0; i < n; ++i) {
                    int64_t start, end;
                    int32_t chromid;
                    memcpy(&start, res + i * sizeof(int64_t), sizeof(int64_t));
                    memcpy(&end, res + (n + i) * sizeof(int64_t), sizeof(int64_t));
                    memcpy(&chromid, res + 2 * n * sizeof(int64_t) + i * sizeof(int32_t), sizeof(int32_t));
                    // A run of true intervals across the cut between two kids comes back in two parts,
                    // which one process merges
                    if (!i && !out_intervals.empty() && out_intervals.back().chromid == chromid &&
                        out_intervals.back().end == start)
                        out_intervals.back().end = end;
                    else
                        out_intervals.emplace_back(chromid, start, end);
                }
            }
        } else {
            PyObject *progress_cb = get_progress_cb(py_config);
            if (progress_cb) {
                scanner.set_progress_callback(progress_cb);
                scanner.report_progress(false);
            }
            out_intervals = compute_screen(scanner, intervals);
        }

        if (out_intervals.empty()) {
            Py_INCREF(Py_None);
            return Py_None;
        }

        g_pymisha->verify_max_data_size(out_intervals.size(), "Result");

        vdebug("pm_screen: %lu intervals passed filter\n", out_intervals.size());

        // Build result DataFrame
        // Columns: chrom, start, end
        PMDataFrame df(out_intervals.size(), 3, "intervals");
        init_chrom_col(df, 0, true);
        df.init_col(1, "start", PMDataFrame::LONG);
        df.init_col(2, "end", PMDataFrame::LONG);

        // Fill data
        for (size_t i = 0; i < out_intervals.size(); ++i) {
            df.val_long(i, 0, out_intervals[i].chromid);
            df.val_long(i, 1, out_intervals[i].start);
            df.val_long(i, 2, out_intervals[i].end);
        }

        PMPY result = df.construct_py(true);
        result.to_be_stolen();
        return (PyObject *)result;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

struct SummaryStats {
    double num_bins{0};
    double num_non_nan{0};
    double total{0};
    double minval{std::numeric_limits<double>::infinity()};
    double maxval{-std::numeric_limits<double>::infinity()};
    // For the standard deviation (R misha 5.15): sums of (x - shift) and (x - shift)^2,
    // shifted by the first value. Unshifted, sum(x^2) - N*mean^2 cancels catastrophically
    // when the variance is small relative to mean^2.
    double shift{0};
    double shifted_sum{0};
    double shifted_sq_sum{0};

    void update(double v) {
        ++num_bins;
        if (!std::isnan(v)) {
            if (!num_non_nan)
                shift = v;
            ++num_non_nan;
            total += v;
            minval = std::min(minval, v);
            maxval = std::max(maxval, v);
            double d = v - shift;
            shifted_sum += d;
            shifted_sq_sum += d * d;
        }
    }

    double mean() const { return total / num_non_nan; }

    // sum((x - mean)^2). Rounding can leave it slightly negative; NaN (an infinite value) is
    // kept, so the standard deviation is NaN as in R's sd().
    double sq_dev_sum() const {
        double s = shifted_sq_sum - shifted_sum * shifted_sum / num_non_nan;
        return s < 0 ? 0 : s;
    }

    // unbiased standard deviation: sqrt(sum((x-mean)^2) / (N-1))
    double stdev() const { return std::sqrt(sq_dev_sum() / (num_non_nan - 1)); }

    void merge(const SummaryStats &other) {
        if (other.num_non_nan > 0) {
            if (!num_non_nan) {
                shift = other.shift;
                shifted_sum = other.shifted_sum;
                shifted_sq_sum = other.shifted_sq_sum;
            } else {
                // Combine (mean, sum of squared deviations) pairwise (Chan et al.), then store
                // the result relative to this summary's shift
                double n1 = num_non_nan, n2 = other.num_non_nan, n = n1 + n2;
                // mean2 - mean1, without forming the means themselves (they may be large)
                double delta = (other.shift - shift) + (other.shifted_sum / n2 - shifted_sum / n1);
                double sq = sq_dev_sum() + other.sq_dev_sum() + delta * delta * n1 * n2 / n;
                shifted_sum = shifted_sum + other.shifted_sum + n2 * (other.shift - shift);
                shifted_sq_sum = sq + shifted_sum * shifted_sum / n;
            }
            minval = std::min(minval, other.minval);
            maxval = std::max(maxval, other.maxval);
        }
        num_bins += other.num_bins;
        num_non_nan += other.num_non_nan;
        total += other.total;
    }
};

// The summary of the expression of scanner (prepared) over intervals
static SummaryStats compute_summary(PMTrackExprScanner &scanner, const std::vector<GInterval> &intervals)
{
    SummaryStats summary;
    if (intervals.empty())
        return summary;

    scanner.start(intervals);
    for (; !scanner.isend(); scanner.next()) {
        summary.update(scanner.vdouble(0));
    }

    return summary;
}

static const int SUMMARY_COLS = 7;

static void fill_summary_values(const std::vector<SummaryStats> &summaries,
                                std::vector<double> &out)
{
    out.assign(summaries.size() * SUMMARY_COLS, std::numeric_limits<double>::quiet_NaN());
    for (size_t i = 0; i < summaries.size(); ++i) {
        const SummaryStats &s = summaries[i];
        size_t base = i * SUMMARY_COLS;

        double total = s.num_bins;
        double nan = s.num_bins - s.num_non_nan;
        double min_val = std::numeric_limits<double>::quiet_NaN();
        double max_val = std::numeric_limits<double>::quiet_NaN();
        double sum_val = std::numeric_limits<double>::quiet_NaN();
        double mean_val = std::numeric_limits<double>::quiet_NaN();
        double stdev_val = std::numeric_limits<double>::quiet_NaN();

        if (s.num_non_nan > 0) {
            min_val = s.minval;
            max_val = s.maxval;
            sum_val = s.total;
            mean_val = s.mean();
            if (s.num_non_nan > 1) {
                stdev_val = s.stdev();
            }
        }

        out[base] = total;
        out[base + 1] = nan;
        out[base + 2] = min_val;
        out[base + 3] = max_val;
        out[base + 4] = sum_val;
        out[base + 5] = mean_val;
        out[base + 6] = stdev_val;
    }
}

static void compute_interval_summaries(const std::string &expr,
                                       const std::vector<GInterval> &intervals,
                                       long iterator_policy,
                                       std::vector<SummaryStats> &summaries,
                                       PyObject *progress_cb)
{
    summaries.assign(intervals.size(), SummaryStats());
    if (intervals.empty())
        return;

    PMTrackExprScanner scanner;
    std::vector<std::string> exprs = {expr};
    if (progress_cb && !PyMisha::is_kid()) {
        scanner.set_progress_callback(progress_cb);
        scanner.report_progress(false);
    }
    scanner.begin(exprs, PMTrackExprScanner::REAL_T, intervals, iterator_policy);

    for (; !scanner.isend(); scanner.next()) {
        uint64_t interval_id = scanner.last_interval_id();
        if (interval_id > 0 && interval_id <= intervals.size()) {
            summaries[interval_id - 1].update(scanner.vdouble(0));
        }
    }
}

// Summarize expression values over intervals
PyObject *pm_summary(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        PyObject *py_expr = NULL;
        PyObject *py_intervals = NULL;
        PyObject *py_iterator = NULL;
        PyObject *py_config = NULL;
        PyObject *py_vtracks = NULL;

        if (!PyArg_ParseTuple(args, "OO|OOO", &py_expr, &py_intervals, &py_iterator, &py_config, &py_vtracks)) {
            verror("Invalid arguments to pm_summary");
        }

        if (!PyUnicode_Check(py_expr)) {
            verror("gsummary expression must be a string");
        }

        std::string expr = PyUnicode_AsUTF8(py_expr);

        long iterator_policy = 0;
        iterator_policy = parse_iterator_policy(py_iterator, iterator_policy, "pm_summary");

        std::vector<GInterval> intervals;
        convert_py_intervals(py_intervals, intervals);

        // Canonicalise the scope: an overlapping 1D scope must contribute each
        // base once, not once per covering interval. misha unifies here
        // (GenomeTrackSummary.cpp); pymisha did not, so the same call on the same
        // data returned inflated statistics - 40 intervals and sum 2.557778
        // where misha gave 30 and 2.337778.
        // Only when these really are the caller's scope. When the iterator is a
        // DataFrame, the Python layer has already intersected it with the scope
        // and passes the resulting BINS here with iterator_policy == -1;
        // canonicalising those would merge adjacent bins into one, which is a
        // different answer from misha's. Verified against R: a two-bin touching
        // iterator must stay two bins whatever the scope looks like.
        if (iterator_policy != -1) {
            intervals_sort(intervals);
            intervals_unify_overlaps(intervals);
        }

        SummaryStats summary;
        PMTrackExprScanner scanner;
        if (!intervals.empty())
            scanner.prepare({expr}, PMTrackExprScanner::REAL_T, iterator_policy, py_vtracks);

        // R misha splits ranges with an explicit iterator; a kid's scan does not call into Python
        std::vector<std::vector<SplitInterval>> plan;
        if (!intervals.empty())
            plan = plan_scan_kids("gsummary", scanner, intervals, iterator_policy > 0 ? iterator_policy : 0, iterator_policy);

        if (!plan.empty() && PyMisha::prepare4multitasking(plan.size(), sizeof(SummaryStats), 0)) {
            fork_kids(plan, get_progress_cb(py_config),
                      [&](int, const std::vector<GInterval> &sub, const std::vector<uint64_t> &) {
                SummaryStats kid_summary = compute_summary(scanner, sub);
                memcpy(PyMisha::allocate_res(0), &kid_summary, sizeof(kid_summary));
            });
            // merged in kid order, as R misha merges them
            for (size_t kid = 0; kid < plan.size(); ++kid) {
                SummaryStats kid_summary;
                memcpy(&kid_summary, PyMisha::get_kid_res(kid), sizeof(kid_summary));
                summary.merge(kid_summary);
            }
        } else {
            PyObject *progress_cb = get_progress_cb(py_config);
            if (progress_cb) {
                scanner.set_progress_callback(progress_cb);
                scanner.report_progress(false);
            }
            summary = compute_summary(scanner, intervals);
        }

        double total_bins = summary.num_bins;
        double nan_bins = summary.num_bins - summary.num_non_nan;
        double min_val = std::numeric_limits<double>::quiet_NaN();
        double max_val = std::numeric_limits<double>::quiet_NaN();
        double sum_val = std::numeric_limits<double>::quiet_NaN();
        double mean_val = std::numeric_limits<double>::quiet_NaN();
        double stdev_val = std::numeric_limits<double>::quiet_NaN();

        if (summary.num_non_nan > 0) {
            min_val = summary.minval;
            max_val = summary.maxval;
            sum_val = summary.total;
            mean_val = summary.mean();
            if (summary.num_non_nan > 1) {
                stdev_val = summary.stdev();
            }
        }

        PMPY result(PyDict_New(), true);
        auto set_double = [&](const char *key, double val) {
            PMPY py_val(PyFloat_FromDouble(val), true);
            if (!py_val || PyDict_SetItemString(result, key, py_val) < 0)
                verror("Failed to set summary result for key '%s'", key);
        };
        set_double("Total intervals", total_bins);
        set_double("NaN intervals", nan_bins);
        set_double("Min", min_val);
        set_double("Max", max_val);
        set_double("Sum", sum_val);
        set_double("Mean", mean_val);
        set_double("Std dev", stdev_val);

        result.to_be_stolen();
        return (PyObject *)result;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

struct Percentile {
    double percentile{0};
    int64_t index{0};
    bool estimation{false};

    Percentile() {}
    Percentile(double _percentile, int64_t _index) : percentile(_percentile), index(_index) {}
    bool operator<(const Percentile &p) const { return percentile < p.percentile; }
};

static bool calc_quantiles(StreamPercentiler<double> &sp, std::vector<Percentile> &percentiles,
                           std::vector<double> &quantiles)
{
    bool estimated_results = false;

    // Fast path (port of R GenomeTrackQuantiles.cpp): the entire stream fits the
    // reservoir, so sp.samples() holds every non-NaN value with no sub-sampling.
    // Select the needed order statistics with nth_element-on-suffix (O(k*N)) and
    // interpolate, instead of the O(N log N) std::sort that get_percentile runs
    // on first call. Output is identical (same (N-1)*pct linear interpolation,
    // and all results are exact so the monotonicity repair below is a no-op).
    if (sp.stream_size() && sp.stream_size() <= sp.max_rnd_sampling_buf_size()) {
        std::vector<double> &samples = sp.samples_mutable();
        const uint64_t N = samples.size();

        std::vector<uint64_t> targets;
        targets.reserve(percentiles.size() * 2);
        for (const auto &p : percentiles) {
            double pct = std::max(0.0, std::min(1.0, p.percentile));
            double idx = (double)(N - 1) * pct;
            targets.push_back((uint64_t)std::floor(idx));
            targets.push_back((uint64_t)std::ceil(idx));
        }
        std::sort(targets.begin(), targets.end());
        targets.erase(std::unique(targets.begin(), targets.end()), targets.end());

        std::vector<double> values_at_targets(targets.size());
        const size_t log2N = (N <= 2) ? 1 : (size_t)std::ceil(std::log2((double)N));
        const size_t crossover = std::max<size_t>(64, 2 * log2N);

        if (targets.size() <= crossover) {
            // Ascending walk: each nth_element partitions only the unconsumed
            // suffix [prev_end, end); samples[0..prev_end) are already the
            // globally smallest, so samples[r] becomes the global r-th smallest.
            uint64_t prev_end = 0;
            for (size_t t = 0; t < targets.size(); ++t) {
                uint64_t r = targets[t];
                std::nth_element(samples.begin() + prev_end, samples.begin() + r, samples.end());
                values_at_targets[t] = samples[r];
                prev_end = r + 1;
            }
        } else {
            std::sort(samples.begin(), samples.end());
            for (size_t t = 0; t < targets.size(); ++t)
                values_at_targets[t] = samples[targets[t]];
        }

        for (auto &p : percentiles) {
            double pct = std::max(0.0, std::min(1.0, p.percentile));
            double idx = (double)(N - 1) * pct;
            uint64_t i1 = (uint64_t)std::floor(idx);
            uint64_t i2 = (uint64_t)std::ceil(idx);
            double w = idx - (double)i1;
            size_t pos1 = std::lower_bound(targets.begin(), targets.end(), i1) - targets.begin();
            size_t pos2 = std::lower_bound(targets.begin(), targets.end(), i2) - targets.begin();
            quantiles[p.index] = quantile_interpolate(values_at_targets[pos1], values_at_targets[pos2], w);
            p.estimation = false;
        }
        return false;
    }

    if (sp.stream_size()) {
        for (auto &p : percentiles) {
            bool estimated = false;
            quantiles[p.index] = sp.get_percentile(p.percentile, estimated);
            p.estimation = estimated;
            if (estimated) {
                estimated_results = true;
            }
        }

        for (size_t i = 1; i < percentiles.size(); ++i) {
            if (percentiles[i].estimation) {
                double prev = quantiles[percentiles[i - 1].index];
                double &cur = quantiles[percentiles[i].index];
                if (!std::isnan(prev) && (std::isnan(cur) || cur < prev)) {
                    cur = prev;
                }
            }
        }
        for (size_t i = percentiles.size(); i-- > 1;) {
            if (percentiles[i - 1].estimation) {
                double next = quantiles[percentiles[i].index];
                double &cur = quantiles[percentiles[i - 1].index];
                if (!std::isnan(next) && (std::isnan(cur) || cur > next)) {
                    cur = next;
                }
            }
        }
    } else {
        for (auto &p : percentiles) {
            quantiles[p.index] = std::numeric_limits<double>::quiet_NaN();
        }
    }

    return estimated_results;
}

// The values of the expression of scanner (prepared) over intervals, into sp
static void fill_stream_percentiler(PMTrackExprScanner &scanner, const std::vector<GInterval> &intervals,
                                    StreamPercentiler<double> &sp)
{
    if (intervals.empty())
        return;

    scanner.start(intervals);

    for (; !scanner.isend(); scanner.next()) {
        double val = scanner.vdouble(0);
        if (!std::isnan(val))
            sp.add(val, pm::pm_rnd_func);
    }
}

// The warning of quantiles computed from a sample; by_memory: it was the memory limit of the job, not
// CONFIG['max_data_size'], that did not let all the values be held
static void warn_sampled(bool by_memory)
{
    if (PyErr_WarnEx(PyExc_RuntimeWarning,
                     by_memory ? "The memory limit of the job does not hold all the values; quantiles are approximate. "
                                 "Run in a job with more memory for exact ones."
                               : "Data size exceeds the limit; quantiles are approximate. "
                                 "Adjust CONFIG['max_data_size'] to increase the limit.",
                     1) < 0) {
        PyMisha::keep_py_error();   // warnings turned into errors: the call raises the warning
        TGLError("Python error");
    }
}

// The quantiles of the expression of scanner (prepared) over each of intervals
// max_values: the most values of an interval held; more are sampled
static bool compute_interval_quantiles(PMTrackExprScanner &scanner,
                                        const std::vector<GInterval> &intervals,
                                        std::vector<Percentile> &percentiles,
                                        std::vector<double> &quantiles,
                                        uint64_t max_values)
{
    const size_t num_intervals = intervals.size();
    const size_t num_percentiles = percentiles.size();

    quantiles.assign(num_intervals * num_percentiles, std::numeric_limits<double>::quiet_NaN());
    if (intervals.empty())
        return false;

    scanner.start(intervals);

    StreamPercentiler<double> sp(max_values, PyMisha::QUANTILE_EDGE_DATA_SIZE, PyMisha::QUANTILE_EDGE_DATA_SIZE);
    std::vector<double> interval_quantiles(num_percentiles, std::numeric_limits<double>::quiet_NaN());
    uint64_t cur_interval_id = 0;
    bool estimated_any = false;

    for (; !scanner.isend(); scanner.next()) {
        uint64_t interval_id = scanner.last_interval_id();
        if (interval_id == 0 || interval_id > num_intervals) {
            continue;
        }

        if (cur_interval_id == 0) {
            cur_interval_id = interval_id;
            sp.reset();
        } else if (interval_id != cur_interval_id) {
            bool estimated = calc_quantiles(sp, percentiles, interval_quantiles);
            estimated_any = estimated_any || estimated;

            size_t idx = cur_interval_id - 1;
            for (size_t j = 0; j < num_percentiles; ++j) {
                quantiles[idx * num_percentiles + j] = interval_quantiles[j];
            }

            sp.reset();
            cur_interval_id = interval_id;
        }

        double val = scanner.vdouble(0);
        if (!std::isnan(val))
            sp.add(val, pm::pm_rnd_func);
    }

    if (cur_interval_id != 0) {
        bool estimated = calc_quantiles(sp, percentiles, interval_quantiles);
        estimated_any = estimated_any || estimated;

        size_t idx = cur_interval_id - 1;
        for (size_t j = 0; j < num_percentiles; ++j) {
            quantiles[idx * num_percentiles + j] = interval_quantiles[j];
        }
    }

    return estimated_any;
}

// Compute quantiles for expression values over intervals
PyObject *pm_quantiles(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        PyObject *py_expr = NULL;
        PyObject *py_percentiles = NULL;
        PyObject *py_intervals = NULL;
        PyObject *py_iterator = NULL;
        PyObject *py_config = NULL;
        PyObject *py_vtracks = NULL;

        if (!PyArg_ParseTuple(args, "OOO|OOO", &py_expr, &py_percentiles, &py_intervals, &py_iterator, &py_config,
                              &py_vtracks)) {
            verror("Invalid arguments to pm_quantiles");
        }

        if (!PyUnicode_Check(py_expr)) {
            verror("gquantiles expression must be a string");
        }

        std::string expr = PyUnicode_AsUTF8(py_expr);

        long iterator_policy = 0;
        iterator_policy = parse_iterator_policy(py_iterator, iterator_policy, "pm_quantiles");

        PMPY percentiles_seq(PySequence_Fast(py_percentiles, "percentiles must be a sequence"), true);
        if (!percentiles_seq) {
            verror("percentiles must be a sequence of numbers");
        }

        Py_ssize_t n = PySequence_Fast_GET_SIZE((PyObject *)percentiles_seq);
        if (n <= 0) {
            verror("percentiles must contain at least one value");
        }

        std::vector<Percentile> percentiles;
        percentiles.reserve(n);

        PyObject *percentiles_obj = (PyObject *)percentiles_seq;
        PyObject **items = PySequence_Fast_ITEMS(percentiles_obj);
        for (Py_ssize_t i = 0; i < n; ++i) {
            double p = PyFloat_AsDouble(items[i]);
            if (PyErr_Occurred()) {
                PyErr_Clear();
                verror("percentiles must be numeric");
            }
            if (p < 0.0 || p > 1.0) {
                verror("Percentile (%g) is not in [0, 1] range", p);
            }
            percentiles.emplace_back(p, i);
        }

        std::sort(percentiles.begin(), percentiles.end());

        std::vector<GInterval> intervals;
        convert_py_intervals(py_intervals, intervals);

        // Canonicalise the scope: an overlapping 1D scope must contribute each
        // base once, not once per covering interval. misha unifies here
        // (GenomeTrackQuantiles.cpp); pymisha did not, so the same call on the same
        // data returned inflated statistics - 40 intervals and sum 2.557778
        // where misha gave 30 and 2.337778.
        // Only when these really are the caller's scope. When the iterator is a
        // DataFrame, the Python layer has already intersected it with the scope
        // and passes the resulting BINS here with iterator_policy == -1;
        // canonicalising those would merge adjacent bins into one, which is a
        // different answer from misha's. Verified against R: a two-bin touching
        // iterator must stay two bins whatever the scope looks like.
        if (iterator_policy != -1) {
            intervals_sort(intervals);
            intervals_unify_overlaps(intervals);
        }

        std::vector<double> quantiles(n, std::numeric_limits<double>::quiet_NaN());
        PMTrackExprScanner scanner;
        if (!intervals.empty())
            scanner.prepare({expr}, PMTrackExprScanner::REAL_T, iterator_policy, py_vtracks);

        // R misha splits gquantiles' scope by chromosome only; a kid's scan does not call into Python
        std::vector<std::vector<SplitInterval>> plan;
        if (!intervals.empty())
            plan = plan_scan_kids("gquantiles", scanner, intervals, 0, iterator_policy);

        // Under a memory limit, the values the scope can give, where a dense track gives the bins
        // (0: not known), and the values one process and all the kids can hold: 8 bytes each in the
        // process that computes the quantiles (the vector is reserved, so that it does not grow),
        // and 8 in the shared memory. The values that fit in one process only are read in one.
        // Measured: 16 bytes a value with 4 processes.
        const bool budget = g_pymisha->memory_budget() != 0;
        uint64_t most_values = 0;
        uint64_t one_cap = g_pymisha->max_data_size();
        if (budget && !intervals.empty()) {
            std::string path;
            const int64_t policy = iterator_policy ? iterator_policy : scanner.implicit_iterator(path);
            most_values = max_iterator_intervals(intervals, policy);
            one_cap = g_pymisha->max_sample_size(sizeof(double));
            if (!plan.empty() && most_values > g_pymisha->max_sample_size(2 * sizeof(double)) && most_values <= one_cap)
                plan.clear();
        }
        const int num_kids = plan.size();

        // Each kid hands over its values, up to max_data_size of them, so that values are sampled
        // only when all the kids' together exceed max_data_size, as in one process (R misha gives
        // each kid max_data_size / num_kids). Where the values may take more than ram_shm_size(),
        // a kid hands over at most its share of that.
        const uint64_t max_data_size = g_pymisha->max_data_size();
        const uint64_t edge_size = PyMisha::QUANTILE_EDGE_DATA_SIZE;
        uint64_t kid_buf_size = max_data_size;
        uint64_t max_values = 0;
        // A kid's result: the sizes of its stream, sample, lowest and highest values, the lowest and
        // the highest values, and its sample
        const uint64_t header_size = 4 * sizeof(uint64_t) + 2 * edge_size * sizeof(double);
        if (num_kids) {
            max_values = max_iterator_intervals(intervals, iterator_policy);
            uint64_t ram_bytes = PyMisha::ram_shm_size();
            // Under a cgroup's memory limit, which kills the process that exceeds it, the kids'
            // values, their copy in the shared memory and its fixed-size part fit together
            if (g_pymisha->memory_limit()) {
                const uint64_t fixed = num_kids * (header_size + 2 * sizeof(double));
                ram_bytes = ram_bytes > fixed ? (ram_bytes - fixed) / (budget ? 1 : 2) : 0;
                if (budget) {
                    max_values = most_values;
                    ram_bytes = std::min(ram_bytes, g_pymisha->memory_budget() > fixed ?
                                                        (g_pymisha->memory_budget() - fixed) / 2 : 0);
                }
            }
            const uint64_t ram_values = ram_bytes / sizeof(double);
            if (max_values > ram_values)
                kid_buf_size = std::max(std::min(kid_buf_size, ram_values / num_kids), (uint64_t)1);
            if (kid_buf_size < max_values / num_kids)
                max_values = kid_buf_size * num_kids;
        }

        if (num_kids &&
            PyMisha::prepare4multitasking(num_kids, header_size, sizeof(double), max_values + 1, num_kids)) {
            fork_kids(plan, get_progress_cb(py_config),
                      [&](int, const std::vector<GInterval> &sub, const std::vector<uint64_t> &) {
                StreamPercentiler<double> sp(kid_buf_size, edge_size, edge_size);
                if (budget)
                    sp.samples_mutable().reserve(std::min(kid_buf_size, max_iterator_intervals(sub, iterator_policy)));
                fill_stream_percentiler(scanner, sub, sp);
                const uint64_t sizes[4] = {sp.stream_size(), sp.samples().size(), sp.lowest_vals().size(),
                                           sp.highest_vals().size()};
                char *res = (char *)PyMisha::allocate_res(sizes[1]);
                double *vals = (double *)(res + sizeof(sizes));
                memcpy(res, sizes, sizeof(sizes));
                std::copy(sp.lowest_vals().begin(), sp.lowest_vals().end(), vals);
                std::copy(sp.highest_vals().begin(), sp.highest_vals().end(), vals + edge_size);
                std::copy(sp.samples().begin(), sp.samples().end(), vals + 2 * edge_size);
            });

            struct KidValues {
                uint64_t stream_size, num_samples, num_lowest, num_highest;
                double *lowest, *highest, *samples;
            };
            std::vector<KidValues> kids(num_kids);
            uint64_t stream_size = 0;
            uint64_t num_samples = 0;
            double sampling_rate = 1;
            for (int kid = 0; kid < num_kids; ++kid) {
                KidValues &kv = kids[kid];
                char *res = (char *)PyMisha::get_kid_res(kid);
                memcpy(&kv, res, 4 * sizeof(uint64_t));
                kv.lowest = (double *)(res + 4 * sizeof(uint64_t));
                kv.highest = kv.lowest + edge_size;
                kv.samples = kv.highest + edge_size;
                stream_size += kv.stream_size;
                num_samples += kv.num_samples;
                if (kv.stream_size)
                    sampling_rate = std::min(sampling_rate, kv.num_samples / (double)kv.stream_size);
            }
            // more values than one process holds: thinned to as many
            if (stream_size > max_data_size)
                sampling_rate = std::min(sampling_rate, max_data_size / (double)stream_size);

            std::vector<double> samples, lowest_vals, highest_vals;
            if (sampling_rate >= 1) {
                samples.reserve(num_samples);
                for (const KidValues &kv : kids)
                    samples.insert(samples.end(), kv.samples, kv.samples + kv.num_samples);
            } else {
                samples.reserve((uint64_t)(stream_size * sampling_rate * 1.05) + 16);
                for (const KidValues &kv : kids) {
                    if (!kv.stream_size)
                        continue;
                    const double ratio = sampling_rate * kv.stream_size / kv.num_samples;
                    if (ratio >= 1)
                        samples.insert(samples.end(), kv.samples, kv.samples + kv.num_samples);
                    else {
                        for (uint64_t i = 0; i < kv.num_samples; ++i) {
                            if (pm::pm_rnd_func() < ratio)
                                samples.push_back(kv.samples[i]);
                        }
                    }

                    // a kid that did not sample has all its values in its sample
                    if (kv.num_lowest)
                        lowest_vals.insert(lowest_vals.end(), kv.lowest, kv.lowest + kv.num_lowest);
                    else {
                        const uint64_t n = std::min(edge_size, kv.num_samples);
                        if (n < kv.num_samples)
                            std::nth_element(kv.samples, kv.samples + n, kv.samples + kv.num_samples);
                        lowest_vals.insert(lowest_vals.end(), kv.samples, kv.samples + n);
                    }
                    if (kv.num_highest)
                        highest_vals.insert(highest_vals.end(), kv.highest, kv.highest + kv.num_highest);
                    else {
                        const uint64_t n = std::min(edge_size, kv.num_samples);
                        if (n < kv.num_samples)
                            std::nth_element(kv.samples, kv.samples + n, kv.samples + kv.num_samples,
                                             std::greater<double>());
                        highest_vals.insert(highest_vals.end(), kv.samples, kv.samples + n);
                    }
                }
                if (samples.empty())    // max_data_size of a few values
                    samples.push_back(std::find_if(kids.begin(), kids.end(), [](const KidValues &kv) {
                        return kv.num_samples > 0;
                    })->samples[0]);

                // the lowest and the highest values of all the kids'
                if (lowest_vals.size() > edge_size) {
                    std::nth_element(lowest_vals.begin(), lowest_vals.begin() + edge_size, lowest_vals.end());
                    lowest_vals.resize(edge_size);
                }
                if (highest_vals.size() > edge_size) {
                    std::nth_element(highest_vals.begin(), highest_vals.begin() + edge_size, highest_vals.end(),
                                     std::greater<double>());
                    highest_vals.resize(edge_size);
                }
            }

            // When nothing was sampled, calc_quantiles() selects the order statistics it needs,
            // without a sort
            StreamPercentiler<double> sp;
            const bool sampled = sampling_rate < 1;
            sp.init_with_swap(stream_size, samples, lowest_vals, highest_vals, /*do_sort=*/sampled);

            if (calc_quantiles(sp, percentiles, quantiles)) {
                warn_sampled(kid_buf_size < max_data_size);
            }
        } else {
            if (!intervals.empty()) {
                PyObject *progress_cb = get_progress_cb(py_config);
                if (progress_cb) {
                    scanner.set_progress_callback(progress_cb);
                    scanner.report_progress(false);
                }
                StreamPercentiler<double> sp(one_cap, edge_size, edge_size);
                if (budget)
                    sp.samples_mutable().reserve(std::min(one_cap, most_values));
                fill_stream_percentiler(scanner, intervals, sp);

                bool estimated = calc_quantiles(sp, percentiles, quantiles);
                if (estimated) {
                    warn_sampled(one_cap < max_data_size);
                }
            }
        }

        PMPY result(PyList_New(n), true);
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyList_SET_ITEM((PyObject *)result, i, PyFloat_FromDouble(quantiles[i]));
        }

        result.to_be_stolen();
        return (PyObject *)result;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// Summarize expression values per interval (streaming)
PyObject *pm_intervals_summary(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        PyObject *py_expr = NULL;
        PyObject *py_intervals = NULL;
        PyObject *py_iterator = NULL;
        PyObject *py_config = NULL;

        if (!PyArg_ParseTuple(args, "OO|OO", &py_expr, &py_intervals, &py_iterator, &py_config)) {
            verror("Invalid arguments to pm_intervals_summary");
        }

        if (!PyUnicode_Check(py_expr)) {
            verror("gintervals_summary expression must be a string");
        }

        std::string expr = PyUnicode_AsUTF8(py_expr);

        long iterator_policy = 0;
        iterator_policy = parse_iterator_policy(py_iterator, iterator_policy, "pm_intervals_summary");

        std::vector<GInterval> intervals;
        convert_py_intervals(py_intervals, intervals);

        // measured: 319 to 342 bytes an interval at 2M to 9M, of which 56 (the intervals as Python
        // objects) are held when the call starts here
        g_pymisha->set_record_bytes("gintervals_summary", 284, "rows", true, true);
        g_pymisha->verify_max_data_size(intervals.size(), "Result");

        // In one process, as R misha's gintervals.summary
        std::vector<double> values;
        std::vector<SummaryStats> summaries;
        compute_interval_summaries(expr, intervals, iterator_policy, summaries, get_progress_cb(py_config));
        fill_summary_values(summaries, values);

        PMDataFrame df(intervals.size(), 3 + SUMMARY_COLS, "intervals");
        df.init_col(0, "chrom", PMDataFrame::STR);
        df.init_col(1, "start", PMDataFrame::LONG);
        df.init_col(2, "end", PMDataFrame::LONG);
        df.init_col(3, "Total intervals", PMDataFrame::DOUBLE);
        df.init_col(4, "NaN intervals", PMDataFrame::DOUBLE);
        df.init_col(5, "Min", PMDataFrame::DOUBLE);
        df.init_col(6, "Max", PMDataFrame::DOUBLE);
        df.init_col(7, "Sum", PMDataFrame::DOUBLE);
        df.init_col(8, "Mean", PMDataFrame::DOUBLE);
        df.init_col(9, "Std dev", PMDataFrame::DOUBLE);

        const GenomeChromKey &chromkey = g_pmdb->chromkey();
        for (size_t i = 0; i < intervals.size(); ++i) {
            df.val_str(i, 0, chromkey.id2chrom(intervals[i].chromid).c_str());
            df.val_long(i, 1, intervals[i].start);
            df.val_long(i, 2, intervals[i].end);

            size_t base = i * SUMMARY_COLS;
            df.val_double(i, 3, values[base]);
            df.val_double(i, 4, values[base + 1]);
            df.val_double(i, 5, values[base + 2]);
            df.val_double(i, 6, values[base + 3]);
            df.val_double(i, 7, values[base + 4]);
            df.val_double(i, 8, values[base + 5]);
            df.val_double(i, 9, values[base + 6]);
        }

        PMPY result = df.construct_py(true);
        result.to_be_stolen();
        return (PyObject *)result;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// Shortest decimal string that round-trips `v`, so nearby percentiles don't
// collapse to the same column name the way a fixed "%g" (6 sig digits) would
// (e.g. 0.123456789 and 0.1234567891 both -> "0.123457"). PMDataFrame::init_col
// dedups any genuine duplicates by appending '_'.
static std::string format_percentile(double v)
{
    char buf[64];
    for (int prec = 1; prec <= 17; ++prec) {
        std::snprintf(buf, sizeof(buf), "%.*g", prec, v);
        if (std::strtod(buf, nullptr) == v)
            return buf;
    }
    return buf;
}

// Compute quantiles per interval (streaming)
PyObject *pm_intervals_quantiles(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        PyObject *py_expr = NULL;
        PyObject *py_percentiles = NULL;
        PyObject *py_intervals = NULL;
        PyObject *py_iterator = NULL;
        PyObject *py_config = NULL;

        if (!PyArg_ParseTuple(args, "OOO|OO", &py_expr, &py_percentiles, &py_intervals, &py_iterator, &py_config)) {
            verror("Invalid arguments to pm_intervals_quantiles");
        }

        if (!PyUnicode_Check(py_expr)) {
            verror("gintervals_quantiles expression must be a string");
        }

        std::string expr = PyUnicode_AsUTF8(py_expr);

        long iterator_policy = 0;
        iterator_policy = parse_iterator_policy(py_iterator, iterator_policy, "pm_intervals_quantiles");

        PMPY percentiles_seq(PySequence_Fast(py_percentiles, "percentiles must be a sequence"), true);
        if (!percentiles_seq) {
            verror("percentiles must be a sequence of numbers");
        }

        Py_ssize_t n = PySequence_Fast_GET_SIZE((PyObject *)percentiles_seq);
        if (n <= 0) {
            verror("percentiles must contain at least one value");
        }

        std::vector<double> pct_values(n);
        std::vector<Percentile> percentiles;
        percentiles.reserve(n);

        PyObject *percentiles_obj = (PyObject *)percentiles_seq;
        PyObject **items = PySequence_Fast_ITEMS(percentiles_obj);
        for (Py_ssize_t i = 0; i < n; ++i) {
            double p = PyFloat_AsDouble(items[i]);
            if (PyErr_Occurred()) {
                PyErr_Clear();
                verror("percentiles must be numeric");
            }
            if (p < 0.0 || p > 1.0) {
                verror("Percentile (%g) is not in [0, 1] range", p);
            }
            pct_values[i] = p;
            percentiles.emplace_back(p, i);
        }

        std::sort(percentiles.begin(), percentiles.end());

        std::vector<GInterval> intervals;
        convert_py_intervals(py_intervals, intervals);

        // measured for 3 percentiles: 224 to 254 bytes an interval in one process at 2M to 9M, 260 to
        // 280 in 4, of which 56 are held when the call starts here
        g_pymisha->set_record_bytes("gintervals_quantiles", 128 + 32 * n, "rows", true, true);
        g_pymisha->verify_max_data_size(intervals.size(), "Result");

        std::vector<double> quantiles;
        bool estimated_any = false;
        PMTrackExprScanner scanner;
        if (!intervals.empty())
            scanner.prepare({expr}, PMTrackExprScanner::REAL_T, iterator_policy);

        // R misha splits the scope by chromosome; a kid's scan does not call into Python
        std::vector<std::vector<SplitInterval>> plan;
        if (!intervals.empty())
            plan = plan_scan_kids("gintervals_quantiles", scanner, intervals, 0, iterator_policy);

        // a kid's result: whether a quantile is estimated, then the quantiles of its intervals
        if (!plan.empty() && PyMisha::prepare4multitasking(plan.size(), sizeof(uint64_t), n * sizeof(double))) {
            fork_kids(plan, get_progress_cb(py_config),
                      [&](int, const std::vector<GInterval> &sub, const std::vector<uint64_t> &) {
                std::vector<double> kid_quantiles;
                uint64_t estimated = compute_interval_quantiles(scanner, sub, percentiles, kid_quantiles,
                                                                g_pymisha->max_sample_size(16, plan.size()));
                char *res = (char *)PyMisha::allocate_res(sub.size());
                memcpy(res, &estimated, sizeof(estimated));
                if (!kid_quantiles.empty())
                    memcpy(res + sizeof(estimated), kid_quantiles.data(), kid_quantiles.size() * sizeof(double));
            });

            quantiles.assign(intervals.size() * static_cast<size_t>(n), std::numeric_limits<double>::quiet_NaN());
            for (size_t kid = 0; kid < plan.size(); ++kid) {
                const char *res = (const char *)PyMisha::get_kid_res(kid);
                uint64_t estimated;
                memcpy(&estimated, res, sizeof(estimated));
                estimated_any |= estimated != 0;
                for (size_t i = 0; i < plan[kid].size(); ++i)
                    memcpy(&quantiles[plan[kid][i].original_idx * n], res + sizeof(estimated) + i * n * sizeof(double),
                           n * sizeof(double));
            }
        } else if (!intervals.empty()) {
            PyObject *progress_cb = get_progress_cb(py_config);
            if (progress_cb) {
                scanner.set_progress_callback(progress_cb);
                scanner.report_progress(false);
            }
            // 16 bytes a value: 8, and as much again when the vector of the values grows
            estimated_any = compute_interval_quantiles(scanner, intervals, percentiles, quantiles,
                                                       g_pymisha->max_sample_size(16));
        }

        if (estimated_any) {
            warn_sampled(g_pymisha->max_sample_size(16, std::max<size_t>(plan.size(), 1)) < g_pymisha->max_data_size());
        }

        PMDataFrame df(intervals.size(), 3 + n, "intervals");
        df.init_col(0, "chrom", PMDataFrame::STR);
        df.init_col(1, "start", PMDataFrame::LONG);
        df.init_col(2, "end", PMDataFrame::LONG);

        std::vector<std::string> colnames;
        colnames.reserve(n);
        for (Py_ssize_t i = 0; i < n; ++i) {
            colnames.emplace_back(format_percentile(pct_values[i]));
            df.init_col(3 + i, colnames.back().c_str(), PMDataFrame::DOUBLE);
        }

        const GenomeChromKey &chromkey = g_pmdb->chromkey();
        for (size_t i = 0; i < intervals.size(); ++i) {
            df.val_str(i, 0, chromkey.id2chrom(intervals[i].chromid).c_str());
            df.val_long(i, 1, intervals[i].start);
            df.val_long(i, 2, intervals[i].end);

            size_t base = i * static_cast<size_t>(n);
            for (Py_ssize_t j = 0; j < n; ++j) {
                df.val_double(i, 3 + j, quantiles[base + static_cast<size_t>(j)]);
            }
        }

        PMPY result = df.construct_py(true);
        result.to_be_stolen();
        return (PyObject *)result;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// Get track names
PyObject *pm_track_names(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        if (!g_pmdb || !g_pmdb->is_initialized()) {
            verror("Database not initialized. Call gdb_init() first.");
        }

        std::vector<std::string> tracks = g_pmdb->track_names();

        PMPY result(PyList_New(tracks.size()), true);
        for (size_t i = 0; i < tracks.size(); ++i) {
            PyList_SET_ITEM((PyObject *)result, i, PyUnicode_FromString(tracks[i].c_str()));
        }

        result.to_be_stolen();
        return (PyObject *)result;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// Get interval-set names (cached alongside the track scan).
PyObject *pm_interv_names(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        if (!g_pmdb || !g_pmdb->is_initialized()) {
            verror("Database not initialized. Call gdb_init() first.");
        }

        std::vector<std::string> names = g_pmdb->interv_names();

        PMPY result(PyList_New(names.size()), true);
        for (size_t i = 0; i < names.size(); ++i) {
            PyList_SET_ITEM((PyObject *)result, i, PyUnicode_FromString(names[i].c_str()));
        }

        result.to_be_stolen();
        return (PyObject *)result;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// Incrementally register an interval-set name in the PMDb cache.
PyObject *pm_interv_register(PyObject *self, PyObject *args)
{
    try {
        const char *name = nullptr;
        if (!PyArg_ParseTuple(args, "s", &name)) {
            verror("Invalid arguments to pm_interv_register");
        }
        if (!g_pmdb || !g_pmdb->is_initialized()) {
            verror("Database not initialized. Call gdb_init() first.");
        }
        g_pmdb->register_interv(name);
        Py_RETURN_NONE;
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    }
}

// Incrementally remove an interval-set name from the PMDb cache.
PyObject *pm_interv_unregister(PyObject *self, PyObject *args)
{
    try {
        const char *name = nullptr;
        if (!PyArg_ParseTuple(args, "s", &name)) {
            verror("Invalid arguments to pm_interv_unregister");
        }
        if (!g_pmdb || !g_pmdb->is_initialized()) {
            verror("Database not initialized. Call gdb_init() first.");
        }
        g_pmdb->unregister_interv(name);
        Py_RETURN_NONE;
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    }
}

// List or drop the given track names as a rescan would, without rescanning the others
// (PMDb::refresh_track). pm_tracks_refresh(names) -> list of bool, whether each name is listed.
PyObject *pm_tracks_refresh(PyObject *self, PyObject *args)
{
    try {
        PyObject *py_names = nullptr;
        if (!PyArg_ParseTuple(args, "O", &py_names)) {
            verror("Invalid arguments to pm_tracks_refresh");
        }
        if (!g_pmdb || !g_pmdb->is_initialized()) {
            verror("Database not initialized. Call gdb_init() first.");
        }
        PMPY seq(PySequence_Fast(py_names, "names must be a sequence of strings"), true);
        if (!seq) {
            verror("names must be a sequence of strings");
        }
        Py_ssize_t n = PySequence_Fast_GET_SIZE((PyObject *)seq);
        PyObject **items = PySequence_Fast_ITEMS((PyObject *)seq);
        PMPY result(PyList_New(n), true);
        for (Py_ssize_t i = 0; i < n; ++i) {
            if (!PyUnicode_Check(items[i])) {
                verror("names must be a sequence of strings");
            }
            bool listed = g_pmdb->refresh_track(PyUnicode_AsUTF8(items[i]));
            PyList_SET_ITEM((PyObject *)result, i, PyBool_FromLong(listed));
        }
        result.to_be_stolen();
        return (PyObject *)result;
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// The sentence an error about the given names, which are not tracks of this session, ends with
// when some of them are tracks on disk that the session does not list (PMDb::unlisted_hint); ""
// otherwise. pm_unlisted_hint(names) -> str. Only looks; lists nothing.
PyObject *pm_unlisted_hint(PyObject *self, PyObject *args)
{
    try {
        PyObject *py_names = nullptr;
        if (!PyArg_ParseTuple(args, "O", &py_names)) {
            verror("Invalid arguments to pm_unlisted_hint");
        }
        PMPY seq(PySequence_Fast(py_names, "names must be a sequence of strings"), true);
        if (!seq) {
            verror("names must be a sequence of strings");
        }
        Py_ssize_t n = PySequence_Fast_GET_SIZE((PyObject *)seq);
        PyObject **items = PySequence_Fast_ITEMS((PyObject *)seq);
        std::vector<std::string> names;
        for (Py_ssize_t i = 0; i < n; ++i) {
            const char *name = PyUnicode_Check(items[i]) ? PyUnicode_AsUTF8(items[i]) : nullptr;
            if (!name) {
                PyErr_Clear();
                verror("names must be a sequence of strings");
            }
            names.push_back(name);
        }
        const std::string hint = g_pmdb ? g_pmdb->unlisted_hint(names) : std::string();
        return PyUnicode_FromString(hint.c_str());
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// Get track information. pm_track_info(track, validate=False); with validate, the index of an
// indexed track is loaded from its file first, as R's gtrack.info(validate = TRUE).
PyObject *pm_track_info(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        const char *track_name = NULL;
        int validate = 0;
        // brief: the type, dimensions, format and bin size only, without the size of the files (a
        // stat of each) and the path of the attributes
        int brief = 0;
        if (!PyArg_ParseTuple(args, "s|pp", &track_name, &validate, &brief)) {
            verror("Invalid arguments to pm_track_info");
        }

        if (!g_pmdb || !g_pmdb->is_initialized()) {
            verror("Database not initialized. Call gdb_init() first.");
        }

        // Check track exists
        if (!g_pmdb->track_exists(track_name)) {
            verror("%s", with_unlisted_hint(std::string("Track '") + track_name + "' does not exist", {track_name}).c_str());
        }

        std::string track_path = g_pmdb->track_path(track_name);
        const GenomeChromKey &chromkey = g_pmdb->chromkey();

        if (validate) {
            // A fresh load checks the header, the entries and their checksum. R loads every
            // track.idx as a 1D index, which fails on a 2D track's; that one is loaded as a 2D index.
            std::string idx_path = track_path + "/track.idx";
            struct stat idx_st;
            if (stat(idx_path.c_str(), &idx_st) == 0) {
                char magic[8];
                FILE *fp = fopen(idx_path.c_str(), "rb");
                bool is_2d = fp && fread(magic, 1, sizeof(magic), fp) == sizeof(magic) && !memcmp(magic, "MISHT2D", 8);
                if (fp)
                    fclose(fp);
                bool loaded = is_2d ? TrackIndex2D().load(idx_path) : TrackIndex().load(idx_path);
                if (!loaded)
                    verror("Track index file exists but could not be loaded: %s", idx_path.c_str());
            }
        }

        // Get track type
        // the type kept with the listing of the directory, so that a call which asks again about
        // a track does not open one of its files to read it
        const GenomeTrack::ChromFiles &files = g_pmdb->chrom_files(track_path);
        GenomeTrack::Type track_type = g_pmdb->track_type(track_path);

        // Map type to user-friendly name
        const char *type_name;
        switch (track_type) {
            case GenomeTrack::FIXED_BIN: type_name = "dense"; break;
            case GenomeTrack::SPARSE:    type_name = "sparse"; break;
            case GenomeTrack::ARRAYS:    type_name = "array"; break;
            case GenomeTrack::RECTS:     type_name = "rectangles"; break;
            case GenomeTrack::POINTS:    type_name = "points"; break;
            case GenomeTrack::COMPUTED:  type_name = "computed"; break;
            default:                     type_name = GenomeTrack::TYPE_NAMES[track_type]; break;
        }

        // Create result dictionary
        PMPY result(PyDict_New(), true);

        // type
        PMPY py_type(PyUnicode_FromString(type_name), true);
        PyDict_SetItemString(result, "type", py_type);

        // dimensions
        int dimensions = GenomeTrack::is_1d(track_type) ? 1 : 2;
        PMPY py_dims(PyLong_FromLong(dimensions), true);
        PyDict_SetItemString(result, "dimensions", py_dims);

        // Calculate size in bytes and format
        uint64_t total_size = 0;
        struct stat st;
        std::string idx_path = track_path + "/track.idx";
        std::string dat_path = track_path + "/track.dat";
        bool is_indexed = (stat(idx_path.c_str(), &st) == 0);

        if (is_indexed) {
            if (!brief && stat(idx_path.c_str(), &st) == 0) {
                total_size += st.st_size;
            }
            if (!brief && stat(dat_path.c_str(), &st) == 0) {
                total_size += st.st_size;
            }
        } else {
            // For per-chromosome tracks, sum the per-chromosome files that are not symlinks (R's
            // gtrackinfo). The files read are checked as the readers check them (a conflict, a
            // symlink to a file that cannot be reached); a symlink that cannot be reached and is
            // not read is passed over, and any other file that cannot be stat'ed stops (gtrack_copy
            // relies on that before it sets an existing destination aside). Brief: the conflict
            // only.
            if (GenomeTrack::is_1d(track_type))
                files.chromids();
            else
                files.chrom_pairs();
            // (the files are looked at by several threads, and the first that cannot be is reported)
            const std::vector<GenomeTrack::ChromFiles::File> &listed = files.files();
            const size_t num_files = brief ? 0 : listed.size();
            std::vector<int64_t> sizes(num_files);
            std::vector<int> errors(num_files, 0);
            for_each_on_io_threads(num_files, 64, [&](size_t i) {
                struct stat file_st;
                if (stat((track_path + "/" + listed[i].name).c_str(), &file_st))
                    errors[i] = errno;
                else
                    sizes[i] = file_st.st_size;
            });
            for (size_t i = 0; i < num_files; ++i) {
                if (errors[i]) {
                    if (listed[i].link)
                        continue;
                    verror("Cannot stat %s: %s", (track_path + "/" + listed[i].name).c_str(), strerror(errors[i]));
                }
                if (!listed[i].link)
                    total_size += sizes[i];
            }
        }

        if (!brief) {
            PMPY py_size(PyLong_FromUnsignedLongLong(total_size), true);
            PyDict_SetItemString(result, "size_in_bytes", py_size);
        }

        PMPY py_format(PyUnicode_FromString(is_indexed ? "indexed" : "per-chromosome"), true);
        PyDict_SetItemString(result, "format", py_format);

        // For dense tracks, get bin size (invariant across chromosomes).
        if (track_type == GenomeTrack::FIXED_BIN) {
            for (uint64_t chromid = 0; chromid < chromkey.get_num_chroms(); ++chromid) {
                // A per-chrom track may have no file for a chromosome (a legitimately
                // empty leading scaffold, or a partial track): skip to the first chrom
                // that has one. Indexed tracks have no per-chrom files and read bin_size
                // from track.dat via the index inside init_read (which back-fills an empty
                // leading chrom), so probe the first chrom directly.
                if (!is_indexed && !files.exists(chromid))
                    continue;
                std::string full_path = files.path(chromid);
                GenomeTrackFixedBin track;
                track.init_read(full_path.c_str(), chromid);
                int64_t bin_size = track.get_bin_size();
                PMPY py_binsize(PyLong_FromLongLong(bin_size), true);
                PyDict_SetItemString(result, "bin_size", py_binsize);
                break;
            }
        }

        // Load attributes from YAML if available
        std::string yaml_path = track_path + "/.attributes.yaml";
        struct stat yaml_stat;
        if (!brief && stat(yaml_path.c_str(), &yaml_stat) == 0) {
            // We'll add YAML parsing later or load via Python
            // For now, just store the path
            PMPY py_attrs_path(PyUnicode_FromString(yaml_path.c_str()), true);
            PyDict_SetItemString(result, "attributes_path", py_attrs_path);
        }

        result.to_be_stolen();
        return (PyObject *)result;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// Get track path on disk
// The dimensions of a track as pm_track_info gives them (1 or 2; a 2D indexed track by the header
// of its track.idx), without the rest of its information; -1 if that header cannot be read.
PyObject *pm_track_dimensions(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        const char *track_name = NULL;
        if (!PyArg_ParseTuple(args, "s", &track_name))
            verror("Invalid arguments to pm_track_dimensions");
        if (!g_pmdb || !g_pmdb->is_initialized())
            verror("Database not initialized. Call gdb_init() first.");
        if (!g_pmdb->track_exists(track_name))
            verror("%s", with_unlisted_hint(std::string("Track '") + track_name + "' does not exist", {track_name}).c_str());

        std::string track_path = g_pmdb->track_path(track_name);
        long dims = GenomeTrack::is_1d(GenomeTrack::get_type(g_pmdb->chrom_files(track_path), false)) ? 1 : 2;
        std::string idx_path = track_path + "/track.idx";
        struct stat st;
        if (stat(idx_path.c_str(), &st) == 0) {
            // the magic, version and type of a 2D header (pm_track_info's caller reads the type too)
            char header[16];
            FILE *fp = fopen(idx_path.c_str(), "rb");
            size_t got = fp ? fread(header, 1, sizeof(header), fp) : 0;
            if (fp)
                fclose(fp);
            if (!fp || (got >= 8 && !memcmp(header, "MISHT2D", 8)))
                dims = got == sizeof(header) ? 2 : -1;
        }
        return PyLong_FromLong(dims);
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

PyObject *pm_track_path(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        const char *track_name = NULL;
        if (!PyArg_ParseTuple(args, "s", &track_name)) {
            verror("Invalid arguments to pm_track_path");
        }

        if (!g_pmdb || !g_pmdb->is_initialized()) {
            verror("Database not initialized. Call gdb_init() first.");
        }

        // Check track exists
        if (!g_pmdb->track_exists(track_name)) {
            // Return None for non-existent tracks
            Py_RETURN_NONE;
        }

        std::string track_path = g_pmdb->track_path(track_name);

        PMPY result(PyUnicode_FromString(track_path.c_str()), true);
        result.to_be_stolen();
        return (PyObject *)result;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// Get all genome intervals. Delegates to PMDb's cache of the chrom name/size
// vectors (E.1.2 - R 5.6.30 ce788e75): on million-contig databases the
// per-call rebuild of these strings is the dominant cost. We still construct
// a fresh PMDataFrame each call (so callers cannot mutate the cached state).
PyObject *pm_intervals_all(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        if (!g_pmdb || !g_pmdb->is_initialized()) {
            verror("Database not initialized. Call gdb_init() first.");
        }

        return g_pmdb->get_intervals_all_py();

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// pm_rng_stream(on): with on, the following calls continue one random stream (the first draw seeds
// it from numpy's generator, as a call does) until pm_rng_stream(False), which also leaves the next
// call to seed afresh.
PyObject *pm_rng_stream(PyObject *self, PyObject *args)
{
    int on = 0;
    if (!PyArg_ParseTuple(args, "p", &on))
        return NULL;
    pm::g_rng_stream = on != 0;
    pm::g_rng_loaded = false;
    Py_RETURN_NONE;
}

// Set random seed
PyObject *pm_seed(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(false);

        long seed = 0;
        if (!PyArg_ParseTuple(args, "l", &seed))
            verror("Invalid seed value");

        // The draws follow numpy's global generator (pm::rng_load): seed it
        PMPY random(PyImport_ImportModule("numpy.random"), true);
        PMPY res(random ? PyObject_CallMethod(random, "seed", "k", (unsigned long)((unsigned long long)seed & 0xFFFFFFFFULL)) : NULL, true);
        if (!res) {
            PyErr_Clear();
            verror("Failed to seed numpy's random generator");
        }
        srand48(seed);
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }

    Py_INCREF(Py_None);
    return Py_None;
}


// Test DataFrame conversion
PyObject *pm_test_df(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(false);

        // Create a simple test DataFrame
        PMDataFrame df(3, 2, "test");
        df.init_col(0, "name", PMDataFrame::STR);
        df.init_col(1, "value", PMDataFrame::DOUBLE);

        df.val_str(0, 0, "a");
        df.val_str(1, 0, "b");
        df.val_str(2, 0, "c");

        df.val_double(0, 1, 1.0);
        df.val_double(1, 1, 2.0);
        df.val_double(2, 1, 3.0);

        PMPY result = df.construct_py(false);
        result.to_be_stolen();
        return (PyObject *)result;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// Read DataFrame from internal format
PyObject *pm_read_df(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(false);

        PyObject *py_df = NULL;
        const char *df_name = "df";

        if (!PyArg_ParseTuple(args, "O|s", &py_df, &df_name)) {
            verror("Invalid arguments to __read_df");
        }

        PMPY df_arg(py_df, false);
        PMDataFrame df(df_arg, df_name);

        vdebug("Read DataFrame '%s' with %zu rows and %zu columns\n",
               df_name, df.num_rows(), df.num_cols());

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }

    Py_INCREF(Py_None);
    return Py_None;
}

// Helper to convert Python intervals with strand support
static void convert_py_intervals_with_strand(PyObject *py_intervals,
                                              std::vector<GInterval> &intervals) {
    PMPY py_chrom;
    PMPY py_start;
    PMPY py_end;
    PMPY py_strand;

    // Check if it's the internal list format from _df2pymisha
    if (PyList_Check(py_intervals) && PyList_Size(py_intervals) >= 2) {
        PyObject *colnames = PyList_GetItem(py_intervals, 0);
        if (colnames && PyArray_Check(colnames)) {
            Py_ssize_t num_cols = PyArray_SIZE((PyArrayObject *)colnames);
            int chrom_idx = -1, start_idx = -1, end_idx = -1, strand_idx = -1;

            for (Py_ssize_t i = 0; i < num_cols; ++i) {
                PyObject *name = PyArray_GETITEM((PyArrayObject *)colnames,
                    (const char *)PyArray_GETPTR1((PyArrayObject *)colnames, i));
                if (name && PyUnicode_Check(name)) {
                    const char *name_str = py_column_name(name);
                    if (strcmp(name_str, "chrom") == 0) chrom_idx = i;
                    else if (strcmp(name_str, "start") == 0) start_idx = i;
                    else if (strcmp(name_str, "end") == 0) end_idx = i;
                    else if (strcmp(name_str, "strand") == 0) strand_idx = i;
                }
                Py_XDECREF(name);
            }

            if (chrom_idx >= 0 && start_idx >= 0 && end_idx >= 0) {
                py_chrom.assign(PyList_GetItem(py_intervals, chrom_idx + 1), false);
                py_start.assign(PyList_GetItem(py_intervals, start_idx + 1), false);
                py_end.assign(PyList_GetItem(py_intervals, end_idx + 1), false);
                if (strand_idx >= 0) {
                    py_strand.assign(PyList_GetItem(py_intervals, strand_idx + 1), false);
                }
            }
        }
    }

    // Fallback: try DataFrame-like attribute access
    if (!py_chrom || !py_start || !py_end) {
        PyErr_Clear();
        py_chrom.assign(PyObject_GetAttrString(py_intervals, "chrom"), true);
        py_start.assign(PyObject_GetAttrString(py_intervals, "start"), true);
        py_end.assign(PyObject_GetAttrString(py_intervals, "end"), true);
        PyErr_Clear();  // strand may not exist
        py_strand.assign(PyObject_GetAttrString(py_intervals, "strand"), true);
    }

    if (!py_chrom || !py_start || !py_end) {
        PyErr_Clear();
        TGLError("Invalid format of intervals argument: intervals must have 'chrom', 'start', and 'end' columns");
    }

    normalize_interval_columns(py_chrom, py_start, py_end);
    check_strand_column(py_strand);

    Py_ssize_t len = PyObject_Length(py_chrom);
    if (len < 0) {
        PyErr_Clear();
        TGLError("Cannot determine length of intervals");
    }

    intervals.clear();
    intervals.reserve(len);

    const GenomeChromKey &chromkey = g_pmdb->chromkey();

    // The usual columns are read from their buffers: chromosome names as an array of objects,
    // int64 coordinates (normalize_interval_columns), and no strand or a numeric one, which
    // check_strand_column has found to hold only -1, 0 and 1. Anything else is read an item at a
    // time below.
    {
        auto is_carray = [len](PyObject *obj, bool (*type_ok)(int)) {
            if (!obj || !PyArray_Check(obj))
                return false;
            PyArrayObject *arr = (PyArrayObject *)obj;
            return PyArray_NDIM(arr) == 1 && PyArray_SIZE(arr) == len && type_ok(PyArray_TYPE(arr)) &&
                   PyArray_ISCARRAY_RO(arr);
        };
        PMPY strand_double;
        bool fast = is_carray(py_chrom, [](int t) { return t == NPY_OBJECT; }) &&
                    is_carray(py_start, [](int t) { return t == NPY_INT64; }) &&
                    is_carray(py_end, [](int t) { return t == NPY_INT64; });
        if (fast && py_strand) {
            fast = is_carray(py_strand, [](int t) { return PyTypeNum_ISFLOAT(t) || PyTypeNum_ISINTEGER(t); });
            if (fast) {
                strand_double.assign(PyArray_FROM_OTF(py_strand, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST), true);
                if (!strand_double) {
                    PyErr_Clear();
                    fast = false;
                }
            }
        }
        if (fast) {
            PyObject **chrom_data = (PyObject **)PyArray_DATA((PyArrayObject *)(PyObject *)py_chrom);
            const int64_t *start_data = (const int64_t *)PyArray_DATA((PyArrayObject *)(PyObject *)py_start);
            const int64_t *end_data = (const int64_t *)PyArray_DATA((PyArrayObject *)(PyObject *)py_end);
            const double *strand_data = strand_double ? (const double *)PyArray_DATA((PyArrayObject *)(PyObject *)strand_double) : NULL;
            // the chromosome of the row before, by object and, for a str, by name
            PyObject *last_obj = NULL;
            int last_id = -1;

            for (Py_ssize_t i = 0; i < len; ++i) {
                PyObject *obj = chrom_data[i] ? chrom_data[i] : Py_None;
                int chromid;
                if (obj == last_obj)
                    chromid = last_id;
                else {
                    if (last_obj && PyUnicode_CheckExact(obj) && PyUnicode_CheckExact(last_obj) &&
                        PyUnicode_GET_LENGTH(obj) == PyUnicode_GET_LENGTH(last_obj) && PyUnicode_Compare(obj, last_obj) == 0)
                        chromid = last_id;
                    else
                        chromid = resolve_chrom_id(obj, chromkey, i);
                    last_obj = obj;
                    last_id = chromid;
                }

                const int64_t start = start_data[i], end = end_data[i];
                if (start < 0 || start >= end || (uint64_t)end > chromkey.get_chrom_size(chromid))
                    verify_interval_coords(chromkey, chromid, start, end);

                GInterval interval(chromid, start, end);
                interval.strand = !strand_data ? 0 : strand_data[i] == 1 ? 1 : strand_data[i] == -1 ? -1 : 0;
                intervals.push_back(interval);
            }
            return;
        }
    }

    for (Py_ssize_t i = 0; i < len; ++i) {
        PMPY chrom_val(PySequence_GetItem(py_chrom, i), true);
        PMPY start_val(PySequence_GetItem(py_start, i), true);
        PMPY end_val(PySequence_GetItem(py_end, i), true);

        if (!chrom_val || !start_val || !end_val) {
            PyErr_Clear();
            TGLError("Failed to get interval values at index %ld", (long)i);
        }

        int chromid = resolve_chrom_id(chrom_val, chromkey, i);

        int64_t start = PyLong_AsLongLong(start_val);
        int64_t end = PyLong_AsLongLong(end_val);

        // a missing (None) or non-integer coordinate, as R says of NA
        if (PyErr_Occurred()) {
            PyErr_Clear();
            TGLError("Invalid format of interval at index %ld", (long)i + 1);
        }

        // Get strand if available
        char strand = 0;  // 0 = no strand, 1 = forward, -1 = reverse
        if (py_strand) {
            PMPY strand_val(PySequence_GetItem(py_strand, i), true);
            if (strand_val && !PyErr_Occurred()) {
                if (PyNumber_Check(strand_val)) {
                    PMPY py_long(PyNumber_Long(strand_val), true);
                    if (py_long) {
                        long s = PyLong_AsLong(py_long);
                        if (s == -1 || s == 1) strand = (char)s;
                    }
                } else if (PyUnicode_Check(strand_val)) {
                    // R's GInterval::str2strand: "+", "-", ".", "*" or "", anything else is an error
                    const char *cs = PyUnicode_AsUTF8(strand_val);
                    const std::string s = cs ? cs : "";
                    if (s == "+") strand = 1;
                    else if (s == "-") strand = -1;
                    else if (!s.empty() && s != "." && s != "*")
                        TGLError("Bad strand value \"%s\" (expected \"+\", \"-\", \".\", \"*\" or \"\")", s.c_str());
                }
            }
            PyErr_Clear();
        }

        if (start < 0 || start >= end ||
            (uint64_t)end > chromkey.get_chrom_size(chromid))
            verify_interval_coords(chromkey, chromid, start, end);

        GInterval interval(chromid, start, end);
        interval.strand = strand;
        intervals.push_back(interval);
    }
}

// Reads the sequences of the intervals, in the order given, and calls use(i, sequence) for each
template <class Use>
static void for_each_seq(const std::vector<GInterval> &intervals, Use use)
{
    GenomeSeqFetch seqfetch;
    seqfetch.set_seqdir(g_pmdb->groot() + "/seq");
    const GenomeChromKey &chromkey = g_pmdb->chromkey();
    std::vector<char> seq_buf;

    // The reads of the intervals are asked for ahead (ReadAhead.h) a part at a time, of about
    // ReadAhead::buffer_bytes() of sequence: part_end is the end of the part asked for last
    const bool read_ahead = ReadAhead::enabled();
    const uint64_t part_bytes = ReadAhead::buffer_bytes();
    size_t part_end = 0;

    for (size_t i = 0; i < intervals.size(); ++i) {
        if (read_ahead && i == part_end) {
            uint64_t bytes = 0;
            for (part_end = i; part_end < intervals.size() && (part_end == i || bytes < part_bytes); ++part_end)
                bytes += (uint64_t)std::max<int64_t>(0, intervals[part_end].end - intervals[part_end].start);
            uint64_t budget = part_bytes;
            // (not for one interval: it is read next, and asking would only open its file once more)
            if (part_end - i > 1)
                seqfetch.ask_read_ahead(&intervals[i], part_end - i, chromkey, budget);
        }
        seqfetch.read_interval(intervals[i], chromkey, seq_buf);
        use(i, seq_buf);
    }
}

// Reads the sequences of the intervals, in the order given, and stores that of intervals[i] as item
// ids[i] of the list (item i without ids)
static void read_seqs(const std::vector<GInterval> &intervals, const std::vector<size_t> &ids, PyObject *result)
{
    for_each_seq(intervals, [&](size_t i, const std::vector<char> &seq_buf) {
        // One character per byte (Latin-1): a byte above 127 in a .seq file
        // comes back as it is, as R returns it, and the length stays end - start.
        PyObject *py_seq = PyUnicode_DecodeLatin1(seq_buf.data(), seq_buf.size(), NULL);
        if (!py_seq)
            verror("Failed to create sequence string");
        // steals the reference
        PyList_SetItem(result, ids.empty() ? i : ids[i], py_seq);
    });
}

// pm_seq_complement(seqs, reverse): the complements of a list of sequences, reversed with reverse,
// as str.translate with A<->T, C<->G (either case) and every other character kept. None when an
// item is not a str of one byte a character: the caller then goes item by item in Python.
PyObject *pm_seq_complement(PyObject *self, PyObject *args)
{
    PyObject *py_seqs;
    int reverse;
    if (!PyArg_ParseTuple(args, "O!p", &PyList_Type, &py_seqs, &reverse))
        return NULL;

    unsigned char comp[256];
    for (int c = 0; c < 256; ++c)
        comp[c] = (unsigned char)c;
    comp['A'] = 'T'; comp['C'] = 'G'; comp['G'] = 'C'; comp['T'] = 'A';
    comp['a'] = 't'; comp['c'] = 'g'; comp['g'] = 'c'; comp['t'] = 'a';

    const Py_ssize_t n = PyList_GET_SIZE(py_seqs);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *item = PyList_GET_ITEM(py_seqs, i);
        if (!PyUnicode_CheckExact(item) || PyUnicode_KIND(item) != PyUnicode_1BYTE_KIND)
            Py_RETURN_NONE;
    }

    PyObject *result = PyList_New(n);
    if (!result)
        return NULL;
    for (Py_ssize_t i = 0; i < n; ++i) {
        // the list may have changed while memory was allocated
        if (PyList_GET_SIZE(py_seqs) != n) {
            Py_DECREF(result);
            PyErr_SetString(PyExc_RuntimeError, "the list of sequences changed during the call");
            return NULL;
        }
        PyObject *item = PyList_GET_ITEM(py_seqs, i);
        if (!PyUnicode_CheckExact(item) || PyUnicode_KIND(item) != PyUnicode_1BYTE_KIND) {
            Py_DECREF(result);
            Py_RETURN_NONE;
        }
        const Py_ssize_t len = PyUnicode_GET_LENGTH(item);
        PyObject *out = PyUnicode_New(len, PyUnicode_MAX_CHAR_VALUE(item));
        if (!out) {
            Py_DECREF(result);
            return NULL;
        }
        const unsigned char *src = PyUnicode_1BYTE_DATA(item);
        unsigned char *dst = PyUnicode_1BYTE_DATA(out);
        if (reverse)
            for (Py_ssize_t j = 0; j < len; ++j)
                dst[j] = comp[src[len - 1 - j]];
        else
            for (Py_ssize_t j = 0; j < len; ++j)
                dst[j] = comp[src[j]];
        PyList_SET_ITEM(result, i, out);
    }
    return result;
}

// Sorts the intervals into genome order (chromosome, start), the order sequence is read in: where
// a chromosome has a file of its own, the file is opened again at each change of chromosome
static bool seq_read_before(const GInterval &a, const GInterval &b)
{
    return a.chromid != b.chromid ? a.chromid < b.chromid : a.start < b.start;
}

// Counts of the k-mers of the intervals' sequences
//
// pm_seq_kmer_dist(intervals, k, mask, config): the intervals as for pm_seq_extract (a strand -1
// interval is read reverse complemented); mask None or a list of (chromosome name, starts, ends)
// with int64 arrays, the starts sorted and ends[i] the furthest end of the masks up to i. A k-mer
// counts when its k bases are A, C, G or T (either case) and none of them is in the mask.
// Returns an int64 array of 4^k counts, the k-mers in the order of their base-4 codes (A < C < G < T).
PyObject *pm_seq_kmer_dist(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        PyObject *py_intervals = NULL, *py_mask = NULL, *py_config = NULL;
        int k = 0;

        if (!PyArg_ParseTuple(args, "Oi|OO", &py_intervals, &k, &py_mask, &py_config))
            verror("Invalid arguments to pm_seq_kmer_dist");
        if (k < 1 || k > 13)
            verror("k must be between 1 and 13");

        std::vector<GInterval> intervals;
        convert_py_intervals_with_strand(py_intervals, intervals);
        if (!std::is_sorted(intervals.begin(), intervals.end(), seq_read_before))
            std::stable_sort(intervals.begin(), intervals.end(), seq_read_before);

        const GenomeChromKey &chromkey = g_pmdb->chromkey();
        struct ChromMask {
            PMPY starts, ends;
            const int64_t *s = NULL, *e = NULL;
            size_t n = 0;
        };
        std::vector<ChromMask> masks;
        if (py_mask && py_mask != Py_None) {
            masks.resize(chromkey.get_num_chroms());
            PMPY items(PySequence_Fast(py_mask, "mask must be a list"), true);
            if (!items)
                verror("mask must be a list");
            for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE((PyObject *)items); ++i) {
                PyObject *item = PySequence_Fast_GET_ITEM((PyObject *)items, i);
                const char *name;
                PyObject *py_starts, *py_ends;
                if (!PyArg_ParseTuple(item, "sOO", &name, &py_starts, &py_ends))
                    verror("Invalid mask");
                int chromid;
                try {
                    chromid = chromkey.chrom2id(name);
                } catch (TGLException &) {
                    continue;
                }
                ChromMask &m = masks[chromid];
                m.starts.assign(PyArray_FROM_OTF(py_starts, NPY_INT64, NPY_ARRAY_IN_ARRAY), true);
                m.ends.assign(PyArray_FROM_OTF(py_ends, NPY_INT64, NPY_ARRAY_IN_ARRAY), true);
                if (!m.starts || !m.ends || PyArray_SIZE((PyArrayObject *)(PyObject *)m.starts) != PyArray_SIZE((PyArrayObject *)(PyObject *)m.ends))
                    verror("Invalid mask");
                m.s = (const int64_t *)PyArray_DATA((PyArrayObject *)(PyObject *)m.starts);
                m.e = (const int64_t *)PyArray_DATA((PyArrayObject *)(PyObject *)m.ends);
                m.n = (size_t)PyArray_SIZE((PyArrayObject *)(PyObject *)m.starts);
            }
        }

        npy_intp num_kmers = (npy_intp)1 << (2 * k);
        PMPY result(PyArray_ZEROS(1, &num_kmers, NPY_INT64, 0), true);
        if (!result)
            verror("Failed to allocate the k-mer counts");
        int64_t *counts = (int64_t *)PyArray_DATA((PyArrayObject *)(PyObject *)result);

        int8_t code[256];
        memset(code, -1, sizeof(code));
        code['A'] = code['a'] = 0;
        code['C'] = code['c'] = 1;
        code['G'] = code['g'] = 2;
        code['T'] = code['t'] = 3;

        const uint32_t kmer_mask = (uint32_t)(num_kmers - 1);
        std::vector<char> masked;

        for_each_seq(intervals, [&](size_t i, const std::vector<char> &seq) {
            const size_t len = seq.size();
            if ((i & 0xFFF) == 0)
                check_interrupt();
            if (len < (size_t)k)
                return;

            // the masked bases of the sequence, in the order it is read
            const GInterval &interval = intervals[i];
            const char *bad = NULL;
            if (!masks.empty() && masks[interval.chromid].n) {
                const ChromMask &m = masks[interval.chromid];
                const int64_t from = interval.start, to = interval.start + (int64_t)len;
                size_t j = std::upper_bound(m.s, m.s + m.n, from) - m.s;
                j = j ? j - 1 : 0;
                bool any = false;
                for (; j < m.n && m.s[j] < to; ++j) {
                    const int64_t a = std::max(m.s[j], from);
                    const int64_t b = std::min(std::min(m.e[j], to), j + 1 < m.n ? m.s[j + 1] : to);
                    if (a >= b)
                        continue;
                    if (!any) {
                        masked.assign(len, 0);
                        any = true;
                    }
                    memset(masked.data() + (a - from), 1, b - a);
                }
                if (any) {
                    if (interval.strand == -1)
                        std::reverse(masked.begin(), masked.end());
                    bad = masked.data();
                }
            }

            const unsigned char *p = (const unsigned char *)seq.data();
            uint32_t kmer = 0;
            int run = 0;     // the valid bases in a row up to this one, k at most
            for (size_t pos = 0; pos < len; ++pos) {
                const int c = code[p[pos]];
                if (c < 0 || (bad && bad[pos])) {
                    run = 0;
                    continue;
                }
                kmer = ((kmer << 2) | (uint32_t)c) & kmer_mask;
                if (++run >= k) {
                    run = k;
                    ++counts[kmer];
                }
            }
        });

        result.to_be_stolen();
        return (PyObject *)result;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// Extract DNA sequences for intervals
PyObject *pm_seq_extract(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        PyObject *py_intervals = NULL;
        PyObject *py_config = NULL;

        if (!PyArg_ParseTuple(args, "O|O", &py_intervals, &py_config)) {
            verror("Invalid arguments to pm_seq_extract");
        }

        if (!py_intervals || py_intervals == Py_None) {
            verror("intervals argument is required for pm_seq_extract");
        }

        std::vector<GInterval> intervals;
        convert_py_intervals_with_strand(py_intervals, intervals);

        if (intervals.empty()) {
            // Return empty list
            return PyList_New(0);
        }

        // A str a sequence, and the buffer the longest one is read into. Measured with sequences of 10
        // bases: 159 to 168 bytes each at 2M to 9M, of which 56 (the intervals as Python objects) are
        // held when the call starts here; and 1.2 a base with 100.
        if (g_pymisha->memory_budget()) {
            uint64_t bases = 0, longest = 0;
            for (const GInterval &interval : intervals) {
                const uint64_t len = std::max<int64_t>(interval.end - interval.start, 0);
                bases += len;
                longest = std::max(longest, len);
            }
            g_pymisha->set_record_bytes("gseq_extract", 105 + (bases + longest) / intervals.size(), "sequences");
            g_pymisha->verify_memory(intervals.size());
        }

        // Create result list
        PMPY result(PyList_New(intervals.size()), true);
        if (!result) {
            verror("Failed to create result list");
        }

        // The intervals are read in genome order whatever order they are given in: where a
        // chromosome has a file of its own, the file is opened again at each change of chromosome
        auto before = [](const GInterval &a, const GInterval &b) {
            return a.chromid != b.chromid ? a.chromid < b.chromid : a.start < b.start;
        };
        if (std::is_sorted(intervals.begin(), intervals.end(), before))
            read_seqs(intervals, {}, result);
        else {
            std::vector<size_t> ids(intervals.size());
            std::iota(ids.begin(), ids.end(), (size_t)0);
            std::stable_sort(ids.begin(), ids.end(),
                             [&](size_t a, size_t b) { return before(intervals[a], intervals[b]); });
            std::vector<GInterval> ordered;
            ordered.reserve(ids.size());
            for (size_t id : ids)
                ordered.push_back(intervals[id]);
            read_seqs(ordered, ids, result);
        }

        result.to_be_stolen();
        return (PyObject *)result;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// Structure to hold partition result for a single interval
struct PartitionInterval {
    int chromid;
    int64_t start;
    int64_t end;
    int bin;  // 1-based bin index

    PartitionInterval(int c, int64_t s, int64_t e, int b)
        : chromid(c), start(s), end(e), bin(b) {}
};

// Helper to compute partition for a subset of intervals (used by workers)
static std::vector<PartitionInterval> compute_partition(
    const std::string &expr,
    const std::vector<GInterval> &intervals,
    const BinFinder &bin_finder,
    long iterator_policy,
    PyObject *progress_cb)
{
    std::vector<PartitionInterval> result;

    if (intervals.empty())
        return result;

    PMTrackExprScanner scanner;
    std::vector<std::string> exprs = {expr};
    if (progress_cb && !PyMisha::is_kid()) {
        scanner.set_progress_callback(progress_cb);
        scanner.report_progress(false);
    }
    scanner.begin(exprs, PMTrackExprScanner::REAL_T, intervals, iterator_policy);

    int last_bin = -1;
    GInterval merged_interval(-1, -1, -1);

    for (; !scanner.isend(); scanner.next()) {
        const GInterval &cur_interval = scanner.last_interval();
        double val = scanner.vdouble(0);
        int cur_bin = std::isnan(val) ? -1 : bin_finder.val2bin(val);

        // Check if we need to emit the merged interval
        // Emit when: bin changes, non-adjacent intervals, or different chromosomes
        if (last_bin >= 0 &&
            (cur_bin != last_bin ||
             cur_interval.start != merged_interval.end ||
             cur_interval.chromid != merged_interval.chromid)) {
            // Emit the previous merged interval with 1-based bin index
            result.emplace_back(merged_interval.chromid, merged_interval.start,
                                merged_interval.end, last_bin + 1);
            g_pymisha->verify_memory(result.size());
        }

        // Update merged interval
        if (cur_bin < 0) {
            // NaN or out-of-range - reset merged interval
            merged_interval.start = -1;
        } else if (last_bin == cur_bin &&
                   cur_interval.start == merged_interval.end &&
                   cur_interval.chromid == merged_interval.chromid) {
            // Same bin and adjacent - extend the merged interval
            merged_interval.end = cur_interval.end;
        } else {
            // New interval (different bin or not adjacent)
            merged_interval = cur_interval;
        }

        last_bin = cur_bin;
    }

    // Emit the last merged interval if valid
    if (merged_interval.start >= 0 && last_bin >= 0) {
        result.emplace_back(merged_interval.chromid, merged_interval.start,
                            merged_interval.end, last_bin + 1);
    }

    return result;
}

// Partition track expression values into bins and return corresponding intervals
PyObject *pm_partition(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        PyObject *py_expr = NULL;
        PyObject *py_breaks = NULL;
        PyObject *py_intervals = NULL;
        PyObject *py_iterator = NULL;
        int include_lowest = 0;
        PyObject *py_config = NULL;

        if (!PyArg_ParseTuple(args, "OOO|OpO", &py_expr, &py_breaks, &py_intervals,
                              &py_iterator, &include_lowest, &py_config)) {
            verror("Invalid arguments to pm_partition");
        }

        if (!PyUnicode_Check(py_expr)) {
            verror("gpartition expression must be a string");
        }
        std::string expr = PyUnicode_AsUTF8(py_expr);

        // Parse breaks
        if (!py_breaks || py_breaks == Py_None) {
            verror("gpartition requires breaks argument");
        }

        std::vector<double> breaks;
        if (PyList_Check(py_breaks)) {
            Py_ssize_t n = PyList_Size(py_breaks);
            breaks.reserve(n);
            for (Py_ssize_t i = 0; i < n; ++i) {
                PyObject *item = PyList_GetItem(py_breaks, i);
                if (PyFloat_Check(item)) {
                    breaks.push_back(PyFloat_AsDouble(item));
                } else if (PyLong_Check(item)) {
                    breaks.push_back(PyLong_AsDouble(item));
                } else {
                    verror("gpartition breaks must be numeric values");
                }
            }
        } else if (PyArray_Check(py_breaks)) {
            PyArrayObject *arr = (PyArrayObject *)py_breaks;
            PMPY arr_float(PyArray_FROM_OTF(py_breaks, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY), true);
            if (!arr_float) {
                verror("gpartition breaks must be convertible to float array");
            }
            arr = (PyArrayObject *)(PyObject *)arr_float;
            Py_ssize_t n = PyArray_SIZE(arr);
            double *data = (double *)PyArray_DATA(arr);
            breaks.assign(data, data + n);
        } else {
            // Try to iterate
            PMPY iter(PyObject_GetIter(py_breaks), true);
            if (!iter) {
                PyErr_Clear();
                verror("gpartition breaks must be iterable");
            }
            PMPY item;
            while ((item.assign(PyIter_Next(iter), true))) {
                if (PyFloat_Check(item)) {
                    breaks.push_back(PyFloat_AsDouble(item));
                } else if (PyLong_Check(item)) {
                    breaks.push_back(PyLong_AsDouble(item));
                } else {
                    verror("gpartition breaks must be numeric values");
                }
            }
            if (PyErr_Occurred()) {
                PyErr_Clear();
                verror("Error iterating over breaks");
            }
        }

        if (breaks.size() < 2) {
            verror("gpartition requires at least 2 break values (for 1 bin)");
        }

        // Initialize BinFinder
        BinFinder bin_finder(breaks, include_lowest != 0, true);

        // Parse iterator policy
        long iterator_policy = 0;
        iterator_policy = parse_iterator_policy(py_iterator, iterator_policy, "pm_partition");

        // Convert intervals
        std::vector<GInterval> intervals;
        convert_py_intervals(py_intervals, intervals);

        // Canonicalise the scope: an overlapping 1D scope must contribute each
        // base once, not once per covering interval. misha unifies here
        // (GenomeTrackPartition.cpp:149); pymisha did not, so two identical
        // scope intervals returned 74 partitions where misha returned 37.
        // Only when these really are the caller's scope. When the iterator is a
        // DataFrame, the Python layer has already intersected it with the scope
        // and passes the resulting BINS here with iterator_policy == -1;
        // canonicalising those would merge adjacent bins into one, which is a
        // different answer from misha's. Verified against R: a two-bin touching
        // iterator must stay two bins whatever the scope looks like.
        if (iterator_policy != -1) {
            intervals_sort(intervals);
            intervals_unify_overlaps(intervals);
        }

        if (intervals.empty()) {
            // Return None for empty intervals
            Py_INCREF(Py_None);
            return Py_None;
        }

        // In one process, as R misha's gpartition. Measured: 71 to 78 bytes at 5M to 17M intervals.
        g_pymisha->set_record_bytes("gpartition", 80, "intervals");
        std::vector<PartitionInterval> result =
            compute_partition(expr, intervals, bin_finder, iterator_policy, get_progress_cb(py_config));

        if (result.empty()) {
            // Return None for no results
            Py_INCREF(Py_None);
            return Py_None;
        }

        // The result's columns (for _pymisha2df): chrom, start, end, bin
        PMDataFrame df(result.size(), 4, "intervals");
        init_chrom_col(df, 0, true);
        df.init_col(1, "start", PMDataFrame::LONG);
        df.init_col(2, "end", PMDataFrame::LONG);
        df.init_col(3, "bin", PMDataFrame::LONG);
        for (size_t i = 0; i < result.size(); ++i) {
            df.val_long(i, 0, result[i].chromid);
            df.val_long(i, 1, result[i].start);
            df.val_long(i, 2, result[i].end);
            df.val_long(i, 3, result[i].bin);
        }

        PMPY py_result = df.construct_py(true);
        py_result.to_be_stolen();
        return (PyObject *)py_result;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// ============================================================================
// Interval Set Operations - C++ Implementations
// ============================================================================

// Helper: convert C++ GInterval vector to Python dict (DataFrame-like)
static PyObject *intervals_to_py(const std::vector<GInterval> &intervals) {
    const GenomeChromKey &chromkey = g_pmdb->chromkey();
    size_t n = intervals.size();

    // Create numpy arrays for each column
    npy_intp dims[1] = { (npy_intp)n };

    PMPY py_chrom(PyArray_SimpleNew(1, dims, NPY_OBJECT), true);
    PMPY py_start(PyArray_SimpleNew(1, dims, NPY_INT64), true);
    PMPY py_end(PyArray_SimpleNew(1, dims, NPY_INT64), true);

    if (!py_chrom || !py_start || !py_end) {
        verror("Failed to create result arrays");
    }

    int64_t *start_data = (int64_t *)PyArray_DATA((PyArrayObject *)(PyObject *)py_start);
    int64_t *end_data = (int64_t *)PyArray_DATA((PyArrayObject *)(PyObject *)py_end);
    PyObject **chrom_data = (PyObject **)PyArray_DATA((PyArrayObject *)(PyObject *)py_chrom);

    // Hot loop: copy start/end as raw int64 and reuse the PyUnicode object
    // across consecutive same-chromid rows. Sorted interval outputs (intersect,
    // union, diff, canonic, neighbors) have long runs of the same chromid,
    // so per-row PyUnicode_FromString collapses to a single allocation per
    // chrom plus Py_INCREF per row. Skips the PyArray_SETITEM overhead.
    int last_chromid = -1;
    PyObject *last_str = nullptr;
    for (size_t i = 0; i < n; ++i) {
        const GInterval &iv = intervals[i];
        if (iv.chromid != last_chromid || !last_str) {
            last_str = PyUnicode_FromString(chromkey.id2chrom(iv.chromid).c_str());
            if (!last_str) verror("Failed to allocate chrom string");
            last_chromid = iv.chromid;
            // The array steals the initial reference; subsequent same-id
            // rows take another reference.
            chrom_data[i] = last_str;
        } else {
            Py_INCREF(last_str);
            chrom_data[i] = last_str;
        }
        start_data[i] = iv.start;
        end_data[i] = iv.end;
    }

    // Return as dict
    PMPY py_result(PyDict_New(), true);
    if (!py_result) verror("Failed to create result dict");

    if (PyDict_SetItemString(py_result, "chrom", py_chrom) < 0 ||
        PyDict_SetItemString(py_result, "start", py_start) < 0 ||
        PyDict_SetItemString(py_result, "end", py_end) < 0) {
        verror("Failed to set interval result dict items");
    }

    py_result.to_be_stolen();
    return (PyObject *)py_result;
}

// Comparison function for sorting intervals by chrom and start
static bool intervals_compare_by_start(const GInterval &a, const GInterval &b) {
    return a.chromid < b.chromid || (a.chromid == b.chromid && a.start < b.start);
}

// Helper: sort intervals in place
void intervals_sort(std::vector<GInterval> &intervals) {
    if (!intervals.empty() && !std::is_sorted(intervals.begin(), intervals.end(), intervals_compare_by_start)) {
        std::sort(intervals.begin(), intervals.end(), intervals_compare_by_start);
    }
}

// Helper: merge overlapping intervals in place (intervals must be sorted)
void intervals_unify_overlaps(std::vector<GInterval> &intervals, bool merge_touching) {
    if (intervals.empty()) return;

    size_t cur_idx = 0;
    for (size_t i = 1; i < intervals.size(); i++) {
        GInterval &cur = intervals[cur_idx];
        const GInterval &next = intervals[i];

        // Check if we should merge
        bool different_chrom = cur.chromid != next.chromid;
        bool no_overlap = cur.end < next.start;
        bool touching_no_merge = !merge_touching && cur.end == next.start;

        if (different_chrom || no_overlap || touching_no_merge) {
            // Start a new interval
            intervals[++cur_idx] = next;
        } else if (cur.end < next.end) {
            // Extend the current interval
            cur.end = next.end;
        }
    }
    intervals.resize(cur_idx + 1);
}

// Union of two interval sets - O(n) merge algorithm
PyObject *pm_intervals_union(PyObject *self, PyObject *args) {
    try {
        PyMisha pymisha(true);

        PyObject *py_intervs1 = nullptr;
        PyObject *py_intervs2 = nullptr;

        if (!PyArg_ParseTuple(args, "OO", &py_intervs1, &py_intervs2)) {
            verror("Invalid arguments to pm_intervals_union");
        }

        std::vector<GInterval> intervs1, intervs2;
        convert_py_intervals(py_intervs1, intervs1);
        convert_py_intervals(py_intervs2, intervs2);

        // Both must be canonic, as R makes them (GenomeIntervalUtils.cpp)
        intervals_sort(intervs1);
        intervals_sort(intervs2);
        intervals_unify_overlaps(intervs1);
        intervals_unify_overlaps(intervs2);

        // Merge-sort the two sets
        std::vector<GInterval> result;
        result.reserve(intervs1.size() + intervs2.size());

        size_t i1 = 0, i2 = 0;
        int last_chromid1 = -1, last_chromid2 = -1;
        int idx = 0;

        while (i1 < intervs1.size() && i2 < intervs2.size()) {
            const GInterval &a = intervs1[i1];
            const GInterval &b = intervs2[i2];

            if (a.chromid == b.chromid) {
                idx = a.start < b.start ? 0 : 1;
            } else if (last_chromid1 != a.chromid || last_chromid2 != b.chromid) {
                idx = intervals_compare_by_start(a, b) ? 0 : 1;
                last_chromid1 = a.chromid;
                last_chromid2 = b.chromid;
            }

            if (idx == 0) {
                result.push_back(a);
                ++i1;
            } else {
                result.push_back(b);
                ++i2;
            }
        }

        // Append remaining
        while (i1 < intervs1.size()) result.push_back(intervs1[i1++]);
        while (i2 < intervs2.size()) result.push_back(intervs2[i2++]);

        // Unify overlapping intervals
        intervals_unify_overlaps(result);

        return intervals_to_py(result);

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// Intersection of two interval sets - O(n) algorithm
PyObject *pm_intervals_intersect(PyObject *self, PyObject *args) {
    try {
        PyMisha pymisha(true);

        PyObject *py_intervs1 = nullptr;
        PyObject *py_intervs2 = nullptr;

        if (!PyArg_ParseTuple(args, "OO", &py_intervs1, &py_intervs2)) {
            verror("Invalid arguments to pm_intervals_intersect");
        }

        std::vector<GInterval> intervs1, intervs2;
        convert_py_intervals(py_intervs1, intervs1);
        convert_py_intervals(py_intervs2, intervs2);

        // Both must be canonic, as R makes them (GenomeIntervalUtils.cpp)
        intervals_sort(intervs1);
        intervals_sort(intervs2);
        intervals_unify_overlaps(intervs1);
        intervals_unify_overlaps(intervs2);

        std::vector<GInterval> result;

        size_t i1 = 0, i2 = 0;
        // Virtual start positions - allows "consuming" part of an interval
        int64_t virt_start1 = 0, virt_start2 = 0;
        bool use_virt1 = false, use_virt2 = false;
        int last_chromid1 = -1, last_chromid2 = -1;
        int idx = 0;

        while (i1 < intervs1.size() && i2 < intervs2.size()) {
            const GInterval &a = intervs1[i1];
            const GInterval &b = intervs2[i2];
            int64_t eff_start1 = use_virt1 ? virt_start1 : a.start;
            int64_t eff_start2 = use_virt2 ? virt_start2 : b.start;

            if (a.chromid == b.chromid) {
                // Check for no overlap
                if (eff_start1 < eff_start2 && a.end <= eff_start2) {
                    ++i1;
                    use_virt1 = false;
                } else if (eff_start2 < eff_start1 && b.end <= eff_start1) {
                    ++i2;
                    use_virt2 = false;
                } else {
                    // Intervals intersect
                    int64_t start = std::max(eff_start1, eff_start2);
                    int64_t end = std::min(a.end, b.end);

                    result.emplace_back(a.chromid, start, end);

                    // Advance iterators
                    if (a.end == end) {
                        ++i1;
                        use_virt1 = false;
                    } else {
                        virt_start1 = end;
                        use_virt1 = true;
                    }

                    if (b.end == end) {
                        ++i2;
                        use_virt2 = false;
                    } else {
                        virt_start2 = end;
                        use_virt2 = true;
                    }
                }
            } else {
                // Different chromosomes - advance the smaller one
                if (last_chromid1 != a.chromid || last_chromid2 != b.chromid) {
                    idx = intervals_compare_by_start(a, b) ? 0 : 1;
                    last_chromid1 = a.chromid;
                    last_chromid2 = b.chromid;
                }
                if (idx == 0) {
                    ++i1;
                    use_virt1 = false;
                } else {
                    ++i2;
                    use_virt2 = false;
                }
            }
        }

        return intervals_to_py(result);

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// Difference of two interval sets (set1 - set2) - O(n) algorithm
PyObject *pm_intervals_diff(PyObject *self, PyObject *args) {
    try {
        PyMisha pymisha(true);

        PyObject *py_intervs1 = nullptr;
        PyObject *py_intervs2 = nullptr;

        if (!PyArg_ParseTuple(args, "OO", &py_intervs1, &py_intervs2)) {
            verror("Invalid arguments to pm_intervals_diff");
        }

        std::vector<GInterval> intervs1, intervs2;
        convert_py_intervals(py_intervs1, intervs1);
        convert_py_intervals(py_intervs2, intervs2);

        // Both must be canonic, as R makes them (GenomeIntervalUtils.cpp)
        intervals_sort(intervs1);
        intervals_sort(intervs2);
        intervals_unify_overlaps(intervs1);
        intervals_unify_overlaps(intervs2);

        std::vector<GInterval> result;

        size_t i1 = 0, i2 = 0;
        int64_t virt_start1 = 0, virt_start2 = 0;
        bool use_virt1 = false, use_virt2 = false;
        int last_chromid1 = -1, last_chromid2 = -1;
        int idx = 0;

        while (i1 < intervs1.size() && i2 < intervs2.size()) {
            const GInterval &a = intervs1[i1];
            const GInterval &b = intervs2[i2];
            int64_t eff_start1 = use_virt1 ? virt_start1 : a.start;
            int64_t eff_start2 = use_virt2 ? virt_start2 : b.start;

            if (a.chromid == b.chromid) {
                // No overlap cases
                if (eff_start1 < eff_start2 && a.end <= eff_start2) {
                    // a is completely before b - add all of a
                    result.emplace_back(a.chromid, eff_start1, a.end);
                    ++i1;
                    use_virt1 = false;
                } else if (eff_start2 < eff_start1 && b.end <= eff_start1) {
                    // b is completely before a - skip b
                    ++i2;
                    use_virt2 = false;
                } else {
                    // Intervals intersect
                    int64_t intersect_start = std::max(eff_start1, eff_start2);
                    int64_t intersect_end = std::min(a.end, b.end);

                    // Add the part of a before the intersection
                    if (eff_start1 < intersect_start) {
                        result.emplace_back(a.chromid, eff_start1, intersect_start);
                    }

                    // Advance iterators
                    if (a.end == intersect_end) {
                        ++i1;
                        use_virt1 = false;
                    } else {
                        virt_start1 = intersect_end;
                        use_virt1 = true;
                    }

                    if (b.end == intersect_end) {
                        ++i2;
                        use_virt2 = false;
                    } else {
                        virt_start2 = intersect_end;
                        use_virt2 = true;
                    }
                }
            } else {
                // Different chromosomes
                if (last_chromid1 != a.chromid || last_chromid2 != b.chromid) {
                    idx = intervals_compare_by_start(a, b) ? 0 : 1;
                    last_chromid1 = a.chromid;
                    last_chromid2 = b.chromid;
                }
                if (idx == 0) {
                    // a's chromosome comes first - add all of a
                    int64_t eff_start = use_virt1 ? virt_start1 : a.start;
                    result.emplace_back(a.chromid, eff_start, a.end);
                    ++i1;
                    use_virt1 = false;
                } else {
                    ++i2;
                    use_virt2 = false;
                }
            }
        }

        // Append remaining intervals from set1
        if (i1 < intervs1.size()) {
            if (use_virt1) {
                result.emplace_back(intervs1[i1].chromid, virt_start1, intervs1[i1].end);
                ++i1;
            }
            while (i1 < intervs1.size()) {
                result.push_back(intervs1[i1++]);
            }
        }

        return intervals_to_py(result);

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// Helper: merge overlapping intervals in place and produce mapping
// intervals must be sorted and udata must contain original index
static void intervals_unify_overlaps_with_mapping(std::vector<GInterval> &intervals, std::vector<int64_t> &mapping, bool merge_touching = true) {
    if (intervals.empty()) return;

    size_t cur_idx = 0;
    
    // Process first interval
    int64_t orig_idx = (int64_t)(intptr_t)intervals[0].udata;
    if (orig_idx >= 0 && orig_idx < (int64_t)mapping.size()) mapping[orig_idx] = cur_idx;

    for (size_t i = 1; i < intervals.size(); i++) {
        GInterval &cur = intervals[cur_idx];
        const GInterval &next = intervals[i];
        int64_t next_orig_idx = (int64_t)(intptr_t)next.udata;

        // Check if we should merge
        bool different_chrom = cur.chromid != next.chromid;
        bool no_overlap = cur.end < next.start;
        bool touching_no_merge = !merge_touching && cur.end == next.start;

        if (different_chrom || no_overlap || touching_no_merge) {
            // Start a new interval
            intervals[++cur_idx] = next;
        } else if (cur.end < next.end) {
            // Extend the current interval
            cur.end = next.end;
        }
        
        if (next_orig_idx >= 0 && next_orig_idx < (int64_t)mapping.size()) {
            mapping[next_orig_idx] = cur_idx;
        }
    }
    intervals.resize(cur_idx + 1);
}

// Canonicalize intervals: sort and merge overlapping/touching
PyObject *pm_intervals_canonic(PyObject *self, PyObject *args) {
    try {
        PyMisha pymisha(true);

        PyObject *py_intervs = nullptr;
        int merge_touching = 1;  // Default: merge touching intervals

        if (!PyArg_ParseTuple(args, "O|p", &py_intervs, &merge_touching)) {
            verror("Invalid arguments to pm_intervals_canonic");
        }

        std::vector<GInterval> intervals;
        convert_py_intervals(py_intervs, intervals);

        // Store original indices
        size_t n = intervals.size();
        for (size_t i = 0; i < n; ++i) {
            intervals[i].udata = (void*)(intptr_t)i;
        }

        // Sort
        intervals_sort(intervals);

        // Merge overlaps and compute mapping
        std::vector<int64_t> mapping(n, -1);
        intervals_unify_overlaps_with_mapping(intervals, mapping, merge_touching != 0);

        // Convert intervals to Python dict
        PyObject *py_df = intervals_to_py(intervals);
        if (!py_df) return NULL;

        // Convert mapping to numpy array
        npy_intp dims[1] = { (npy_intp)n };
        PyObject *py_mapping = PyArray_SimpleNew(1, dims, NPY_INT64);
        if (!py_mapping) {
            Py_DECREF(py_df);
            verror("Failed to create mapping array");
        }

        int64_t *map_data = (int64_t *)PyArray_DATA((PyArrayObject *)py_mapping);
        std::copy(mapping.begin(), mapping.end(), map_data);

        // Return tuple (df, mapping)
        PyObject *ret = PyTuple_Pack(2, py_df, py_mapping);
        Py_DECREF(py_df);
        Py_DECREF(py_mapping);

        return ret;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// Compute total covered basepairs (intervals must be non-overlapping after canonic)
PyObject *pm_intervals_covered_bp(PyObject *self, PyObject *args) {
    try {
        PyMisha pymisha(true);

        PyObject *py_intervs = nullptr;

        if (!PyArg_ParseTuple(args, "O", &py_intervs)) {
            verror("Invalid arguments to pm_intervals_covered_bp");
        }

        std::vector<GInterval> intervals;
        convert_py_intervals(py_intervs, intervals);

        // Sort and merge to get non-overlapping intervals
        intervals_sort(intervals);
        intervals_unify_overlaps(intervals);

        // Sum up ranges
        int64_t total_bp = 0;
        for (const auto &iv : intervals) {
            total_bp += iv.end - iv.start;
        }

        return PyLong_FromLongLong(total_bp);

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}


// Helper to compute distribution for a subset of intervals (used by workers)
// The distribution of the expressions of scanner (prepared) over intervals
static std::vector<uint64_t> compute_dist(PMTrackExprScanner &scanner, size_t num_exprs_,
                                          const std::vector<GInterval> &intervals, const BinsManager &bins_manager)
{
    uint64_t totalbins = bins_manager.get_total_bins();
    std::vector<uint64_t> distribution(totalbins, 0);

    if (intervals.empty() || totalbins == 0)
        return distribution;

    scanner.start(intervals);

    unsigned num_exprs = num_exprs_;
    std::vector<double> vals(num_exprs);

    for (; !scanner.isend(); scanner.next()) {
        // Collect values from all expressions
        for (unsigned i = 0; i < num_exprs; ++i) {
            vals[i] = scanner.vdouble(i);
        }

        // Convert to bin index
        int64_t index = bins_manager.vals2idx(vals);

        if (index >= 0) {
            distribution[index]++;
        }
    }

    return distribution;
}


// Helper to parse a Python list of breaks into std::vector<double>
static std::vector<double> parse_breaks(PyObject *py_breaks, const char *context)
{
    std::vector<double> breaks;

    if (PyList_Check(py_breaks)) {
        Py_ssize_t n = PyList_Size(py_breaks);
        breaks.reserve(n);
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject *item = PyList_GetItem(py_breaks, i);
            if (PyFloat_Check(item)) {
                breaks.push_back(PyFloat_AsDouble(item));
            } else if (PyLong_Check(item)) {
                breaks.push_back(PyLong_AsDouble(item));
            } else {
                verror("%s breaks must be numeric values", context);
            }
        }
    } else if (PyArray_Check(py_breaks)) {
        PMPY arr_float(PyArray_FROM_OTF(py_breaks, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY), true);
        if (!arr_float) {
            verror("%s breaks must be convertible to float array", context);
        }
        PyArrayObject *arr = (PyArrayObject *)(PyObject *)arr_float;
        Py_ssize_t n = PyArray_SIZE(arr);
        double *data = (double *)PyArray_DATA(arr);
        breaks.assign(data, data + n);
    } else {
        // Try to iterate
        PMPY iter(PyObject_GetIter(py_breaks), true);
        if (!iter) {
            PyErr_Clear();
            verror("%s breaks must be iterable", context);
        }
        PMPY item;
        while ((item.assign(PyIter_Next(iter), true))) {
            if (PyFloat_Check(item)) {
                breaks.push_back(PyFloat_AsDouble(item));
            } else if (PyLong_Check(item)) {
                breaks.push_back(PyLong_AsDouble(item));
            } else {
                verror("%s breaks must be numeric values", context);
            }
        }
        if (PyErr_Occurred()) {
            PyErr_Clear();
            verror("Error iterating over breaks");
        }
    }

    return breaks;
}


PyObject *pm_dist(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        PyObject *py_exprs = NULL;          // List of expressions
        PyObject *py_breaks_list = NULL;    // List of break arrays
        PyObject *py_intervals = NULL;
        PyObject *py_iterator = NULL;
        int include_lowest = 0;
        PyObject *py_config = NULL;
        PyObject *py_vtracks = NULL;

        if (!PyArg_ParseTuple(args, "OOO|OpOO", &py_exprs, &py_breaks_list, &py_intervals,
                              &py_iterator, &include_lowest, &py_config, &py_vtracks)) {
            verror("Invalid arguments to pm_dist");
        }

        // Parse expressions
        if (!PyList_Check(py_exprs)) {
            verror("gdist expressions must be a list");
        }
        Py_ssize_t num_exprs = PyList_Size(py_exprs);
        if (num_exprs < 1) {
            verror("gdist requires at least one expression");
        }

        std::vector<std::string> exprs;
        exprs.reserve(num_exprs);
        for (Py_ssize_t i = 0; i < num_exprs; ++i) {
            PyObject *py_expr = PyList_GetItem(py_exprs, i);
            if (!PyUnicode_Check(py_expr)) {
                verror("gdist expression %ld must be a string", i + 1);
            }
            exprs.push_back(PyUnicode_AsUTF8(py_expr));
        }

        // Parse breaks list
        if (!PyList_Check(py_breaks_list)) {
            verror("gdist breaks_list must be a list of break arrays");
        }
        Py_ssize_t num_breaks_sets = PyList_Size(py_breaks_list);
        if (num_breaks_sets != num_exprs) {
            verror("gdist requires same number of break sets as expressions");
        }

        std::vector<std::vector<double>> breaks_list;
        breaks_list.reserve(num_breaks_sets);
        for (Py_ssize_t i = 0; i < num_breaks_sets; ++i) {
            PyObject *py_breaks = PyList_GetItem(py_breaks_list, i);
            std::vector<double> breaks = parse_breaks(py_breaks, "gdist");
            if (breaks.size() < 2) {
                verror("gdist breaks[%ld] must have at least 2 elements", i);
            }
            breaks_list.push_back(std::move(breaks));
        }

        // Initialize BinsManager
        BinsManager bins_manager;
        bins_manager.init(breaks_list, include_lowest != 0);

        uint64_t totalbins = bins_manager.get_total_bins();
        g_pymisha->verify_max_data_size(totalbins, "Distribution result");

        // Parse iterator policy
        long iterator_policy = 0;
        iterator_policy = parse_iterator_policy(py_iterator, iterator_policy, "pm_dist");

        // Convert intervals
        std::vector<GInterval> intervals;
        convert_py_intervals(py_intervals, intervals);

        // Sort and unify overlaps (like R misha does)
        // Only when these really are the caller's scope. When the iterator is a
        // DataFrame, the Python layer has already intersected it with the scope
        // and passes the resulting BINS here with iterator_policy == -1;
        // canonicalising those would merge adjacent bins into one, which is a
        // different answer from misha's. Verified against R: a two-bin touching
        // iterator must stay two bins whatever the scope looks like.
        if (iterator_policy != -1) {
            intervals_sort(intervals);
            intervals_unify_overlaps(intervals);
        }

        if (intervals.empty()) {
            // Return zero-filled array for empty intervals
            // Create N-dimensional array with shape (n_bins_0, n_bins_1, ...)
            std::vector<npy_intp> dims;
            for (size_t i = 0; i < exprs.size(); ++i) {
                dims.push_back(bins_manager.get_bin_finder(i).get_numbins());
            }

            PMPY py_result(PyArray_ZEROS(dims.size(), dims.data(), NPY_DOUBLE, 0), true);
            if (!py_result) verror("Failed to create result array");

            py_result.to_be_stolen();
            return py_result;
        }

        std::vector<uint64_t> distribution;
        PMTrackExprScanner scanner;
        if (totalbins)
            scanner.prepare(exprs, PMTrackExprScanner::REAL_T, iterator_policy, py_vtracks);

        // R misha splits ranges with an explicit iterator; a kid's scan does not call into Python
        std::vector<std::vector<SplitInterval>> plan;
        if (totalbins)
            plan = plan_scan_kids("gdist", scanner, intervals, iterator_policy > 0 ? iterator_policy : 0, iterator_policy);

        // Each bin takes 8 bytes in each kid and in its part of the shared memory, and 8 in the parent's
        // counts, their copy and the array; a break takes 16 beyond what the call already holds.
        // Measured with 2M to 9M bins, the breaks included: 80 bytes a bin of one expression in one
        // process, 126 in 4; 16 and 62 with two expressions, whose bins are the products of their breaks'.
        // The bins that fit in one process only are counted in one.
        if (g_pymisha->memory_budget() && totalbins) {
            uint64_t num_breaks = 0;
            for (const auto &breaks : breaks_list)
                num_breaks += breaks.size();
            const uint64_t one = 2 * sizeof(uint64_t) + 16 * num_breaks / totalbins;
            const uint64_t multi = one + (2 * plan.size() + 1) * sizeof(uint64_t);
            if (!plan.empty() && multi * totalbins > g_pymisha->memory_budget())
                plan.clear();
            g_pymisha->set_record_bytes("gdist", plan.empty() ? one : multi, "bins", false);
            g_pymisha->verify_memory(totalbins);
        }

        if (!plan.empty() && PyMisha::prepare4multitasking(plan.size(), totalbins * sizeof(uint64_t), 0)) {
            fork_kids(plan, get_progress_cb(py_config),
                      [&](int, const std::vector<GInterval> &sub, const std::vector<uint64_t> &) {
                std::vector<uint64_t> kid_dist = compute_dist(scanner, exprs.size(), sub, bins_manager);
                memcpy(PyMisha::allocate_res(0), kid_dist.data(), totalbins * sizeof(uint64_t));
            });

            distribution.assign(totalbins, 0);
            std::vector<uint64_t> kid_dist(totalbins);
            for (size_t kid = 0; kid < plan.size(); ++kid) {
                memcpy(kid_dist.data(), PyMisha::get_kid_res(kid), totalbins * sizeof(uint64_t));
                for (uint64_t i = 0; i < totalbins; ++i)
                    distribution[i] += kid_dist[i];
            }
        } else {
            PyObject *progress_cb = get_progress_cb(py_config);
            if (progress_cb) {
                scanner.set_progress_callback(progress_cb);
                scanner.report_progress(false);
            }
            distribution = compute_dist(scanner, exprs.size(), intervals, bins_manager);
        }

        // Create N-dimensional result array
        std::vector<npy_intp> dims;
        for (size_t i = 0; i < exprs.size(); ++i) {
            dims.push_back(bins_manager.get_bin_finder(i).get_numbins());
        }

        // BinsManager flattens with the first expression varying fastest (R's
        // column-major order), so the array must be Fortran-ordered.
        PMPY py_result(PyArray_EMPTY(dims.size(), dims.data(), NPY_DOUBLE, 1), true);
        if (!py_result) verror("Failed to create result array");

        double *result_data = (double *)PyArray_DATA((PyArrayObject *)(PyObject *)py_result);
        for (uint64_t i = 0; i < totalbins; ++i) {
            result_data[i] = (double)distribution[i];
        }

        py_result.to_be_stolen();
        return py_result;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// ---------------------------------------------------------------------------
//  glookup – streaming bin-transform lookup
// ---------------------------------------------------------------------------

struct LookupResult {
    std::vector<GInterval> intervals;
    std::vector<double> values;
    std::vector<uint64_t> interval_ids;
};

// The lookup table's value for the scanner's current interval: each expression's value is binned
// and, with force_binning, a value outside the breaks goes to the first or the last bin. NaN for a NaN
// value or one that is not binned.
static inline double lookup_scanned_value(PMTrackExprScanner &scanner, unsigned num_exprs, const BinsManager &bins_manager,
                                          const std::vector<double> &lookup_table, bool force_binning)
{
    uint64_t index = 0;
    uint64_t mult = 1;   // of expression i: the product of the bins of those before it

    for (unsigned i = 0; i < num_exprs; ++i) {
        const double val = scanner.vdouble(i);

        if (std::isnan(val))
            return std::numeric_limits<double>::quiet_NaN();

        const BinFinder &finder = bins_manager.get_bin_finder(i);
        int bin = finder.val2bin(val);

        if (bin < 0 && force_binning)
            bin = (val <= finder.get_breaks().front()) ? 0 : (int)finder.get_numbins() - 1;
        if (bin < 0)
            return std::numeric_limits<double>::quiet_NaN();
        index += bin * mult;
        mult *= finder.get_numbins();
    }
    return index >= lookup_table.size() ? std::numeric_limits<double>::quiet_NaN() : lookup_table[index];
}

// glookup with the expressions of scanner (prepared) over intervals; ids: in a kid, the scope's row of
// each of its intervals (NULL: the intervals are the scope)
static LookupResult compute_lookup(
    PMTrackExprScanner &scanner,
    size_t num_exprs_,
    const std::vector<GInterval> &intervals,
    const BinsManager &bins_manager,
    const std::vector<double> &lookup_table,
    bool force_binning,
    const std::vector<uint64_t> *ids)
{
    LookupResult result;
    if (intervals.empty())
        return result;

    scanner.start(intervals);

    unsigned num_exprs = num_exprs_;

    uint64_t est_size = scanner.get_iterator()->size();
    if (est_size > 0) {
        result.intervals.reserve(est_size);
        result.values.reserve(est_size);
        result.interval_ids.reserve(est_size);
    }

    for (; !scanner.isend(); scanner.next()) {
        const double value = lookup_scanned_value(scanner, num_exprs, bins_manager, lookup_table, force_binning);

        result.intervals.push_back(scanner.last_interval());
        result.values.push_back(value);
        result.interval_ids.push_back(ids ? scope_row_id(scanner, *ids) : scanner.last_interval_id());

        g_pymisha->verify_max_data_size(result.intervals.size(), "Result");
        if (ids)
            PyMisha::update_res_data_size(result.intervals.size());
    }

    return result;
}

static PMPY build_lookup_df(const LookupResult &result)
{
    size_t num_cols = 5;  // chrom, start, end, value, intervalID
    PMDataFrame df(result.intervals.size(), num_cols, "intervals");

    init_chrom_col(df, 0, true);
    df.init_col(1, "start", PMDataFrame::LONG);
    df.init_col(2, "end", PMDataFrame::LONG);
    df.init_col(3, "value", PMDataFrame::DOUBLE);
    df.init_col(4, "intervalID", PMDataFrame::LONG);

    for (size_t i = 0; i < result.intervals.size(); ++i) {
        df.val_long(i, 0, result.intervals[i].chromid);
        df.val_long(i, 1, result.intervals[i].start);
        df.val_long(i, 2, result.intervals[i].end);
        df.val_double(i, 3, result.values[i]);
        df.val_long(i, 4, result.interval_ids[i]);
    }

    return df.construct_py(true);
}

// pm_lookup(exprs, breaks_list, lookup_table, intervals, iterator, include_lowest, force_binning, config)
// The expressions, the bins of their breaks and the lookup table (flat, the first expression's bin
// varying fastest) of glookup and gtrack_lookup
struct LookupArgs {
    std::vector<std::string> exprs;
    BinsManager bins_manager;
    std::vector<double> lookup_table;

    void parse(PyObject *py_exprs, PyObject *py_breaks_list, PyObject *py_lookup_table, bool include_lowest)
    {
        std::vector<std::vector<double>> breaks_list;
        Py_ssize_t num_exprs;

        // Parse expressions
        if (!PyList_Check(py_exprs)) {
            verror("glookup expressions must be a list");
        }
        num_exprs = PyList_Size(py_exprs);
        if (num_exprs < 1) {
            verror("glookup requires at least one expression");
        }

        exprs.reserve(num_exprs);
        for (Py_ssize_t i = 0; i < num_exprs; ++i) {
            PyObject *py_expr = PyList_GetItem(py_exprs, i);
            if (!PyUnicode_Check(py_expr)) {
                verror("glookup expression %ld must be a string", i + 1);
            }
            exprs.push_back(PyUnicode_AsUTF8(py_expr));
        }

        // Parse breaks list
        if (!PyList_Check(py_breaks_list)) {
            verror("glookup breaks_list must be a list of break arrays");
        }
        Py_ssize_t num_breaks_sets = PyList_Size(py_breaks_list);
        if (num_breaks_sets != num_exprs) {
            verror("glookup requires same number of break sets as expressions");
        }

        breaks_list.reserve(num_breaks_sets);
        for (Py_ssize_t i = 0; i < num_breaks_sets; ++i) {
            PyObject *py_breaks = PyList_GetItem(py_breaks_list, i);
            std::vector<double> breaks = parse_breaks(py_breaks, "glookup");
            if (breaks.size() < 2) {
                verror("glookup breaks[%ld] must have at least 2 elements", i);
            }
            breaks_list.push_back(std::move(breaks));
        }

        // Initialize BinsManager
        bins_manager.init(breaks_list, include_lowest);

        uint64_t totalbins = bins_manager.get_total_bins();

        // Parse lookup table from numpy array
        PMPY arr_float(PyArray_FROM_OTF(py_lookup_table, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY), true);
        if (!arr_float) {
            verror("glookup lookup_table must be convertible to float array");
        }
        PyArrayObject *arr = (PyArrayObject *)(PyObject *)arr_float;
        Py_ssize_t table_size = PyArray_SIZE(arr);
        double *table_data = (double *)PyArray_DATA(arr);

        if ((uint64_t)table_size != totalbins) {
            verror("glookup lookup_table size (%ld) must match total bins (%lu)",
                   table_size, (unsigned long)totalbins);
        }

        lookup_table.assign(table_data, table_data + table_size);
    }
};

PyObject *pm_lookup(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        PyObject *py_exprs = NULL;
        PyObject *py_breaks_list = NULL;
        PyObject *py_lookup_table = NULL;
        PyObject *py_intervals = NULL;
        PyObject *py_iterator = NULL;
        int include_lowest = 0;
        int force_binning = 1;
        PyObject *py_config = NULL;

        if (!PyArg_ParseTuple(args, "OOOO|OppO", &py_exprs, &py_breaks_list,
                              &py_lookup_table, &py_intervals,
                              &py_iterator, &include_lowest, &force_binning,
                              &py_config)) {
            verror("Invalid arguments to pm_lookup");
        }

        LookupArgs lookup;
        lookup.parse(py_exprs, py_breaks_list, py_lookup_table, include_lowest != 0);
        const std::vector<std::string> &exprs = lookup.exprs;
        const BinsManager &bins_manager = lookup.bins_manager;
        const std::vector<double> &lookup_table = lookup.lookup_table;

        // Parse iterator policy
        long iterator_policy = 0;
        iterator_policy = parse_iterator_policy(py_iterator, iterator_policy, "pm_lookup");

        // Convert intervals
        std::vector<GInterval> intervals;
        convert_py_intervals(py_intervals, intervals);

        // Only when these really are the caller's scope. When the iterator is a
        // DataFrame, the Python layer has already intersected it with the scope
        // and passes the resulting BINS here with iterator_policy == -1;
        // canonicalising those would merge adjacent bins into one, which is a
        // different answer from misha's. Verified against R: a two-bin touching
        // iterator must stay two bins whatever the scope looks like.
        // R's gbintransform sorts the scope but does not merge overlaps, and
        // reports each row's intervalID as the caller's row.
        std::vector<uint64_t> orig_idx;  // sorted position -> caller's row
        if (iterator_policy != -1) {
            orig_idx.resize(intervals.size());
            for (size_t i = 0; i < orig_idx.size(); ++i)
                orig_idx[i] = i;
            std::stable_sort(orig_idx.begin(), orig_idx.end(), [&](uint64_t a, uint64_t b) {
                return intervals_compare_by_start(intervals[a], intervals[b]);
            });
            std::vector<GInterval> sorted;
            sorted.reserve(intervals.size());
            for (uint64_t i : orig_idx)
                sorted.push_back(intervals[i]);
            intervals.swap(sorted);
        }

        if (intervals.empty()) {
            Py_INCREF(Py_None);
            return Py_None;
        }

        LookupResult result;
        PMTrackExprScanner scanner;
        scanner.prepare(exprs, PMTrackExprScanner::REAL_T, iterator_policy);

        // R misha splits glookup's scope by chromosome only; a kid's scan does not call into Python
        std::vector<std::vector<SplitInterval>> plan;
        plan = plan_scan_kids("glookup", scanner, intervals, 0, iterator_policy);

        // measured: 183 to 190 bytes at 5M to 17M rows, in one process and in 4
        g_pymisha->set_record_bytes("glookup", 188, "rows", true, true);
        g_pymisha->verify_memory(estimate_fixed_bins(intervals, iterator_policy));

        // a row: start, end, intervalID, value, chromid
        if (!plan.empty() &&
            PyMisha::prepare4multitasking(plan.size(), 0, 3 * sizeof(int64_t) + sizeof(double) + sizeof(int32_t), 0, 1,
                                          known_iterator_intervals(scanner, intervals, iterator_policy))) {
            fork_kids(plan, get_progress_cb(py_config),
                      [&](int, const std::vector<GInterval> &sub, const std::vector<uint64_t> &ids) {
                LookupResult kid_result = compute_lookup(scanner, exprs.size(), sub, bins_manager, lookup_table,
                                                         force_binning != 0, &ids);
                const size_t n = kid_result.intervals.size();
                char *res = (char *)PyMisha::allocate_res(n);
                for (size_t i = 0; i < n; ++i) {
                    const GInterval &iv = kid_result.intervals[i];
                    int32_t chromid = iv.chromid;
                    memcpy(res + i * sizeof(int64_t), &iv.start, sizeof(int64_t));
                    memcpy(res + (n + i) * sizeof(int64_t), &iv.end, sizeof(int64_t));
                    memcpy(res + (2 * n + i) * sizeof(int64_t), &kid_result.interval_ids[i], sizeof(int64_t));
                    memcpy(res + (3 * n + i) * sizeof(int64_t), &kid_result.values[i], sizeof(double));
                    memcpy(res + 4 * n * sizeof(int64_t) + i * sizeof(int32_t), &chromid, sizeof(int32_t));
                }
            });

            // the kids' rows one after another, in the order of one process
            for (size_t kid = 0; kid < plan.size(); ++kid) {
                const size_t n = PyMisha::get_kid_res_size(kid);
                const char *res = (const char *)PyMisha::get_kid_res(kid);
                for (size_t i = 0; i < n; ++i) {
                    int64_t start, end;
                    uint64_t id;
                    double value;
                    int32_t chromid;
                    memcpy(&start, res + i * sizeof(int64_t), sizeof(int64_t));
                    memcpy(&end, res + (n + i) * sizeof(int64_t), sizeof(int64_t));
                    memcpy(&id, res + (2 * n + i) * sizeof(int64_t), sizeof(int64_t));
                    memcpy(&value, res + (3 * n + i) * sizeof(int64_t), sizeof(double));
                    memcpy(&chromid, res + 4 * n * sizeof(int64_t) + i * sizeof(int32_t), sizeof(int32_t));
                    result.intervals.emplace_back(chromid, start, end);
                    result.interval_ids.push_back(id);
                    result.values.push_back(value);
                }
            }
        } else {
            PyObject *progress_cb = get_progress_cb(py_config);
            if (progress_cb) {
                scanner.set_progress_callback(progress_cb);
                scanner.report_progress(false);
            }
            result = compute_lookup(scanner, exprs.size(), intervals, bins_manager, lookup_table,
                                    force_binning != 0, nullptr);
        }

        if (result.intervals.empty()) {
            Py_INCREF(Py_None);
            return Py_None;
        }

        g_pymisha->verify_max_data_size(result.intervals.size(), "Result");

        for (auto &id : result.interval_ids)  // 1-based
            if (id >= 1 && id <= orig_idx.size())
                id = orig_idx[id - 1] + 1;

        PMPY result_df = build_lookup_df(result);
        result_df.to_be_stolen();
        return (PyObject *)result_df;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

/*
 * pm_track_lookup(track, exprs, breaks_list, lookup_table, intervals, iterator, include_lowest,
 *                 force_binning, config, binsize) -> bool
 *
 * gtrack_lookup's dense track: the files of the track, written as the scope is scanned (as
 * pm_track_create_expr writes them), each bin holding the value glookup gives for it. False, with
 * nothing written, if the scan is not one of bins of binsize bp.
 */
PyObject *pm_track_lookup(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        const char *track = NULL;
        PyObject *py_exprs = NULL;
        PyObject *py_breaks_list = NULL;
        PyObject *py_lookup_table = NULL;
        PyObject *py_intervals = NULL;
        PyObject *py_iterator = NULL;
        int include_lowest = 0;
        int force_binning = 1;
        PyObject *py_config = NULL;
        long long binsize = 0;

        if (!PyArg_ParseTuple(args, "sOOOOOppOL", &track, &py_exprs, &py_breaks_list, &py_lookup_table, &py_intervals,
                              &py_iterator, &include_lowest, &force_binning, &py_config, &binsize))
            verror("Invalid arguments to pm_track_lookup");
        if (binsize <= 0)
            verror("binsize must be positive");

        LookupArgs lookup;
        lookup.parse(py_exprs, py_breaks_list, py_lookup_table, include_lowest != 0);

        long iterator_policy = parse_iterator_policy(py_iterator, 0, "pm_track_lookup");

        std::vector<GInterval> intervals;
        pymisha_track_create::scope_intervals(py_intervals, intervals);

        PMTrackExprScanner scanner;
        scanner.prepare(lookup.exprs, PMTrackExprScanner::REAL_T, iterator_policy);

        const unsigned num_exprs = lookup.exprs.size();
        const bool force = force_binning != 0;
        const bool created = pymisha_track_create::create_by_scan(
            track, scanner, intervals, py_config, "gtrack_lookup", binsize, [&](PMTrackExprScanner &s) {
                return (float)lookup_scanned_value(s, num_exprs, lookup.bins_manager, lookup.lookup_table, force);
            });

        if (created)
            Py_RETURN_TRUE;
        Py_RETURN_FALSE;
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// ---------------------------------------------------------------------------
//  gsample – streaming reservoir sampling
// ---------------------------------------------------------------------------

PyObject *pm_sample(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        PyObject *py_expr = NULL;
        PyObject *py_n = NULL;
        PyObject *py_intervals = NULL;
        PyObject *py_iterator = NULL;
        PyObject *py_config = NULL;

        if (!PyArg_ParseTuple(args, "OOO|OO", &py_expr, &py_n,
                              &py_intervals, &py_iterator, &py_config)) {
            verror("Invalid arguments to pm_sample");
        }

        if (!PyUnicode_Check(py_expr))
            verror("gsample expression must be a string");

        std::string expr = PyUnicode_AsUTF8(py_expr);

        long n = PyLong_AsLong(py_n);
        if (PyErr_Occurred()) {
            PyErr_Clear();
            verror("Number of samples must be an integer");
        }
        if (n < 1)
            verror("Number of samples must be greater than zero");

        long iterator_policy = 0;
        iterator_policy = parse_iterator_policy(py_iterator, iterator_policy, "pm_sample");

        std::vector<GInterval> intervals;
        convert_py_intervals(py_intervals, intervals);

        // Canonicalise the scope: an overlapping 1D scope must contribute each
        // base once, not once per covering interval. misha unifies here
        // (GenomeTrackSampler.cpp); pymisha did not.
        // Only when these really are the caller's scope. When the iterator is a
        // DataFrame, the Python layer has already intersected it with the scope
        // and passes the resulting BINS here with iterator_policy == -1;
        // canonicalising those would merge adjacent bins into one, which is a
        // different answer from misha's. Verified against R: a two-bin touching
        // iterator must stay two bins whatever the scope looks like.
        if (iterator_policy != -1) {
            intervals_sort(intervals);
            intervals_unify_overlaps(intervals);
        }

        if (intervals.empty()) {
            Py_INCREF(Py_None);
            return Py_None;
        }

        StreamSampler<double> sampler((uint64_t)n, true);

        PMTrackExprScanner scanner;
        std::vector<std::string> exprs = {expr};
        scanner.begin(exprs, PMTrackExprScanner::REAL_T, intervals, iterator_policy);

        // the reservoir and the array made of it
        g_pymisha->set_record_bytes("gsample", 2 * sizeof(double), "samples", false);
        const uint64_t num_values = scanner.get_iterator()->size();
        g_pymisha->verify_memory(num_values ? std::min<uint64_t>(n, num_values) : 0);

        // NaN values are sampled too, as R
        for (; !scanner.isend(); scanner.next()) {
            sampler.add(scanner.vdouble(0), pm::pm_rnd_func);
            g_pymisha->verify_memory(sampler.samples().size());
            check_interrupt();
        }

        if (sampler.samples().empty()) {
            Py_INCREF(Py_None);
            return Py_None;
        }

        // Shuffle the samples (reservoir sampler doesn't guarantee random order)
        tgs_random_shuffle(sampler.samples().begin(), sampler.samples().end(), pm::pm_rnd_func);

        // Build NumPy result array
        npy_intp dims[1] = {(npy_intp)sampler.samples().size()};
        PMPY py_result(PyArray_SimpleNew(1, dims, NPY_DOUBLE), true);
        if (!py_result)
            verror("Failed to allocate result array");

        double *result_data = (double *)PyArray_DATA((PyArrayObject *)(PyObject *)py_result);
        for (size_t i = 0; i < sampler.samples().size(); ++i) {
            result_data[i] = sampler.samples()[i];
        }

        py_result.to_be_stolen();
        return py_result;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// ---------------------------------------------------------------------------
//  gcor – correlation between expression pairs
// ---------------------------------------------------------------------------

enum class CorMethod {
    PEARSON,
    SPEARMAN,
    SPEARMAN_EXACT,
};

static CorMethod parse_cor_method(PyObject *py_method)
{
    if (!py_method || py_method == Py_None)
        return CorMethod::PEARSON;

    if (!PyUnicode_Check(py_method))
        verror("gcor method must be a string");

    std::string method = PyUnicode_AsUTF8(py_method);
    if (method == "pearson")
        return CorMethod::PEARSON;
    if (method == "spearman")
        return CorMethod::SPEARMAN;
    if (method == "spearman.exact")
        return CorMethod::SPEARMAN_EXACT;

    verror("Unsupported gcor method: %s", method.c_str());
    return CorMethod::PEARSON;
}

struct CorSummary {
    double n{0};
    double n_na{0};
    double sum1{0};
    double sum2{0};
    // Sums of (v1 - shift1), (v2 - shift2), their squares and cross product, shifted by
    // the first pair. Unshifted, sum(v^2) - sum(v)^2/n cancels catastrophically when the
    // variance is small relative to mean^2.
    double shift1{0};
    double shift2{0};
    double shifted_sum1{0};
    double shifted_sum2{0};
    double shifted_sumsq1{0};
    double shifted_sumsq2{0};
    double shifted_cross{0};

    void update(double v1, double v2) {
        if (std::isnan(v1) || std::isnan(v2)) {
            ++n_na;
        } else {
            if (!n_valid()) {
                shift1 = v1;
                shift2 = v2;
            }
            sum1 += v1;
            sum2 += v2;
            double d1 = v1 - shift1;
            double d2 = v2 - shift2;
            shifted_sum1 += d1;
            shifted_sum2 += d2;
            shifted_sumsq1 += d1 * d1;
            shifted_sumsq2 += d2 * d2;
            shifted_cross += d1 * d2;
        }
        ++n;
    }

    double n_valid() const { return n - n_na; }

    // sum((v1 - mean1)^2), sum((v2 - mean2)^2), sum((v1 - mean1)(v2 - mean2))
    double sq_dev1() const { return shifted_sumsq1 - shifted_sum1 * shifted_sum1 / n_valid(); }
    double sq_dev2() const { return shifted_sumsq2 - shifted_sum2 * shifted_sum2 / n_valid(); }
    double co_dev() const { return shifted_cross - shifted_sum1 * shifted_sum2 / n_valid(); }

    double mean1() const { return n_valid() > 0 ? sum1 / n_valid() : std::numeric_limits<double>::quiet_NaN(); }
    double mean2() const { return n_valid() > 0 ? sum2 / n_valid() : std::numeric_limits<double>::quiet_NaN(); }

    // Rounding can leave a tiny negative sum of squared deviations; NaN (from Inf values) is kept
    double var1() const {
        if (n_valid() < 2) return std::numeric_limits<double>::quiet_NaN();
        double sq_dev = sq_dev1();
        return (sq_dev < 0 ? 0 : sq_dev) / (n_valid() - 1);
    }

    double var2() const {
        if (n_valid() < 2) return std::numeric_limits<double>::quiet_NaN();
        double sq_dev = sq_dev2();
        return (sq_dev < 0 ? 0 : sq_dev) / (n_valid() - 1);
    }

    double sd1() const { return std::sqrt(var1()); }
    double sd2() const { return std::sqrt(var2()); }

    double cov() const {
        if (n_valid() < 2) return std::numeric_limits<double>::quiet_NaN();
        return co_dev() / (n_valid() - 1);
    }

    double cor() const {
        double s1 = sd1();
        double s2 = sd2();
        if (s1 > 0 && s2 > 0)
            return cov() / (s1 * s2);
        return std::numeric_limits<double>::quiet_NaN();
    }

    // Summaries of disjoint parts of the scope (multitasking)
    void merge(const CorSummary &other) {
        double nv1 = n_valid(), nv2 = other.n_valid();
        if (nv2 > 0) {
            if (!nv1) {
                shift1 = other.shift1;
                shift2 = other.shift2;
                shifted_sum1 = other.shifted_sum1;
                shifted_sum2 = other.shifted_sum2;
                shifted_sumsq1 = other.shifted_sumsq1;
                shifted_sumsq2 = other.shifted_sumsq2;
                shifted_cross = other.shifted_cross;
            } else {
                // Combine the (co)moments pairwise (Chan et al.), then store the result
                // relative to this summary's shifts
                double nv = nv1 + nv2;
                // mean2 - mean1, without forming the means themselves (they may be large)
                double delta1 = (other.shift1 - shift1) + (other.shifted_sum1 / nv2 - shifted_sum1 / nv1);
                double delta2 = (other.shift2 - shift2) + (other.shifted_sum2 / nv2 - shifted_sum2 / nv1);
                double w = nv1 * nv2 / nv;
                double m11 = sq_dev1() + other.sq_dev1() + delta1 * delta1 * w;
                double m22 = sq_dev2() + other.sq_dev2() + delta2 * delta2 * w;
                double m12 = co_dev() + other.co_dev() + delta1 * delta2 * w;
                shifted_sum1 = shifted_sum1 + other.shifted_sum1 + nv2 * (other.shift1 - shift1);
                shifted_sum2 = shifted_sum2 + other.shifted_sum2 + nv2 * (other.shift2 - shift2);
                shifted_sumsq1 = m11 + shifted_sum1 * shifted_sum1 / nv;
                shifted_sumsq2 = m22 + shifted_sum2 * shifted_sum2 / nv;
                shifted_cross = m12 + shifted_sum1 * shifted_sum2 / nv;
            }
        }
        n += other.n;
        n_na += other.n_na;
        sum1 += other.sum1;
        sum2 += other.sum2;
    }
};

struct ValuePair {
    double x;
    double y;
};

struct SpearmanSummary {
    double n{0};
    double n_na{0};
    double cor{std::numeric_limits<double>::quiet_NaN()};
};

// Compute ranks with average ties (same behavior as R rank(..., ties.method="average"))
static void compute_ranks(const std::vector<double> &values, std::vector<double> &ranks)
{
    uint64_t n = values.size();
    ranks.resize(n);

    std::vector<uint64_t> idx(n);
    for (uint64_t i = 0; i < n; ++i)
        idx[i] = i;

    std::sort(idx.begin(), idx.end(), [&values](uint64_t a, uint64_t b) {
        return values[a] < values[b];
    });

    uint64_t i = 0;
    while (i < n) {
        uint64_t j = i + 1;
        while (j < n && values[idx[j]] == values[idx[i]])
            ++j;

        double avg_rank = (i + 1 + j) / 2.0;  // 1-based ranks
        for (uint64_t k = i; k < j; ++k)
            ranks[idx[k]] = avg_rank;
        i = j;
    }
}

static double pearson_from_values(const std::vector<double> &x, const std::vector<double> &y)
{
    uint64_t n = x.size();
    if (n < 2)
        return std::numeric_limits<double>::quiet_NaN();

    // Two passes (means first), so the sums of squares do not cancel
    double mean_x = 0, mean_y = 0;
    for (uint64_t i = 0; i < n; ++i) {
        mean_x += x[i];
        mean_y += y[i];
    }
    mean_x /= n;
    mean_y /= n;

    double sq_dev_x = 0, sq_dev_y = 0, co_dev = 0;
    for (uint64_t i = 0; i < n; ++i) {
        double dx = x[i] - mean_x;
        double dy = y[i] - mean_y;
        sq_dev_x += dx * dx;
        sq_dev_y += dy * dy;
        co_dev += dx * dy;
    }

    if (!(sq_dev_x > 0) || !(sq_dev_y > 0))
        return std::numeric_limits<double>::quiet_NaN();

    return co_dev / (std::sqrt(sq_dev_x) * std::sqrt(sq_dev_y));
}

static double estimate_rank(double value, const std::vector<double> &sorted_sample, uint64_t total_count)
{
    if (sorted_sample.empty())
        return std::numeric_limits<double>::quiet_NaN();

    auto it = std::lower_bound(sorted_sample.begin(), sorted_sample.end(), value);
    uint64_t pos = (uint64_t)(it - sorted_sample.begin());
    auto upper = std::upper_bound(sorted_sample.begin(), sorted_sample.end(), value);
    uint64_t ties = (uint64_t)(upper - it);
    double scale = (double)total_count / sorted_sample.size();

    if (ties > 0) {
        double low_rank = pos * scale + 1;
        double high_rank = (pos + ties) * scale;
        return (low_rank + high_rank) / 2.0;
    }
    return pos * scale + 0.5;
}

// The scanners of a gcor pair, prepared before any kid is forked: one over both expressions, or,
// where the two cannot share an iterator (tracks of different formats), one per expression whose
// values are paired by position
struct CorPairScanners {
    std::string expr1, expr2;
    PMTrackExprScanner both, first, second;
    bool separate{false};

    CorPairScanners(const std::string &e1, const std::string &e2, long iterator_policy) : expr1(e1), expr2(e2)
    {
        // no variable of the caller, as R misha's gcor
        both.set_caller_names(false);
        first.set_caller_names(false);
        second.set_caller_names(false);
        try {
            both.prepare({expr1, expr2}, PMTrackExprScanner::REAL_T, iterator_policy);
        } catch (TGLException &) {
            if (PyErr_Occurred())  // Ctrl-C (check_interrupt): stop
                throw;
            separate = true;
            first.prepare({expr1}, PMTrackExprScanner::REAL_T, iterator_policy);
            second.prepare({expr2}, PMTrackExprScanner::REAL_T, iterator_policy);
        }
    }

    bool kid_can_scan() const { return separate ? first.kid_can_scan() && second.kid_can_scan() : both.kid_can_scan(); }

    // add(x, y) for the values of the two expressions at each iterator interval of intervals
    template <typename F>
    void scan(const std::vector<GInterval> &intervals, F &&add)
    {
        if (intervals.empty())
            return;
        if (!separate) {
            for (both.start(intervals); !both.isend(); both.next()) {
                add(both.vdouble(0), both.vdouble(1));
            }
            return;
        }

        std::vector<double> vals1, vals2;
        for (first.start(intervals); !first.isend(); first.next()) {
            vals1.push_back(first.vdouble(0));
        }
        for (second.start(intervals); !second.isend(); second.next()) {
            vals2.push_back(second.vdouble(0));
        }
        if (vals1.size() != vals2.size()) {
            verror("Expressions '%s' and '%s' produce different numbers of values (%zu vs %zu). "
                   "This can happen with mixed track types and different iterator alignments.",
                   expr1.c_str(), expr2.c_str(), vals1.size(), vals2.size());
        }
        for (size_t i = 0; i < vals1.size(); ++i)
            add(vals1[i], vals2[i]);
    }
};

static CorSummary compute_cor_pearson(CorPairScanners &scanners, const std::vector<GInterval> &intervals)
{
    CorSummary summary;
    scanners.scan(intervals, [&](double x, double y) { summary.update(x, y); });
    return summary;
}

// The value pairs of one pair of expressions, which CONFIG['max_data_size'] limits on its own, as R
// misha's gcor in one process. A kid reports its records of all the pairs: prev_records of the pairs
// before this one.
static void collect_cor_spearman_exact_pairs(CorPairScanners &scanners, const std::vector<GInterval> &intervals,
                                             std::vector<ValuePair> &pairs, uint64_t &total_bins,
                                             uint64_t prev_records = 0)
{
    pairs.clear();
    total_bins = 0;
    scanners.scan(intervals, [&](double x, double y) {
        ++total_bins;
        if (!std::isnan(x) && !std::isnan(y)) {
            pairs.push_back({x, y});
            // (a kid's pairs of all the expressions are in its memory)
            g_pymisha->verify_memory(prev_records + pairs.size());
            g_pymisha->verify_max_data_size(pairs.size(), "Result");
            if (PyMisha::is_kid())
                PyMisha::update_res_data_size(prev_records + pairs.size());
        }
    });
}

static SpearmanSummary spearman_summary_from_pairs(const std::vector<ValuePair> &pairs, uint64_t total_bins)
{
    SpearmanSummary summary;
    summary.n = total_bins;
    summary.n_na = total_bins - pairs.size();
    if (pairs.size() < 2) {
        summary.cor = std::numeric_limits<double>::quiet_NaN();
        return summary;
    }

    std::vector<double> xvals(pairs.size()), yvals(pairs.size());
    for (size_t i = 0; i < pairs.size(); ++i) {
        xvals[i] = pairs[i].x;
        yvals[i] = pairs[i].y;
    }

    std::vector<double> xranks, yranks;
    compute_ranks(xvals, xranks);
    compute_ranks(yvals, yranks);
    summary.cor = pearson_from_values(xranks, yranks);
    return summary;
}

static SpearmanSummary compute_cor_spearman_approx(CorPairScanners &scanners, const std::vector<GInterval> &intervals,
                                                   uint64_t sample_size)
{
    SpearmanSummary summary;
    if (intervals.empty())
        return summary;
    if (sample_size == 0)
        sample_size = 1;

    // The samplers grow with the values, as R misha's gcor: CONFIG['max_data_size'] follows the
    // RAM (billions of records), and reserving it up front would ask for hundreds of GB.
    StreamSampler<ValuePair> pair_sampler(sample_size);
    StreamSampler<double> x_sampler(sample_size);
    StreamSampler<double> y_sampler(sample_size);

    uint64_t non_nan = 0;

    scanners.scan(intervals, [&](double x, double y) {
        ++summary.n;
        if (std::isnan(x) || std::isnan(y))
            return;
        ++non_nan;
        pair_sampler.add({x, y}, pm::pm_rnd_func);
        x_sampler.add(x, pm::pm_rnd_func);
        y_sampler.add(y, pm::pm_rnd_func);
    });

    summary.n_na = summary.n - non_nan;
    if (non_nan < 2) {
        summary.cor = std::numeric_limits<double>::quiet_NaN();
        return summary;
    }

    std::vector<double> &xs = x_sampler.samples();
    std::vector<double> &ys = y_sampler.samples();
    std::sort(xs.begin(), xs.end());
    std::sort(ys.begin(), ys.end());

    const std::vector<ValuePair> &pairs = pair_sampler.samples();
    std::vector<double> xranks(pairs.size()), yranks(pairs.size());
    for (size_t i = 0; i < pairs.size(); ++i) {
        xranks[i] = estimate_rank(pairs[i].x, xs, non_nan);
        yranks[i] = estimate_rank(pairs[i].y, ys, non_nan);
    }

    summary.cor = pearson_from_values(xranks, yranks);
    return summary;
}

PyObject *pm_cor(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        PyObject *py_exprs = NULL;
        PyObject *py_intervals = NULL;
        PyObject *py_iterator = NULL;
        PyObject *py_method = NULL;
        PyObject *py_config = NULL;

        if (!PyArg_ParseTuple(args, "OO|OOO", &py_exprs, &py_intervals,
                              &py_iterator, &py_method, &py_config)) {
            verror("Invalid arguments to pm_cor");
        }

        // Backward compatibility with old signature: (exprs, intervals, iterator, config)
        if (!py_config && py_method && PyDict_Check(py_method)) {
            py_config = py_method;
            py_method = NULL;
        }

        // Parse expression pairs from Python list
        if (!PyList_Check(py_exprs))
            verror("gcor expressions must be a list of strings");

        Py_ssize_t num_exprs = PyList_Size(py_exprs);
        if (num_exprs < 2 || num_exprs % 2 != 0)
            verror("gcor requires an even number of expressions (pairs)");

        std::vector<std::string> exprs;
        for (Py_ssize_t i = 0; i < num_exprs; ++i) {
            PyObject *item = PyList_GetItem(py_exprs, i);
            if (!PyUnicode_Check(item))
                verror("All expressions must be strings");
            exprs.push_back(PyUnicode_AsUTF8(item));
        }

        long iterator_policy = 0;
        iterator_policy = parse_iterator_policy(py_iterator, iterator_policy, "pm_cor");
        CorMethod method = parse_cor_method(py_method);

        std::vector<GInterval> intervals;
        convert_py_intervals(py_intervals, intervals);

        // Canonicalise the scope: an overlapping 1D scope must contribute each
        // base once, not once per covering interval. misha unifies here
        // (GenomeTrackCor.cpp); pymisha did not, so the same call on the same
        // data returned inflated statistics - 40 intervals and sum 2.557778
        // where misha gave 30 and 2.337778.
        // Only when these really are the caller's scope. When the iterator is a
        // DataFrame, the Python layer has already intersected it with the scope
        // and passes the resulting BINS here with iterator_policy == -1;
        // canonicalising those would merge adjacent bins into one, which is a
        // different answer from misha's. Verified against R: a two-bin touching
        // iterator must stay two bins whatever the scope looks like.
        if (iterator_policy != -1) {
            intervals_sort(intervals);
            intervals_unify_overlaps(intervals);
        }

        size_t num_pairs = exprs.size() / 2;
        std::vector<CorSummary> summaries(num_pairs);
        std::vector<SpearmanSummary> spearman_summaries(num_pairs);

        std::vector<std::unique_ptr<CorPairScanners>> scanners;
        bool kid_can_scan = true;
        if (!intervals.empty()) {
            for (size_t p = 0; p < num_pairs; ++p) {
                scanners.push_back(std::make_unique<CorPairScanners>(exprs[p * 2], exprs[p * 2 + 1], iterator_policy));
                kid_can_scan &= scanners.back()->kid_can_scan();
            }
        }

        // R misha multitasks the Pearson and the exact Spearman correlations, splitting ranges
        // with an explicit iterator for Pearson's; a kid's scan does not call into Python
        std::vector<std::vector<SplitInterval>> plan;
        if (!intervals.empty() && kid_can_scan && method != CorMethod::SPEARMAN)
            plan = plan_kids(intervals, method == CorMethod::PEARSON && iterator_policy > 0 ? iterator_policy : 0, iterator_policy);
        if (!plan.empty()) {
            std::vector<const PMTrackExpressionVars *> vars;
            for (const auto &pair : scanners)
                for (const PMTrackExprScanner *s : {&pair->both, &pair->first, &pair->second})
                    vars.push_back(&s->get_expr_vars());
            if (!kids_can_hold_tracks(plan, vars, iterator_policy))
                plan.clear();
        }

        // "spearman.exact" holds the pairs and, for one pair of expressions at a time, their values and
        // ranks: measured 56 bytes a pair in one process and 72 in 4 at 2M to 9M pairs; the kids'
        // copies and the parent's are of all the pairs of expressions. Its approximation holds three
        // samples, 48 bytes a value while they grow, and samples from as many as fit.
        if (method == CorMethod::SPEARMAN_EXACT)
            g_pymisha->set_record_bytes("gcor", plan.empty() ? 58 : 32 + 42 / num_pairs, "value pairs", false);
        uint64_t sample_size = g_pymisha->max_sample_size(50);
        if (sample_size < 1)
            sample_size = 1;

        if (!plan.empty() && method == CorMethod::PEARSON &&
            PyMisha::prepare4multitasking(plan.size(), num_pairs * sizeof(CorSummary), 0)) {
            fork_kids(plan, nullptr, [&](int, const std::vector<GInterval> &sub, const std::vector<uint64_t> &) {
                char *res = (char *)PyMisha::allocate_res(0);
                for (size_t p = 0; p < num_pairs; ++p) {
                    CorSummary kid_summary = compute_cor_pearson(*scanners[p], sub);
                    memcpy(res + p * sizeof(CorSummary), &kid_summary, sizeof(CorSummary));
                }
            });
            // merged in kid order, as R misha merges them
            for (size_t kid = 0; kid < plan.size(); ++kid) {
                const char *res = (const char *)PyMisha::get_kid_res(kid);
                for (size_t p = 0; p < num_pairs; ++p) {
                    CorSummary kid_summary;
                    memcpy(&kid_summary, res + p * sizeof(CorSummary), sizeof(CorSummary));
                    summaries[p].merge(kid_summary);
                }
            }
        } else if (!plan.empty() && method == CorMethod::SPEARMAN_EXACT &&
                   // a kid's result: per pair, its number of bins and of value pairs; then the value
                   // pairs, which CONFIG['max_data_size'] limits per pair, as in one process and in
                   // R misha
                   PyMisha::prepare4multitasking(plan.size(), num_pairs * 2 * sizeof(uint64_t), sizeof(ValuePair), 0,
                                                 num_pairs)) {
            fork_kids(plan, nullptr, [&](int, const std::vector<GInterval> &sub, const std::vector<uint64_t> &) {
                std::vector<std::vector<ValuePair>> pairs(num_pairs);
                std::vector<uint64_t> header(num_pairs * 2);
                uint64_t num_records = 0;
                for (size_t p = 0; p < num_pairs; ++p) {
                    collect_cor_spearman_exact_pairs(*scanners[p], sub, pairs[p], header[p * 2], num_records);
                    header[p * 2 + 1] = pairs[p].size();
                    num_records += pairs[p].size();
                }
                char *res = (char *)PyMisha::allocate_res(num_records);
                memcpy(res, header.data(), header.size() * sizeof(uint64_t));
                res += header.size() * sizeof(uint64_t);
                for (size_t p = 0; p < num_pairs; ++p) {
                    if (!pairs[p].empty())
                        memcpy(res, pairs[p].data(), pairs[p].size() * sizeof(ValuePair));
                    res += pairs[p].size() * sizeof(ValuePair);
                }
            });

            std::vector<uint64_t> total_bins_per_pair(num_pairs, 0);
            std::vector<std::vector<ValuePair>> merged_pairs(num_pairs);
            for (size_t kid = 0; kid < plan.size(); ++kid) {
                const char *res = (const char *)PyMisha::get_kid_res(kid);
                std::vector<uint64_t> header(num_pairs * 2);
                memcpy(header.data(), res, header.size() * sizeof(uint64_t));
                res += header.size() * sizeof(uint64_t);
                for (size_t p = 0; p < num_pairs; ++p) {
                    total_bins_per_pair[p] += header[p * 2];
                    size_t old_size = merged_pairs[p].size();
                    merged_pairs[p].resize(old_size + header[p * 2 + 1]);
                    if (header[p * 2 + 1])
                        memcpy(merged_pairs[p].data() + old_size, res, header[p * 2 + 1] * sizeof(ValuePair));
                    res += header[p * 2 + 1] * sizeof(ValuePair);
                }
            }
            for (size_t p = 0; p < num_pairs; ++p) {
                g_pymisha->verify_max_data_size(merged_pairs[p].size(), "Result");
                spearman_summaries[p] = spearman_summary_from_pairs(merged_pairs[p], total_bins_per_pair[p]);
            }
        } else if (!intervals.empty()) {
            for (size_t p = 0; p < num_pairs; ++p) {
                if (method == CorMethod::PEARSON) {
                    summaries[p] = compute_cor_pearson(*scanners[p], intervals);
                } else if (method == CorMethod::SPEARMAN_EXACT) {
                    std::vector<ValuePair> pairs;
                    uint64_t total_bins = 0;
                    collect_cor_spearman_exact_pairs(*scanners[p], intervals, pairs, total_bins);
                    spearman_summaries[p] = spearman_summary_from_pairs(pairs, total_bins);
                } else {
                    spearman_summaries[p] = compute_cor_spearman_approx(*scanners[p], intervals, sample_size);
                }
            }
        }

        // Build result: list of dicts, one per pair.
        PMPY result(PyList_New(num_pairs), true);

        for (size_t p = 0; p < num_pairs; ++p) {
            PMPY d(PyDict_New(), true);

            auto set_d = [&](const char *key, double val) {
                PMPY v(PyFloat_FromDouble(val), true);
                PyDict_SetItemString(d, key, v);
            };

            if (method == CorMethod::PEARSON) {
                const CorSummary &s = summaries[p];
                set_d("cor", s.cor());
                set_d("cov", s.cov());
                set_d("mean1", s.mean1());
                set_d("mean2", s.mean2());
                set_d("sd1", s.sd1());
                set_d("sd2", s.sd2());
                set_d("n", s.n);
                set_d("n.na", s.n_na);
            } else {
                const SpearmanSummary &s = spearman_summaries[p];
                set_d("n", s.n);
                set_d("n.na", s.n_na);
                set_d("cor", s.cor);
            }

            d.to_be_stolen();
            PyList_SetItem(result, p, (PyObject *)d);
        }

        result.to_be_stolen();
        return result;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// -------------------------------------------------------------------
// Quad-tree C++ reader functions
// -------------------------------------------------------------------

PyObject *pm_quadtree_query_stats(PyObject *self, PyObject *args)
{
    Py_buffer pybuf;
    long long qx1, qy1, qx2, qy2;
    int is_points_int;
    long long band_d1 = 0, band_d2 = 0;
    int has_band = 0;

    // Args: buffer, x1, y1, x2, y2, is_points, has_band, band_d1, band_d2
    if (!PyArg_ParseTuple(args, "y*LLLLi|iLL",
                          &pybuf, &qx1, &qy1, &qx2, &qy2,
                          &is_points_int, &has_band, &band_d1, &band_d2)) {
        return NULL;
    }

    const char *buf = static_cast<const char *>(pybuf.buf);
    size_t len = static_cast<size_t>(pybuf.len);
    bool is_points = (is_points_int != 0);

    PyObject *result = NULL;

    try {
        // Parse file header (signature at offset 0, then num_objs, root_chunk_fpos)
        uint64_t num_objs;
        int64_t root_chunk_fpos;
        quadtree::parse_header(buf, len, num_objs, root_chunk_fpos);

        quadtree::QueryStat stat;
        if (num_objs == 0) {
            stat.occupied_area = 0;
            stat.weighted_sum = std::numeric_limits<double>::quiet_NaN();
            stat.min_val = std::numeric_limits<double>::quiet_NaN();
            stat.max_val = std::numeric_limits<double>::quiet_NaN();
        } else {
            if (has_band) {
                quadtree::DiagonalBand band(band_d1, band_d2);
                stat = quadtree::query_stats({buf, len}, is_points, root_chunk_fpos,
                                             qx1, qy1, qx2, qy2, &band);
            } else {
                stat = quadtree::query_stats({buf, len}, is_points, root_chunk_fpos,
                                             qx1, qy1, qx2, qy2);
            }
        }

        // Build result dict
        result = PyDict_New();
        if (!result) goto cleanup;

        {
            PyObject *v;
            v = PyLong_FromLongLong(stat.occupied_area);
            PyDict_SetItemString(result, "occupied_area", v);
            Py_DECREF(v);

            v = PyFloat_FromDouble(stat.weighted_sum);
            PyDict_SetItemString(result, "weighted_sum", v);
            Py_DECREF(v);

            v = PyFloat_FromDouble(stat.min_val);
            PyDict_SetItemString(result, "min_val", v);
            Py_DECREF(v);

            v = PyFloat_FromDouble(stat.max_val);
            PyDict_SetItemString(result, "max_val", v);
            Py_DECREF(v);

            v = PyLong_FromLongLong(stat.nan_area);
            PyDict_SetItemString(result, "nan_area", v);
            Py_DECREF(v);
        }
    } catch (const std::exception &e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        result = NULL;
    }

cleanup:
    PyBuffer_Release(&pybuf);
    return result;
}

PyObject *pm_quadtree_query_objects(PyObject *self, PyObject *args)
{
    Py_buffer pybuf;
    long long qx1, qy1, qx2, qy2;
    int is_points_int;
    long long band_d1 = 0, band_d2 = 0;
    int has_band = 0;

    if (!PyArg_ParseTuple(args, "y*LLLLi|iLL",
                          &pybuf, &qx1, &qy1, &qx2, &qy2,
                          &is_points_int, &has_band, &band_d1, &band_d2)) {
        return NULL;
    }

    const char *buf = static_cast<const char *>(pybuf.buf);
    size_t len = static_cast<size_t>(pybuf.len);
    bool is_points = (is_points_int != 0);

    PyObject *result = NULL;

    try {
        uint64_t num_objs;
        int64_t root_chunk_fpos;
        quadtree::parse_header(buf, len, num_objs, root_chunk_fpos);

        quadtree::QueryObjects qresult;
        if (num_objs > 0) {
            if (has_band) {
                quadtree::DiagonalBand band(band_d1, band_d2);
                qresult = quadtree::query_objects({buf, len}, is_points, root_chunk_fpos,
                                                  qx1, qy1, qx2, qy2, &band);
            } else {
                qresult = quadtree::query_objects({buf, len}, is_points, root_chunk_fpos,
                                                  qx1, qy1, qx2, qy2);
            }
        }

        // Build result dict of numpy arrays
        size_t n = qresult.ids.size();
        npy_intp dims[1] = {static_cast<npy_intp>(n)};

        result = PyDict_New();
        if (!result) goto cleanup;

        {
            // id array (uint64)
            PyObject *arr_id = pm_new_array(1, dims, NPY_UINT64);
            if (n > 0) memcpy(PyArray_DATA((PyArrayObject *)arr_id), qresult.ids.data(), n * sizeof(uint64_t));
            PyDict_SetItemString(result, "id", arr_id);
            Py_DECREF(arr_id);

            // x1 array (int64)
            PyObject *arr_x1 = pm_new_array(1, dims, NPY_INT64);
            if (n > 0) memcpy(PyArray_DATA((PyArrayObject *)arr_x1), qresult.x1s.data(), n * sizeof(int64_t));
            PyDict_SetItemString(result, "x1", arr_x1);
            Py_DECREF(arr_x1);

            // y1 array (int64)
            PyObject *arr_y1 = pm_new_array(1, dims, NPY_INT64);
            if (n > 0) memcpy(PyArray_DATA((PyArrayObject *)arr_y1), qresult.y1s.data(), n * sizeof(int64_t));
            PyDict_SetItemString(result, "y1", arr_y1);
            Py_DECREF(arr_y1);

            // x2 array (int64)
            PyObject *arr_x2 = pm_new_array(1, dims, NPY_INT64);
            if (n > 0) memcpy(PyArray_DATA((PyArrayObject *)arr_x2), qresult.x2s.data(), n * sizeof(int64_t));
            PyDict_SetItemString(result, "x2", arr_x2);
            Py_DECREF(arr_x2);

            // y2 array (int64)
            PyObject *arr_y2 = pm_new_array(1, dims, NPY_INT64);
            if (n > 0) memcpy(PyArray_DATA((PyArrayObject *)arr_y2), qresult.y2s.data(), n * sizeof(int64_t));
            PyDict_SetItemString(result, "y2", arr_y2);
            Py_DECREF(arr_y2);

            // val array (float32)
            PyObject *arr_val = pm_new_array(1, dims, NPY_FLOAT32);
            if (n > 0) memcpy(PyArray_DATA((PyArrayObject *)arr_val), qresult.vals.data(), n * sizeof(float));
            PyDict_SetItemString(result, "val", arr_val);
            Py_DECREF(arr_val);
        }
    } catch (const std::bad_alloc &) {
        PyErr_NoMemory();
        Py_CLEAR(result);
    } catch (const std::exception &e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        Py_CLEAR(result);
    }

cleanup:
    PyBuffer_Release(&pybuf);
    return result;
}

PyObject *pm_quadtree_query_stats_batch(PyObject *self, PyObject *args)
{
    Py_buffer pybuf;
    PyArrayObject *rects_arr = NULL;
    int is_points_int;
    int has_band = 0;
    long long band_d1 = 0, band_d2 = 0;

    // Args: buffer, rects_numpy(N×4 int64), is_points, has_band, band_d1, band_d2
    if (!PyArg_ParseTuple(args, "y*O!i|iLL",
                          &pybuf,
                          &PyArray_Type, &rects_arr,
                          &is_points_int,
                          &has_band, &band_d1, &band_d2)) {
        return NULL;
    }

    const char *buf = static_cast<const char *>(pybuf.buf);
    size_t len = static_cast<size_t>(pybuf.len);
    bool is_points = (is_points_int != 0);

    // Validate rects array: must be contiguous int64 with shape (N, 4)
    if (PyArray_NDIM(rects_arr) != 2 || PyArray_DIM(rects_arr, 1) != 4 ||
        PyArray_TYPE(rects_arr) != NPY_INT64 ||
        !PyArray_IS_C_CONTIGUOUS(rects_arr)) {
        PyBuffer_Release(&pybuf);
        PyErr_SetString(PyExc_ValueError,
                        "rects must be a contiguous int64 array with shape (N, 4)");
        return NULL;
    }

    size_t n = static_cast<size_t>(PyArray_DIM(rects_arr, 0));
    const int64_t *rects_data = static_cast<const int64_t *>(PyArray_DATA(rects_arr));

    PyObject *result = NULL;

    try {
        uint64_t num_objs;
        int64_t root_chunk_fpos;
        quadtree::parse_header(buf, len, num_objs, root_chunk_fpos);

        quadtree::BatchQueryStats batch;
        if (num_objs == 0 || n == 0) {
            batch.resize(n);
        } else {
            if (has_band) {
                quadtree::DiagonalBand band_obj(band_d1, band_d2);
                batch = quadtree::query_stats_batch({buf, len}, is_points,
                                                     root_chunk_fpos,
                                                     rects_data, n, &band_obj);
            } else {
                batch = quadtree::query_stats_batch({buf, len}, is_points,
                                                     root_chunk_fpos,
                                                     rects_data, n);
            }
        }

        // Build result dict of numpy arrays
        npy_intp dims[1] = {static_cast<npy_intp>(n)};
        result = PyDict_New();
        if (!result) goto batch_cleanup;

        {
            PyObject *arr_occ = PyArray_SimpleNew(1, dims, NPY_INT64);
            if (n > 0) memcpy(PyArray_DATA((PyArrayObject *)arr_occ),
                              batch.occupied_area.data(), n * sizeof(int64_t));
            PyDict_SetItemString(result, "occupied_area", arr_occ);
            Py_DECREF(arr_occ);

            PyObject *arr_ws = PyArray_SimpleNew(1, dims, NPY_FLOAT64);
            if (n > 0) memcpy(PyArray_DATA((PyArrayObject *)arr_ws),
                              batch.weighted_sum.data(), n * sizeof(double));
            PyDict_SetItemString(result, "weighted_sum", arr_ws);
            Py_DECREF(arr_ws);

            PyObject *arr_min = PyArray_SimpleNew(1, dims, NPY_FLOAT64);
            if (n > 0) memcpy(PyArray_DATA((PyArrayObject *)arr_min),
                              batch.min_val.data(), n * sizeof(double));
            PyDict_SetItemString(result, "min_val", arr_min);
            Py_DECREF(arr_min);

            PyObject *arr_max = PyArray_SimpleNew(1, dims, NPY_FLOAT64);
            if (n > 0) memcpy(PyArray_DATA((PyArrayObject *)arr_max),
                              batch.max_val.data(), n * sizeof(double));
            PyDict_SetItemString(result, "max_val", arr_max);
            Py_DECREF(arr_max);

            PyObject *arr_nan = PyArray_SimpleNew(1, dims, NPY_INT64);
            if (n > 0) memcpy(PyArray_DATA((PyArrayObject *)arr_nan),
                              batch.nan_area.data(), n * sizeof(int64_t));
            PyDict_SetItemString(result, "nan_area", arr_nan);
            Py_DECREF(arr_nan);
        }
    } catch (const std::exception &e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        result = NULL;
    }

batch_cleanup:
    PyBuffer_Release(&pybuf);
    return result;
}

//---------------------------------------------------------------------------
// pm_test_2d_iterator
//
// Test-only binding that constructs a PMTrackExpressionIntervals2DIterator
// over the supplied dict-of-arrays input and emits the intervals back as a
// dict of arrays. Used by tests/test_2d_scanner_iterator.py.
//---------------------------------------------------------------------------

static int _pm_test_2d_get_array(PyObject *dict, const char *key, PyArrayObject **out)
{
    PyObject *item = PyDict_GetItemString(dict, key);
    if (!item) {
        PyErr_Format(PyExc_KeyError, "missing key '%s' in intervals dict", key);
        return -1;
    }
    if (!PyArray_Check(item)) {
        PyErr_Format(PyExc_ValueError, "'%s' must be a numpy array", key);
        return -1;
    }
    *out = (PyArrayObject *)item;
    return 0;
}

PyObject *pm_test_2d_iterator(PyObject *self, PyObject *args)
{
  try {
    (void)self;
    PyObject *intervals_dict = NULL;
    if (!PyArg_ParseTuple(args, "O!", &PyDict_Type, &intervals_dict)) {
        return NULL;
    }

    PyArrayObject *arr_c1, *arr_s1, *arr_e1, *arr_c2, *arr_s2, *arr_e2;
    if (_pm_test_2d_get_array(intervals_dict, "chrom1", &arr_c1) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "start1", &arr_s1) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "end1",   &arr_e1) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "chrom2", &arr_c2) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "start2", &arr_s2) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "end2",   &arr_e2) < 0) return NULL;

    npy_intp n = PyArray_DIM(arr_c1, 0);
    if (PyArray_DIM(arr_s1, 0) != n || PyArray_DIM(arr_e1, 0) != n ||
        PyArray_DIM(arr_c2, 0) != n || PyArray_DIM(arr_s2, 0) != n ||
        PyArray_DIM(arr_e2, 0) != n) {
        PyErr_SetString(PyExc_ValueError,
                        "intervals arrays must all be the same length");
        return NULL;
    }

    // Materialize input as a std::vector<GInterval2D>.
    std::vector<GInterval2D> input;
    input.reserve(n);
    for (npy_intp i = 0; i < n; ++i) {
        int c1 = (int) (*(int32_t *)PyArray_GETPTR1(arr_c1, i));
        int c2 = (int) (*(int32_t *)PyArray_GETPTR1(arr_c2, i));
        int64_t s1 = *(int64_t *)PyArray_GETPTR1(arr_s1, i);
        int64_t e1 = *(int64_t *)PyArray_GETPTR1(arr_e1, i);
        int64_t s2 = *(int64_t *)PyArray_GETPTR1(arr_s2, i);
        int64_t e2 = *(int64_t *)PyArray_GETPTR1(arr_e2, i);
        input.emplace_back(c1, s1, e1, c2, s2, e2);
    }

    PMTrackExpressionIntervals2DIterator it(input);
    it.begin();

    std::vector<int>     out_c1, out_c2;
    std::vector<int64_t> out_s1, out_e1, out_s2, out_e2;
    std::vector<int64_t> out_id;
    out_c1.reserve(n); out_c2.reserve(n);
    out_s1.reserve(n); out_e1.reserve(n);
    out_s2.reserve(n); out_e2.reserve(n);
    out_id.reserve(n);

    while (!it.isend()) {
        const GInterval2D &iv = it.last_interval();
        out_c1.push_back(iv.chromid1);
        out_c2.push_back(iv.chromid2);
        out_s1.push_back(iv.start1);
        out_e1.push_back(iv.end1);
        out_s2.push_back(iv.start2);
        out_e2.push_back(iv.end2);
        out_id.push_back(static_cast<int64_t>(it.original_interval_idx()));
        it.next();
    }

    npy_intp m = static_cast<npy_intp>(out_c1.size());
    npy_intp dims[1] = {m};

    PyObject *result = PyDict_New();
    if (!result) return NULL;

    #define SET_INT32(name, vec)                                          \
        do {                                                              \
            PyObject *a = PyArray_SimpleNew(1, dims, NPY_INT32);           \
            if (m > 0) {                                                  \
                int32_t *ptr = (int32_t *)PyArray_DATA((PyArrayObject *)a);\
                for (npy_intp i = 0; i < m; ++i) ptr[i] = (vec)[i];        \
            }                                                             \
            PyDict_SetItemString(result, name, a);                        \
            Py_DECREF(a);                                                 \
        } while (0)

    #define SET_INT64(name, vec)                                          \
        do {                                                              \
            PyObject *a = PyArray_SimpleNew(1, dims, NPY_INT64);           \
            if (m > 0) memcpy(PyArray_DATA((PyArrayObject *)a),            \
                              (vec).data(), m * sizeof(int64_t));         \
            PyDict_SetItemString(result, name, a);                        \
            Py_DECREF(a);                                                 \
        } while (0)

    SET_INT32("chrom1", out_c1);
    SET_INT64("start1", out_s1);
    SET_INT64("end1",   out_e1);
    SET_INT32("chrom2", out_c2);
    SET_INT64("start2", out_s2);
    SET_INT64("end2",   out_e2);
    SET_INT64("interval_id", out_id);

    #undef SET_INT32
    #undef SET_INT64

    return result;
  } catch (TGLException &e) {
    // The iterator can verror on malformed input, and verror throws now.
    PyMisha::set_error(e.msg());
    return NULL;
  } catch (const std::bad_alloc &) {
    PyErr_SetString(PyExc_MemoryError, "Out of memory");
    return NULL;
  }
}

//---------------------------------------------------------------------------
// pm_test_fixed_rect_iterator
//
// Test-only binding that constructs a PMTrackExpressionFixedRectIterator and
// emits all grid cells back as a dict of arrays.
// Args: width (int), height (int), intervals_dict (dict of 6 numpy arrays),
//       band (None or (d1, d2) tuple).
// Returns: dict with keys chrom1/start1/end1/chrom2/start2/end2.
//---------------------------------------------------------------------------

PyObject *pm_test_fixed_rect_iterator(PyObject *self, PyObject *args)
{
    (void)self;
    long long width_l, height_l;
    PyObject *intervals_dict = NULL;
    PyObject *band_obj = NULL;
    if (!PyArg_ParseTuple(args, "LLOO",
                          &width_l, &height_l, &intervals_dict, &band_obj))
        return NULL;

    // Parse intervals dict.
    PyArrayObject *arr_c1, *arr_s1, *arr_e1, *arr_c2, *arr_s2, *arr_e2;
    if (_pm_test_2d_get_array(intervals_dict, "chrom1", &arr_c1) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "start1", &arr_s1) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "end1",   &arr_e1) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "chrom2", &arr_c2) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "start2", &arr_s2) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "end2",   &arr_e2) < 0) return NULL;

    npy_intp n = PyArray_DIM(arr_c1, 0);
    if (PyArray_DIM(arr_s1, 0) != n || PyArray_DIM(arr_e1, 0) != n ||
        PyArray_DIM(arr_c2, 0) != n || PyArray_DIM(arr_s2, 0) != n ||
        PyArray_DIM(arr_e2, 0) != n) {
        PyErr_SetString(PyExc_ValueError,
                        "intervals arrays must all be the same length");
        return NULL;
    }

    std::vector<GInterval2D> scope;
    scope.reserve(n);
    for (npy_intp i = 0; i < n; ++i) {
        int     c1 = (int)(*(int32_t *)PyArray_GETPTR1(arr_c1, i));
        int     c2 = (int)(*(int32_t *)PyArray_GETPTR1(arr_c2, i));
        int64_t s1 = *(int64_t *)PyArray_GETPTR1(arr_s1, i);
        int64_t e1 = *(int64_t *)PyArray_GETPTR1(arr_e1, i);
        int64_t s2 = *(int64_t *)PyArray_GETPTR1(arr_s2, i);
        int64_t e2 = *(int64_t *)PyArray_GETPTR1(arr_e2, i);
        scope.emplace_back(c1, s1, e1, c2, s2, e2);
    }

    // Parse optional band.
    std::unique_ptr<quadtree::DiagonalBand> band_ptr;
    if (band_obj != Py_None) {
        long long d1, d2;
        if (!PyArg_ParseTuple(band_obj, "LL", &d1, &d2))
            return NULL;
        band_ptr = std::make_unique<quadtree::DiagonalBand>(
            static_cast<int64_t>(d1), static_cast<int64_t>(d2));
    }

    // Construct and walk the iterator.
    // begin() must be called explicitly after construction (Option A contract).
    // Walk pattern: read last_interval(), push, call next().
    std::vector<int>     out_c1, out_c2;
    std::vector<int64_t> out_s1, out_e1, out_s2, out_e2;

    try {
        PMTrackExpressionFixedRectIterator it(
            static_cast<int64_t>(width_l),
            static_cast<int64_t>(height_l),
            std::move(scope),
            band_ptr.get());
        it.begin();

        while (!it.isend()) {
            const GInterval2D &iv = it.last_interval();
            out_c1.push_back(iv.chromid1);
            out_c2.push_back(iv.chromid2);
            out_s1.push_back(iv.start1);
            out_e1.push_back(iv.end1);
            out_s2.push_back(iv.start2);
            out_e2.push_back(iv.end2);
            it.next();
        }
    } catch (const std::exception &e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return NULL;
    }

    npy_intp m = static_cast<npy_intp>(out_c1.size());
    npy_intp dims[1] = {m};

    PyObject *result = PyDict_New();
    if (!result) return NULL;

    #define SET_INT32_FR(name, vec)                                           \
        do {                                                                  \
            PyObject *a = PyArray_SimpleNew(1, dims, NPY_INT32);              \
            if (m > 0) {                                                      \
                int32_t *ptr = (int32_t *)PyArray_DATA((PyArrayObject *)a);   \
                for (npy_intp i = 0; i < m; ++i) ptr[i] = (vec)[i];          \
            }                                                                 \
            PyDict_SetItemString(result, name, a);                            \
            Py_DECREF(a);                                                     \
        } while (0)

    #define SET_INT64_FR(name, vec)                                           \
        do {                                                                  \
            PyObject *a = PyArray_SimpleNew(1, dims, NPY_INT64);              \
            if (m > 0) memcpy(PyArray_DATA((PyArrayObject *)a),               \
                              (vec).data(), m * sizeof(int64_t));             \
            PyDict_SetItemString(result, name, a);                            \
            Py_DECREF(a);                                                     \
        } while (0)

    SET_INT32_FR("chrom1", out_c1);
    SET_INT64_FR("start1", out_s1);
    SET_INT64_FR("end1",   out_e1);
    SET_INT32_FR("chrom2", out_c2);
    SET_INT64_FR("start2", out_s2);
    SET_INT64_FR("end2",   out_e2);

    #undef SET_INT32_FR
    #undef SET_INT64_FR

    return result;
}

// The error of a 2D binding that may wait for kids: an exception a Python signal handler raised
// meanwhile (KeyboardInterrupt) is the one raised, not the "Command interrupted!" that follows it.
static void set_2d_error(const char *msg)
{
    if (!PyErr_Occurred())
        PyErr_SetString(PyExc_RuntimeError, msg);
}

//---------------------------------------------------------------------------
// pm_test_fixed_rect_scanner
//
// Test-only binding that drives PMTrackExpr2DScanner::run() with a
// FixedRect iterator policy over a single (track, func) var and a scope
// dict, returning a numpy double array of per-cell aggregated values.
//
// Args:
//   width        : int  - FixedRect cell width
//   height       : int  - FixedRect cell height
//   track_name   : str  - 2D track to aggregate
//   func_name    : str  - agg func ("area" / "weighted.sum" / "min" / "max" / "avg")
//   intervals    : dict of 6 numpy arrays (chrom1/start1/end1/chrom2/start2/end2)
//   band         : (int, int) | None
//
// Returns:
//   numpy double array of length num_emitted (grid cells).
//---------------------------------------------------------------------------

PyObject *pm_test_fixed_rect_scanner(PyObject *self, PyObject *args)
{
    (void)self;
    long long   width_l, height_l;
    const char *track_name, *func_name;
    PyObject   *intervals_dict = NULL;
    PyObject   *band_obj = Py_None;

    if (!PyArg_ParseTuple(args, "LLssOO",
                          &width_l, &height_l,
                          &track_name, &func_name,
                          &intervals_dict, &band_obj))
        return NULL;

    // Parse the intervals dict (same convention as pm_test_fixed_rect_iterator).
    PyArrayObject *arr_c1, *arr_s1, *arr_e1, *arr_c2, *arr_s2, *arr_e2;
    if (_pm_test_2d_get_array(intervals_dict, "chrom1", &arr_c1) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "start1", &arr_s1) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "end1",   &arr_e1) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "chrom2", &arr_c2) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "start2", &arr_s2) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "end2",   &arr_e2) < 0) return NULL;

    npy_intp n = PyArray_DIM(arr_c1, 0);
    if (PyArray_DIM(arr_s1, 0) != n || PyArray_DIM(arr_e1, 0) != n ||
        PyArray_DIM(arr_c2, 0) != n || PyArray_DIM(arr_s2, 0) != n ||
        PyArray_DIM(arr_e2, 0) != n) {
        PyErr_SetString(PyExc_ValueError,
                        "intervals arrays must all be the same length");
        return NULL;
    }

    std::vector<GInterval2D> scope;
    scope.reserve(static_cast<size_t>(n));
    for (npy_intp i = 0; i < n; ++i) {
        int     c1 = static_cast<int>(*(int32_t *)PyArray_GETPTR1(arr_c1, i));
        int     c2 = static_cast<int>(*(int32_t *)PyArray_GETPTR1(arr_c2, i));
        int64_t s1 = *(int64_t *)PyArray_GETPTR1(arr_s1, i);
        int64_t e1 = *(int64_t *)PyArray_GETPTR1(arr_e1, i);
        int64_t s2 = *(int64_t *)PyArray_GETPTR1(arr_s2, i);
        int64_t e2 = *(int64_t *)PyArray_GETPTR1(arr_e2, i);
        scope.emplace_back(c1, s1, e1, c2, s2, e2);
    }

    // Parse optional band.
    std::unique_ptr<quadtree::DiagonalBand> band_ptr;
    if (band_obj != Py_None) {
        long long d1, d2;
        if (!PyArg_ParseTuple(band_obj, "LL", &d1, &d2))
            return NULL;
        band_ptr = std::make_unique<quadtree::DiagonalBand>(
            static_cast<int64_t>(d1), static_cast<int64_t>(d2));
    }

    try {
        PMTrackExpression2DIteratorPolicy policy;
        policy.kind   = PMTrackExpression2DIteratorPolicy::K_FIXED_RECT;
        policy.width  = static_cast<int64_t>(width_l);
        policy.height = static_cast<int64_t>(height_l);

        PMTrackExpr2DScanner scanner;
        std::vector<PMTrackExpr2DScanner::VarSpec> var_specs = {
            {track_name, func_name},
        };
        scanner.run(policy, var_specs, scope, band_ptr.get());

        size_t         emit = scanner.num_emitted();
        const double  *vals = scanner.values_for_var(0);
        npy_intp       dims[1] = {static_cast<npy_intp>(emit)};
        PyObject      *arr = PyArray_SimpleNew(1, dims, NPY_DOUBLE);
        if (!arr) return NULL;
        if (emit > 0 && vals) {
            std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject *>(arr)),
                        vals, emit * sizeof(double));
        }
        return arr;
    } catch (const TGLException &e) {
        set_2d_error(e.msg());
        return NULL;
    } catch (const std::exception &e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return NULL;
    }
}

//---------------------------------------------------------------------------
// pm_test_scanner_reuse
//
// Test-only binding that calls scanner.run() TWICE on the same
// PMTrackExpr2DScanner instance to verify that state (m_vars, emitted
// intervals, counts) is correctly reset between calls.
//
// Args:
//   width        : int  - FixedRect cell width (same for both runs)
//   height       : int  - FixedRect cell height (same for both runs)
//   track_name   : str  - 2D track to aggregate
//   func_name    : str  - agg func
//   intervals1   : dict - scope for first run
//   intervals2   : dict - scope for second run
//
// Returns:
//   tuple (n1, n2, values2_list) where:
//     n1          = num_emitted() after first run
//     n2          = num_emitted() after second run
//     values2_list = list of float64 values from second run's var(0)
//
// If m_vars accumulated across calls, values_for_var(0) after the second
// run would point to the ghost first-run buffer with stale values; the
// test detects this by comparing against a fresh scanner's result.
//---------------------------------------------------------------------------

static int _parse_scope_dict(PyObject *d,
                             std::vector<GInterval2D> &out)
{
    PyArrayObject *arr_c1, *arr_s1, *arr_e1, *arr_c2, *arr_s2, *arr_e2;
    if (_pm_test_2d_get_array(d, "chrom1", &arr_c1) < 0) return -1;
    if (_pm_test_2d_get_array(d, "start1", &arr_s1) < 0) return -1;
    if (_pm_test_2d_get_array(d, "end1",   &arr_e1) < 0) return -1;
    if (_pm_test_2d_get_array(d, "chrom2", &arr_c2) < 0) return -1;
    if (_pm_test_2d_get_array(d, "start2", &arr_s2) < 0) return -1;
    if (_pm_test_2d_get_array(d, "end2",   &arr_e2) < 0) return -1;

    npy_intp n = PyArray_DIM(arr_c1, 0);
    if (PyArray_DIM(arr_s1, 0) != n || PyArray_DIM(arr_e1, 0) != n ||
        PyArray_DIM(arr_c2, 0) != n || PyArray_DIM(arr_s2, 0) != n ||
        PyArray_DIM(arr_e2, 0) != n) {
        PyErr_SetString(PyExc_ValueError,
                        "intervals arrays must all be the same length");
        return -1;
    }
    out.reserve(static_cast<size_t>(n));
    for (npy_intp i = 0; i < n; ++i) {
        int     c1 = static_cast<int>(*(int32_t *)PyArray_GETPTR1(arr_c1, i));
        int     c2 = static_cast<int>(*(int32_t *)PyArray_GETPTR1(arr_c2, i));
        int64_t s1 = *(int64_t *)PyArray_GETPTR1(arr_s1, i);
        int64_t e1 = *(int64_t *)PyArray_GETPTR1(arr_e1, i);
        int64_t s2 = *(int64_t *)PyArray_GETPTR1(arr_s2, i);
        int64_t e2 = *(int64_t *)PyArray_GETPTR1(arr_e2, i);
        out.emplace_back(c1, s1, e1, c2, s2, e2);
    }
    return 0;
}

PyObject *pm_test_scanner_reuse(PyObject *self, PyObject *args)
{
    (void)self;
    long long   width_l, height_l;
    const char *track_name, *func_name;
    PyObject   *dict1 = NULL, *dict2 = NULL;

    if (!PyArg_ParseTuple(args, "LLssOO",
                          &width_l, &height_l,
                          &track_name, &func_name,
                          &dict1, &dict2))
        return NULL;

    std::vector<GInterval2D> scope1, scope2;
    if (_parse_scope_dict(dict1, scope1) < 0) return NULL;
    if (_parse_scope_dict(dict2, scope2) < 0) return NULL;

    try {
        PMTrackExpression2DIteratorPolicy policy;
        policy.kind   = PMTrackExpression2DIteratorPolicy::K_FIXED_RECT;
        policy.width  = static_cast<int64_t>(width_l);
        policy.height = static_cast<int64_t>(height_l);

        std::vector<PMTrackExpr2DScanner::VarSpec> var_specs = {
            {track_name, func_name},
        };

        // Reuse the same scanner instance for both runs.
        PMTrackExpr2DScanner scanner;
        scanner.run(policy, var_specs, scope1, nullptr);
        size_t n1 = scanner.num_emitted();

        scanner.run(policy, var_specs, scope2, nullptr);
        size_t n2 = scanner.num_emitted();

        // Build the return value: (n1, n2, numpy_array_of_run2_values)
        const double *vals2 = scanner.values_for_var(0);
        npy_intp dims[1] = {static_cast<npy_intp>(n2)};
        PyObject *arr = PyArray_SimpleNew(1, dims, NPY_DOUBLE);
        if (!arr) return NULL;
        if (n2 > 0 && vals2) {
            std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject *>(arr)),
                        vals2, n2 * sizeof(double));
        }

        PyObject *result = PyTuple_New(3);
        if (!result) { Py_DECREF(arr); return NULL; }
        PyTuple_SET_ITEM(result, 0, PyLong_FromSize_t(n1));
        PyTuple_SET_ITEM(result, 1, PyLong_FromSize_t(n2));
        PyTuple_SET_ITEM(result, 2, arr);
        return result;
    } catch (const TGLException &e) {
        set_2d_error(e.msg());
        return NULL;
    } catch (const std::exception &e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return NULL;
    }
}

//---------------------------------------------------------------------------
// pm_test_2d_scanner
//
// Test-only binding that drives PMTrackExpr2DScanner over a single track
// and a 2D intervals input, returning a numpy double array of per-row
// aggregated values. Used by tests/test_2d_scanner_vars.py to verify
// byte-for-byte parity with the pure-Python _gextract_2d_vtrack_agg.
//
// Args:
//   track_name : str
//   intervals  : dict of 6 numpy arrays (same shape as pm_test_2d_iterator)
//   func       : str   ("area" / "weighted.sum" / "min" / "max" / "avg")
//   band       : (int, int) | None
//
// Returns:
//   numpy double array of length n.
//---------------------------------------------------------------------------

PyObject *pm_test_2d_scanner(PyObject *self, PyObject *args)
{
    (void)self;
    const char *track_name = NULL;
    PyObject   *intervals_dict = NULL;
    const char *func_name = NULL;
    PyObject   *band_obj = Py_None;

    if (!PyArg_ParseTuple(args, "sO!sO",
                          &track_name,
                          &PyDict_Type, &intervals_dict,
                          &func_name,
                          &band_obj)) {
        return NULL;
    }

    // Parse band - must be either None or a length-2 tuple/list of ints.
    bool has_band = false;
    long long band_d1 = 0, band_d2 = 0;
    if (band_obj && band_obj != Py_None) {
        PyObject *seq = PySequence_Fast(band_obj, "band must be a 2-tuple or None");
        if (!seq) return NULL;
        if (PySequence_Fast_GET_SIZE(seq) != 2) {
            Py_DECREF(seq);
            PyErr_SetString(PyExc_ValueError, "band must have length 2");
            return NULL;
        }
        band_d1 = PyLong_AsLongLong(PySequence_Fast_GET_ITEM(seq, 0));
        band_d2 = PyLong_AsLongLong(PySequence_Fast_GET_ITEM(seq, 1));
        Py_DECREF(seq);
        if (PyErr_Occurred()) return NULL;
        if (band_d1 >= band_d2) {
            PyErr_SetString(PyExc_ValueError, "band d1 must be < d2");
            return NULL;
        }
        has_band = true;
    }

    // Pull the six arrays out of the intervals dict.
    PyArrayObject *arr_c1, *arr_s1, *arr_e1, *arr_c2, *arr_s2, *arr_e2;
    if (_pm_test_2d_get_array(intervals_dict, "chrom1", &arr_c1) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "start1", &arr_s1) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "end1",   &arr_e1) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "chrom2", &arr_c2) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "start2", &arr_s2) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "end2",   &arr_e2) < 0) return NULL;

    npy_intp n = PyArray_DIM(arr_c1, 0);
    if (PyArray_DIM(arr_s1, 0) != n || PyArray_DIM(arr_e1, 0) != n ||
        PyArray_DIM(arr_c2, 0) != n || PyArray_DIM(arr_s2, 0) != n ||
        PyArray_DIM(arr_e2, 0) != n) {
        PyErr_SetString(PyExc_ValueError,
                        "intervals arrays must all be the same length");
        return NULL;
    }

    // Materialise the intervals vector.
    std::vector<GInterval2D> input;
    input.reserve(static_cast<size_t>(n));
    for (npy_intp i = 0; i < n; ++i) {
        int c1 = static_cast<int>(*(int32_t *)PyArray_GETPTR1(arr_c1, i));
        int c2 = static_cast<int>(*(int32_t *)PyArray_GETPTR1(arr_c2, i));
        int64_t s1 = *(int64_t *)PyArray_GETPTR1(arr_s1, i);
        int64_t e1 = *(int64_t *)PyArray_GETPTR1(arr_e1, i);
        int64_t s2 = *(int64_t *)PyArray_GETPTR1(arr_s2, i);
        int64_t e2 = *(int64_t *)PyArray_GETPTR1(arr_e2, i);
        input.emplace_back(c1, s1, e1, c2, s2, e2);
    }

    try {
        PMTrackExpr2DScanner scanner;
        quadtree::DiagonalBand band_obj_real;
        const quadtree::DiagonalBand *band_ptr = nullptr;
        if (has_band) {
            band_obj_real = quadtree::DiagonalBand(band_d1, band_d2);
            band_ptr = &band_obj_real;
        }
        scanner.run_single_var(track_name, func_name, input, band_ptr);

        npy_intp dims[1] = {n};
        PyObject *out = PyArray_SimpleNew(1, dims, NPY_DOUBLE);
        if (!out) return NULL;
        if (n > 0 && scanner.values()) {
            std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject *>(out)),
                        scanner.values(),
                        static_cast<size_t>(n) * sizeof(double));
        }
        return out;
    } catch (const TGLException &e) {
        set_2d_error(e.msg());
        return NULL;
    } catch (const std::exception &e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return NULL;
    }
}

// Forward declaration: defined later in this file (pm_test_cartesian_grid_iterator section).
static int _parse_1d_intervals_to_centers(
    PyObject *d,
    std::vector<PMTrackExpressionCartesianGridIterator::GridPoint> &out);

// Represent each pair by one chromosome in the whole-chromosome planner.
// Consecutive runs let the parent concatenate in serial order, even for a
// missing pair or a band that excludes all of a kid's rows.
template<class Work>
static size_t fork_pairs(const std::vector<GInterval> &pairs, size_t row_size, Work work)
{
    if (pairs.size() < 2 || PyMisha::is_kid())
        return 0;
    auto plan = plan_kids(pairs, 0, -1);
    if (plan.empty() || !PyMisha::prepare4multitasking(plan.size(), 0, row_size))
        return 0;
    // the call's progress callback, if it has one; no text on stderr otherwise
    PyObject *progress_cb = thread_progress_cb();
    fork_kids(plan, progress_cb ? progress_cb : Py_None, [&](int, const auto &, const auto &ids) {
        work(ids.front(), ids.back() + 1);
    });
    return plan.size();
}

static bool can_split_pairs(size_t n)
{
    return n > 1 && !PyMisha::is_kid() && g_pymisha->multitasking_avail() && g_pymisha->max_processes() > 1;
}

// What a row of a 2D scan of num_vars tracks and virtual tracks takes at the peak of gextract.
// Measured with a grid of 2M to 9M cells, in one process and in 4: 194 to 203 bytes with one, 200 to
// 208 with two and three expressions.
static uint64_t scanner_2d_row_bytes(size_t num_vars)
{
    return 190 + 16 * num_vars;
}

static size_t fork_scanner_2d(const PMTrackExpression2DIteratorPolicy &policy,
                              const std::vector<PMTrackExpr2DScanner::VarSpec> &vars,
                              const std::vector<GInterval2D> &scope, const quadtree::DiagonalBand *band)
{
    using Policy = PMTrackExpression2DIteratorPolicy;
    // Keep sample's single random stream, including over successive file parts.
    if (!can_split_pairs(scope.size()) ||
        std::any_of(vars.begin(), vars.end(), [](const auto &v) { return v.func == "sample"; }))
        return 0;

    // R's sort is unstable within a pair. Sort the full input once, before
    // splitting, and translate each kid's scope indices through that permutation.
    auto order = r_2d_sort_order(scope);
    if (scope[order.front()].is_same_chrom_pair(scope[order.back()]))
        return 0;
    std::vector<size_t> starts;
    std::vector<GInterval> pairs;
    double cells = 0;
    for (size_t i = 0; i < order.size(); ++i) {
        const auto &iv = scope[order[i]];
        if (!i || !iv.is_same_chrom_pair(scope[order[i - 1]])) {
            starts.push_back(i);
            pairs.emplace_back(pairs.size(), 0, 0);
        }
        if (band && band->active && iv.chromid1 != iv.chromid2)
            continue;
        pairs.back().end += std::max(iv.range1(), iv.range2());
        if (policy.kind == Policy::K_FIXED_RECT)
            cells += iv.surface() / policy.width / policy.height;
    }
    starts.push_back(order.size());
    // As for 1D bins, avoid forks for small grids. For a track iterator
    // the number of objects is unknown, so use the 1D span floor instead.
    if (g_pymisha->min_scope4process()) {
        if (policy.kind == Policy::K_INTERVALS)
            cells = policy.has_intervals ? policy.intervals.size() : scope.size();
        if (policy.kind == Policy::K_FIXED_RECT || policy.kind == Policy::K_INTERVALS) {
            if (cells <= 50000) return 0;
        } else if (total_intervals_scope(pairs) <= 500000)
            return 0;
    }

    // Sort the explicit iterator just once as well. Each kid walks only
    // the pairs in its range, preserving ties from the full permutation.
    auto iterator_order = r_2d_sort_order(policy.intervals);
    return fork_pairs(pairs, sizeof(GInterval2D) + sizeof(int64_t) + vars.size() * sizeof(double),
                      [&](size_t first, size_t last) {
        const size_t base = starts[first];
        std::vector<GInterval2D> sub;
        sub.reserve(starts[last] - base);
        for (size_t i = base; i < starts[last]; ++i)
            sub.push_back(scope[order[i]]);
        PMTrackExpr2DScanner scanner;
        if (policy.has_intervals) {
            Policy local;
            local.kind = Policy::K_INTERVALS;
            local.has_intervals = true;
            local.chromkey = policy.chromkey;
            auto before = [](const GInterval2D &a, const GInterval2D &b) {
                return std::tie(a.chromid1, a.chromid2) < std::tie(b.chromid1, b.chromid2);
            };
            auto it = std::lower_bound(iterator_order.begin(), iterator_order.end(), sub.front(),
                [&](size_t i, const GInterval2D &iv) { return before(policy.intervals[i], iv); });
            for (; it != iterator_order.end() && !before(sub.back(), policy.intervals[*it]); ++it)
                local.intervals.push_back(policy.intervals[*it]);
            scanner.run(local, vars, sub, band);
        } else {
            scanner.run(policy, vars, sub, band);
        }
        size_t n = scanner.num_emitted();
        void *ptr = PyMisha::allocate_res(n);
        if (!n) return;
        pack_data(ptr, scanner.emitted_intervals().front(), n);
        for (auto idx : scanner.emitted_scope_idx()) {
            int64_t original = order[base + idx];
            pack_data(ptr, original, 1);
        }
        for (size_t i = 0; i < vars.size(); ++i)
            pack_data(ptr, *scanner.values_for_var(i), n);
    });
}

// The arguments of pm_extract_2d_scanner
struct Scan2DArgs {
    PMTrackExpression2DIteratorPolicy          policy{};
    std::vector<GInterval2D>                   scope;
    std::vector<PMTrackExpr2DScanner::VarSpec> vars;
    PMPY                                       colnames;
    std::unique_ptr<quadtree::DiagonalBand>    band;
};

// Fills res from them; false with a Python error set if they are invalid.
static bool _parse_2d_scan(PyObject *policy_dict, PyObject *intervals_dict, PyObject *vars_list,
                           PyObject *colnames_list, PyObject *band_obj, Scan2DArgs &res)
{

    // Parse the iterator policy.
    PyObject *kind_obj = PyDict_GetItemString(policy_dict, "kind");
    if (!kind_obj) {
        PyErr_SetString(PyExc_RuntimeError, "iterator policy: missing 'kind'");
        return false;
    }
    if (!PyUnicode_Check(kind_obj)) {
        PyErr_SetString(PyExc_RuntimeError, "iterator policy: 'kind' must be a string");
        return false;
    }
    std::string kind = PyUnicode_AsUTF8(kind_obj);

    PMTrackExpression2DIteratorPolicy &policy = res.policy;
    if (kind == "fixed_rect") {
        PyObject *w = PyDict_GetItemString(policy_dict, "width");
        PyObject *h = PyDict_GetItemString(policy_dict, "height");
        if (!w || !h) {
            PyErr_SetString(PyExc_RuntimeError,
                            "FixedRect policy: missing width or height");
            return false;
        }
        policy.kind   = PMTrackExpression2DIteratorPolicy::K_FIXED_RECT;
        policy.width  = PyLong_AsLongLong(w);
        policy.height = PyLong_AsLongLong(h);
        if (PyErr_Occurred()) return false;
    } else if (kind == "track_rects") {
        PyObject *tn = PyDict_GetItemString(policy_dict, "track_name");
        if (!tn) {
            PyErr_SetString(PyExc_RuntimeError,
                            "TrackRects policy: missing track_name");
            return false;
        }
        if (!PyUnicode_Check(tn)) {
            PyErr_SetString(PyExc_RuntimeError,
                            "TrackRects policy: track_name must be a string");
            return false;
        }
        if (!g_pmdb) {
            PyErr_SetString(PyExc_RuntimeError, "Database not initialized");
            return false;
        }
        policy.kind       = PMTrackExpression2DIteratorPolicy::K_TRACK_RECTS;
        policy.track_name = PyUnicode_AsUTF8(tn);
        policy.chromkey   = &g_pmdb->chromkey();
    } else if (kind == "cartesian_grid") {
        if (!g_pmdb) {
            PyErr_SetString(PyExc_RuntimeError, "Database not initialized");
            return false;
        }
        const GenomeChromKey &chromkey = g_pmdb->chromkey();

        // Parse intervals1 (required).
        PyObject *ivd1 = PyDict_GetItemString(policy_dict, "intervals1");
        if (!ivd1) {
            PyErr_SetString(PyExc_RuntimeError, "CartesianGrid policy: missing 'intervals1'");
            return false;
        }
        std::vector<PMTrackExpressionCartesianGridIterator::GridPoint> centers1;
        if (_parse_1d_intervals_to_centers(ivd1, centers1) < 0)
            return false;

        // Parse expansion1 (required).
        PyObject *exp1_obj = PyDict_GetItemString(policy_dict, "expansion1");
        if (!exp1_obj || !PyArray_Check(exp1_obj)) {
            PyErr_SetString(PyExc_RuntimeError, "CartesianGrid policy: missing or invalid 'expansion1'");
            return false;
        }
        PyArrayObject *exp1_arr = (PyArrayObject *)exp1_obj;
        npy_intp ne1 = PyArray_DIM(exp1_arr, 0);
        std::vector<int64_t> expansion1;
        expansion1.reserve(static_cast<size_t>(ne1));
        for (npy_intp i = 0; i < ne1; ++i)
            expansion1.push_back(*(int64_t *)PyArray_GETPTR1(exp1_arr, i));
        std::sort(expansion1.begin(), expansion1.end());
        expansion1.erase(std::unique(expansion1.begin(), expansion1.end()), expansion1.end());
        if (expansion1.size() < 2) {
            PyErr_SetString(PyExc_RuntimeError, "CartesianGrid policy: expansion1 must contain at least 2 unique values");
            return false;
        }

        // Parse intervals2 (None => reuse intervals1).
        PyObject *ivd2 = PyDict_GetItemString(policy_dict, "intervals2");
        std::vector<PMTrackExpressionCartesianGridIterator::GridPoint> centers2;
        if (ivd2 == nullptr || ivd2 == Py_None) {
            centers2 = centers1;
        } else {
            if (_parse_1d_intervals_to_centers(ivd2, centers2) < 0)
                return false;
        }

        // Parse expansion2 (None => reuse expansion1).
        PyObject *exp2_obj = PyDict_GetItemString(policy_dict, "expansion2");
        std::vector<int64_t> expansion2;
        if (exp2_obj == nullptr || exp2_obj == Py_None) {
            expansion2 = expansion1;
        } else {
            if (!PyArray_Check(exp2_obj)) {
                PyErr_SetString(PyExc_RuntimeError, "CartesianGrid policy: expansion2 must be a numpy array or None");
                return false;
            }
            PyArrayObject *exp2_arr = (PyArrayObject *)exp2_obj;
            npy_intp ne2 = PyArray_DIM(exp2_arr, 0);
            expansion2.reserve(static_cast<size_t>(ne2));
            for (npy_intp i = 0; i < ne2; ++i)
                expansion2.push_back(*(int64_t *)PyArray_GETPTR1(exp2_arr, i));
            std::sort(expansion2.begin(), expansion2.end());
            expansion2.erase(std::unique(expansion2.begin(), expansion2.end()), expansion2.end());
            if (expansion2.size() < 2) {
                PyErr_SetString(PyExc_RuntimeError, "CartesianGrid policy: expansion2 must contain at least 2 unique values");
                return false;
            }
        }

        // Parse band_idx: min_band_idx and max_band_idx (both or neither).
        PyObject *min_bi_obj = PyDict_GetItemString(policy_dict, "min_band_idx");
        PyObject *max_bi_obj = PyDict_GetItemString(policy_dict, "max_band_idx");
        bool use_band_idx = false;
        int32_t min_band_idx = 0, max_band_idx = 0;
        bool min_bi_set = (min_bi_obj != nullptr && min_bi_obj != Py_None);
        bool max_bi_set = (max_bi_obj != nullptr && max_bi_obj != Py_None);
        if (min_bi_set || max_bi_set) {
            if (!min_bi_set || !max_bi_set) {
                PyErr_SetString(PyExc_RuntimeError,
                                "CartesianGrid policy: both min_band_idx and max_band_idx must be provided");
                return false;
            }
            // R semantics: band_idx only valid when intervals2 is None.
            if (ivd2 != nullptr && ivd2 != Py_None) {
                PyErr_SetString(PyExc_RuntimeError,
                                "CartesianGrid policy: band_idx filter requires intervals2=None");
                return false;
            }
            use_band_idx = true;
            min_band_idx = static_cast<int32_t>(PyLong_AsLong(min_bi_obj));
            max_band_idx = static_cast<int32_t>(PyLong_AsLong(max_bi_obj));
            if (PyErr_Occurred()) return false;
        }

        // Build corrected grid points.
        auto gp_axis0 = PMTrackExpressionCartesianGridIterator::build_grid_points(
            centers1, expansion1, chromkey);
        auto gp_axis1 = PMTrackExpressionCartesianGridIterator::build_grid_points(
            centers2, expansion2, chromkey);

        policy.kind             = PMTrackExpression2DIteratorPolicy::K_CARTESIAN_GRID;
        policy.chromkey         = &chromkey;
        policy.grid_points_axis0 = std::move(gp_axis0);
        policy.grid_points_axis1 = std::move(gp_axis1);
        policy.expansion0       = expansion1;
        policy.expansion1       = expansion2;
        policy.use_band_idx     = use_band_idx;
        policy.min_band_idx     = min_band_idx;
        policy.max_band_idx     = max_band_idx;
    } else if (kind == "intervals") {
        // Optional "intervals": the iterator intervals (a scope-like dict). Without
        // them the scope itself is the iterator.
        if (!g_pmdb) {
            PyErr_SetString(PyExc_RuntimeError, "Database not initialized");
            return false;
        }
        policy.kind = PMTrackExpression2DIteratorPolicy::K_INTERVALS;
        policy.chromkey = &g_pmdb->chromkey();
        PyObject *ivd = PyDict_GetItemString(policy_dict, "intervals");
        if (ivd && ivd != Py_None) {
            if (_parse_scope_dict(ivd, policy.intervals) < 0)
                return false;
            policy.has_intervals = true;
        }
    } else {
        PyErr_SetString(PyExc_RuntimeError,
                        ("Unknown iterator kind: " + kind).c_str());
        return false;
    }

    // Parse scope (uses the static helper added in T6).
    if (_parse_scope_dict(intervals_dict, res.scope) < 0) return false;

    // Parse vars list.
    // Accepted element formats:
    //   (track: str, func: str)                                          -- no shifts
    //   (track: str, func: str, ss1: int, es1: int, ss2: int, es2: int) -- with shifts
    //   (..., es2: int, param: float)  -- and a parameter, the percentile of "quantile"
    if (!PyList_Check(vars_list)) {
        PyErr_SetString(PyExc_TypeError, "vars_list must be a list");
        return false;
    }
    std::vector<PMTrackExpr2DScanner::VarSpec> &vars = res.vars;
    Py_ssize_t nv = PyList_Size(vars_list);
    for (Py_ssize_t i = 0; i < nv; ++i) {
        PyObject *t = PyList_GetItem(vars_list, i);
        if (!t || !PyTuple_Check(t)) {
            PyErr_SetString(PyExc_RuntimeError,
                            "vars_list element must be a tuple");
            return false;
        }
        Py_ssize_t tsz = PyTuple_Size(t);
        if (tsz != 2 && tsz != 6 && tsz != 7) {
            PyErr_SetString(PyExc_RuntimeError,
                            "vars_list element must be a 2-tuple (track, func), "
                            "6-tuple (track, func, ss1, es1, ss2, es2) "
                            "or 7-tuple (track, func, ss1, es1, ss2, es2, param)");
            return false;
        }
        PyObject *tn = PyTuple_GetItem(t, 0);
        PyObject *fn = PyTuple_GetItem(t, 1);
        if (!PyUnicode_Check(tn) || !PyUnicode_Check(fn)) {
            PyErr_SetString(PyExc_RuntimeError,
                            "vars_list (track, func) entries must be strings");
            return false;
        }
        PMTrackExpr2DScanner::VarSpec vs;
        vs.name = PyUnicode_AsUTF8(tn);
        vs.func = PyUnicode_AsUTF8(fn);
        if (tsz >= 6) {
            vs.sshift1 = PyLong_AsLongLong(PyTuple_GetItem(t, 2));
            vs.eshift1 = PyLong_AsLongLong(PyTuple_GetItem(t, 3));
            vs.sshift2 = PyLong_AsLongLong(PyTuple_GetItem(t, 4));
            vs.eshift2 = PyLong_AsLongLong(PyTuple_GetItem(t, 5));
            if (tsz == 7)
                vs.param = PyFloat_AsDouble(PyTuple_GetItem(t, 6));
            if (PyErr_Occurred()) return false;
        }
        vars.push_back(std::move(vs));
    }

    // Validate colnames length.
    if (!PyList_Check(colnames_list)) {
        PyErr_SetString(PyExc_TypeError, "colnames_list must be a list");
        return false;
    }
    Py_ssize_t nc = PyList_Size(colnames_list);
    if (static_cast<size_t>(nc) != vars.size()) {
        PyErr_SetString(PyExc_RuntimeError,
                        "colnames length does not match vars length");
        return false;
    }

    // Guard against user colnames colliding with the internal coord keys:
    static const char *RESERVED_COLNAMES[] = {
        "_chrom1", "_start1", "_end1", "_chrom2", "_start2", "_end2", "_scope_idx"
    };
    for (Py_ssize_t i = 0; i < nc; ++i) {
        PyObject *name = PyList_GetItem(colnames_list, i);
        if (!PyUnicode_Check(name)) {
            PyErr_SetString(PyExc_RuntimeError, "colnames entries must be strings");
            return false;
        }
        const char *name_cstr = PyUnicode_AsUTF8(name);
        for (const char *reserved : RESERVED_COLNAMES) {
            if (std::strcmp(name_cstr, reserved) == 0) {
                PyErr_SetString(PyExc_RuntimeError,
                                (std::string("colname '") + reserved +
                                 "' collides with an internal coord key; choose a different name")
                                    .c_str());
                return false;
            }
        }
    }

    // Parse band.
    if (band_obj != Py_None) {
        long long d1, d2;
        if (!PyArg_ParseTuple(band_obj, "LL", &d1, &d2))
            return false;
        res.band = std::make_unique<quadtree::DiagonalBand>(
            static_cast<int64_t>(d1), static_cast<int64_t>(d2));
    }
    res.colnames.assign(colnames_list, false);
    return true;
}

// The rows of a 2D scan as the dict pm_extract_2d_scanner returns: those the scanner holds, or, with
// kids, those of the kids one after another. Null with a Python error set on failure.
static PyObject *_scan_2d_rows(const PMTrackExpr2DScanner &scanner, PyObject *colnames_list, size_t kids)
{
    const Py_ssize_t nc = PyList_Size(colnames_list);
    size_t n = kids ? 0 : scanner.num_emitted();
    for (size_t k = 0; k < kids; ++k)
        n += PyMisha::get_kid_res_size(k);
    // Copy each kid's columns straight into the final NumPy arrays.
    auto each_part = [&](auto copy) {
        if (!kids) {
            if (n) copy(0, n, nullptr);
            return;
        }
        size_t offset = 0;
        for (size_t k = 0; k < kids; ++k) {
            size_t count = PyMisha::get_kid_res_size(k);
            if (count) copy(offset, count, static_cast<const char *>(PyMisha::get_kid_res(k)));
            offset += count;
        }
    };
    PyObject *result = PyDict_New();
    if (!result) return nullptr;

    // colname -> values arrays.
    for (Py_ssize_t i = 0; i < nc; ++i) {
        PyObject *name = PyList_GetItem(colnames_list, i);
        npy_intp dims[1] = {static_cast<npy_intp>(n)};
        PyObject *arr = PyArray_SimpleNew(1, dims, NPY_DOUBLE);
        if (!arr) {
            Py_DECREF(result);
            return nullptr;
        }
        each_part([&](size_t offset, size_t count, const char *part) {
            const void *src = part ? static_cast<const void *>(part + count * (
                sizeof(GInterval2D) + sizeof(int64_t) + i * sizeof(double))) : scanner.values_for_var(i);
            memcpy(PyArray_GETPTR1((PyArrayObject *)arr, offset), src, count * sizeof(double));
        });
        PyDict_SetItem(result, name, arr);
        Py_DECREF(arr);
    }

    // Coord arrays: _chrom1/_start1/_end1/_chrom2/_start2/_end2.
    npy_intp ed[1] = {static_cast<npy_intp>(n)};
    PyObject *c1 = PyArray_SimpleNew(1, ed, NPY_INT32);
    PyObject *s1 = PyArray_SimpleNew(1, ed, NPY_INT64);
    PyObject *e1 = PyArray_SimpleNew(1, ed, NPY_INT64);
    PyObject *c2 = PyArray_SimpleNew(1, ed, NPY_INT32);
    PyObject *s2 = PyArray_SimpleNew(1, ed, NPY_INT64);
    PyObject *e2 = PyArray_SimpleNew(1, ed, NPY_INT64);
    if (!c1 || !s1 || !e1 || !c2 || !s2 || !e2) {
        Py_XDECREF(c1); Py_XDECREF(s1); Py_XDECREF(e1);
        Py_XDECREF(c2); Py_XDECREF(s2); Py_XDECREF(e2);
        Py_DECREF(result);
        return nullptr;
    }
    each_part([&](size_t offset, size_t count, const char *part) {
        const auto *emitted = part ? reinterpret_cast<const GInterval2D *>(part)
                                   : scanner.emitted_intervals().data();
        for (size_t j = 0; j < count; ++j) {
            size_t k = offset + j;
            *((int32_t *)PyArray_GETPTR1((PyArrayObject *)c1, k)) =
                static_cast<int32_t>(emitted[j].chromid1);
            *((int64_t *)PyArray_GETPTR1((PyArrayObject *)s1, k)) = emitted[j].start1;
            *((int64_t *)PyArray_GETPTR1((PyArrayObject *)e1, k)) = emitted[j].end1;
            *((int32_t *)PyArray_GETPTR1((PyArrayObject *)c2, k)) =
                static_cast<int32_t>(emitted[j].chromid2);
            *((int64_t *)PyArray_GETPTR1((PyArrayObject *)s2, k)) = emitted[j].start2;
            *((int64_t *)PyArray_GETPTR1((PyArrayObject *)e2, k)) = emitted[j].end2;
        }
    });
    PyDict_SetItemString(result, "_chrom1", c1); Py_DECREF(c1);
    PyDict_SetItemString(result, "_start1", s1); Py_DECREF(s1);
    PyDict_SetItemString(result, "_end1",   e1); Py_DECREF(e1);
    PyDict_SetItemString(result, "_chrom2", c2); Py_DECREF(c2);
    PyDict_SetItemString(result, "_start2", s2); Py_DECREF(s2);
    PyDict_SetItemString(result, "_end2",   e2); Py_DECREF(e2);

    // _scope_idx: 0-based index into the scope of the scope interval of each row.
    PyObject *sidx = PyArray_SimpleNew(1, ed, NPY_INT64);
    if (!sidx) {
        Py_DECREF(result);
        return nullptr;
    }
    each_part([&](size_t offset, size_t count, const char *part) {
        const void *src = part ? static_cast<const void *>(part + count * sizeof(GInterval2D))
                               : scanner.emitted_scope_idx().data();
        memcpy(PyArray_GETPTR1((PyArrayObject *)sidx, offset), src, count * sizeof(int64_t));
    });
    PyDict_SetItemString(result, "_scope_idx", sidx); Py_DECREF(sidx);

    return result;
}

// A column of _scan_2d_rows_parts: a buffer that grows in place (realloc moves a large block
// without copying it) and is handed to a numpy array at the end.
struct GrownColumn {
    void  *data{nullptr};
    size_t item;
    int    npy_type;

    GrownColumn(size_t _item, int _npy_type) : item(_item), npy_type(_npy_type) {}
    GrownColumn(GrownColumn &&o) noexcept : data(o.data), item(o.item), npy_type(o.npy_type) { o.data = nullptr; }
    GrownColumn(const GrownColumn &) = delete;
    GrownColumn &operator=(const GrownColumn &) = delete;
    ~GrownColumn() { free(data); }

    void resize(size_t rows)
    {
        void *grown = realloc(data, std::max<size_t>(rows, 1) * item);
        if (!grown)
            throw std::bad_alloc();
        data = grown;
    }

    template <class T> T *at(size_t row) { return static_cast<T *>(data) + row; }

    // A numpy array of the first rows of the buffer, which it frees; null with a Python error set.
    PyObject *release(size_t rows)
    {
        resize(rows);
        npy_intp dims[1] = {static_cast<npy_intp>(rows)};
        PyObject *arr = PyArray_SimpleNewFromData(1, dims, npy_type, data);
        if (!arr)
            return nullptr;
        PyObject *owner = PyCapsule_New(data, nullptr, [](PyObject *capsule) { free(PyCapsule_GetPointer(capsule, nullptr)); });
        if (!owner) {
            Py_DECREF(arr);
            return nullptr;
        }
        data = nullptr;
        if (PyArray_SetBaseObject(reinterpret_cast<PyArrayObject *>(arr), owner) < 0) {
            Py_DECREF(arr);
            return nullptr;
        }
        return arr;
    }
};

// The rows of a scan that begin() started, as _scan_2d_rows gives those of run(): the scanner
// emits and evaluates them a part at a time and they are appended to the columns of the result,
// so that the emitted intervals and the values are not all held next to the arrays that are
// returned. A part is a multiple of the evaluation buffer, which keeps the batches of run().
// Null with a Python error set on failure.
static PyObject *_scan_2d_rows_parts(PMTrackExpr2DScanner &scanner, PyObject *colnames_list)
{
    const Py_ssize_t nc = PyList_Size(colnames_list);
    std::vector<GrownColumn> values;
    for (Py_ssize_t i = 0; i < nc; ++i)
        values.emplace_back(sizeof(double), NPY_DOUBLE);
    GrownColumn c1(sizeof(int32_t), NPY_INT32), s1(sizeof(int64_t), NPY_INT64), e1(sizeof(int64_t), NPY_INT64);
    GrownColumn c2(sizeof(int32_t), NPY_INT32), s2(sizeof(int64_t), NPY_INT64), e2(sizeof(int64_t), NPY_INT64);
    GrownColumn sidx(sizeof(int64_t), NPY_INT64);
    GrownColumn *coords[] = {&c1, &s1, &e1, &c2, &s2, &e2, &sidx};

    int buf = g_pymisha ? g_pymisha->eval_buf_size() : 1000;
    if (buf <= 0)
        buf = 1000;
    // parts of 16 evaluation buffers at first (a small result allocates little), then 4 times
    // as many up to about a million rows
    size_t part = (size_t)buf * 16;
    const size_t max_part = (size_t)buf * std::max<size_t>(16, ((size_t)1 << 20) / buf);
    const bool check_memory = g_pymisha && g_pymisha->memory_budget();
    size_t n = 0, cap = 0;
    while (size_t m = scanner.next_rows(part, false)) {
        if (n + m > cap) {
            cap = n + m + n / 4;
            for (auto &v : values)
                v.resize(cap);
            for (GrownColumn *c : coords)
                c->resize(cap);
        }
        for (Py_ssize_t i = 0; i < nc; ++i)
            memcpy(values[i].at<double>(n), scanner.values_for_var(i), m * sizeof(double));
        const GInterval2D *emitted = scanner.emitted_intervals().data();
        for (size_t j = 0; j < m; ++j) {
            *c1.at<int32_t>(n + j) = static_cast<int32_t>(emitted[j].chromid1);
            *s1.at<int64_t>(n + j) = emitted[j].start1;
            *e1.at<int64_t>(n + j) = emitted[j].end1;
            *c2.at<int32_t>(n + j) = static_cast<int32_t>(emitted[j].chromid2);
            *s2.at<int64_t>(n + j) = emitted[j].start2;
            *e2.at<int64_t>(n + j) = emitted[j].end2;
        }
        memcpy(sidx.at<int64_t>(n), scanner.emitted_scope_idx().data(), m * sizeof(int64_t));
        n += m;
        // under a memory limit of the job, the rows of the result are to fit in it
        if (check_memory)
            g_pymisha->verify_memory(n);
        part = std::min(part * 4, max_part);
    }

    PyObject *result = PyDict_New();
    if (!result)
        return nullptr;
    auto set = [&](PyObject *name, const char *key, GrownColumn &col) {
        PyObject *arr = col.release(n);
        if (!arr)
            return false;
        const int rc = name ? PyDict_SetItem(result, name, arr) : PyDict_SetItemString(result, key, arr);
        Py_DECREF(arr);
        return rc == 0;
    };
    bool ok = true;
    for (Py_ssize_t i = 0; ok && i < nc; ++i)
        ok = set(PyList_GetItem(colnames_list, i), nullptr, values[i]);
    static const char *const keys[] = {"_chrom1", "_start1", "_end1", "_chrom2", "_start2", "_end2", "_scope_idx"};
    for (size_t k = 0; ok && k < 7; ++k)
        ok = set(nullptr, keys[k], *coords[k]);
    if (!ok) {
        Py_DECREF(result);
        return nullptr;
    }
    return result;
}

//---------------------------------------------------------------------------
// pm_extract_2d_scanner
//
// Production binding: drives PMTrackExpr2DScanner with a polymorphic
// iterator policy.
//
// Args:
//   policy_dict    : dict  - {"kind": str, ...kind-specific params...}
//                            kind "fixed_rect"  requires "width" (int) and "height" (int)
//                            kind "track_rects" requires "track_name" (str)
//                            kinds "intervals" and "cartesian_grid"
//                            raise RuntimeError (planned for later releases)
//   intervals_dict : dict  - 2D scope as 6 numpy arrays:
//                            chrom1 (int32), start1 (int64), end1 (int64),
//                            chrom2 (int32), start2 (int64), end2 (int64)
//   vars_list      : list  - [(track_name: str, func_name: str), ...]
//   colnames_list  : list  - [str, ...] one colname per var
//   band           : tuple | None  - (d1: int, d2: int) diagonal-band filter
//
// Returns:
//   dict with one entry per colname (float64 ndarray of length num_emitted),
//   plus six coord arrays keyed _chrom1 (int32), _start1 (int64), _end1 (int64),
//   _chrom2 (int32), _start2 (int64), _end2 (int64).
//---------------------------------------------------------------------------

PyObject *pm_extract_2d_scanner(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *policy, *intervals, *vars, *colnames, *band;
    Scan2DArgs scan;
    if (!PyArg_ParseTuple(args, "OOOOO", &policy, &intervals, &vars, &colnames, &band) ||
        !_parse_2d_scan(policy, intervals, vars, colnames, band, scan))
        return nullptr;

    try {
        PyMisha pymisha;
        // An iterator of intervals and the scope take more: measured with 2M to 9M rectangles as both,
        // each giving a row, 300 bytes a row in one process and 432 to 521 in 4, whose kids copy
        // their parts; 129 of them are held when the call starts here.
        uint64_t row_bytes = scanner_2d_row_bytes(scan.vars.size());
        if (scan.policy.has_intervals)
            row_bytes = can_split_pairs(scan.scope.size()) ? row_bytes + 140 : row_bytes - 30;
        g_pymisha->set_record_bytes("gextract", row_bytes);
        if (scan.policy.has_intervals)
            g_pymisha->verify_memory(std::min(scan.policy.intervals.size(), scan.scope.size()));
        PMTrackExpr2DScanner scanner;
        size_t kids = fork_scanner_2d(scan.policy, scan.vars, scan.scope, scan.band.get());
        if (!kids) {
            scanner.begin(scan.policy, scan.vars, scan.scope, scan.band.get());
            std::vector<GInterval2D>().swap(scan.scope);    // the iterator has its own
            return _scan_2d_rows_parts(scanner, colnames);
        }
        return _scan_2d_rows(scanner, colnames, kids);
    } catch (const TGLException &e) {
        set_2d_error(e.msg());
        return nullptr;
    } catch (const std::exception &e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
}

//---------------------------------------------------------------------------
// pm_scan_2d_open / pm_scan_2d_next
//
// pm_extract_2d_scanner in one process, a part at a time, so that a caller that
// reduces the rows or writes them holds one part. pm_scan_2d_open takes its
// arguments and returns a scan. Each pm_scan_2d_next(scan, max_rows) returns the
// next max_rows rows (fewer at the end) in the same dict, or None when no row is
// left. The parts together are the rows of pm_extract_2d_scanner when max_rows is
// a multiple of CONFIG['eval_buf_size'] ("sample" draws by evaluation buffers).
//---------------------------------------------------------------------------

static const char *SCAN_2D_CAPSULE = "pymisha.Scan2D";

struct Scan2D {
    Scan2DArgs           args;
    PMTrackExpr2DScanner scanner;
};

PyObject *pm_scan_2d_open(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *policy, *intervals, *vars, *colnames, *band;
    std::unique_ptr<Scan2D> scan(new Scan2D());
    if (!PyArg_ParseTuple(args, "OOOOO", &policy, &intervals, &vars, &colnames, &band) ||
        !_parse_2d_scan(policy, intervals, vars, colnames, band, scan->args))
        return nullptr;
    try {
        PyMisha pymisha;
        scan->scanner.begin(scan->args.policy, scan->args.vars, scan->args.scope, scan->args.band.get());
        std::vector<GInterval2D>().swap(scan->args.scope);   // the iterator has its own
    } catch (const TGLException &e) {
        set_2d_error(e.msg());
        return nullptr;
    } catch (const std::exception &e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
    PyObject *res = PyCapsule_New(scan.get(), SCAN_2D_CAPSULE, [](PyObject *capsule) {
        delete static_cast<Scan2D *>(PyCapsule_GetPointer(capsule, SCAN_2D_CAPSULE));
    });
    if (res)
        scan.release();
    return res;
}

PyObject *pm_scan_2d_next(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *capsule;
    Py_ssize_t max_rows;
    if (!PyArg_ParseTuple(args, "On", &capsule, &max_rows))
        return nullptr;
    Scan2D *scan = static_cast<Scan2D *>(PyCapsule_GetPointer(capsule, SCAN_2D_CAPSULE));
    if (!scan)
        return nullptr;
    if (max_rows < 1) {
        PyErr_SetString(PyExc_ValueError, "max_rows must be positive");
        return nullptr;
    }
    try {
        PyMisha pymisha;
        check_interrupt();
        if (!scan->scanner.next_rows((size_t)max_rows, false))
            Py_RETURN_NONE;
        return _scan_2d_rows(scan->scanner, scan->args.colnames, 0);
    } catch (const TGLException &e) {
        set_2d_error(e.msg());
        return nullptr;
    } catch (const std::exception &e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
}

// The two object-query bindings already group original row indices by pair.
// Keep their visit order. For one result per query use the query count,
// for all intersecting objects use the span as with a track iterator.
template<class Keys, class Groups>
static std::vector<GInterval> query_pairs(const Keys &keys, const Groups &groups,
                                          PyArrayObject *s1 = nullptr, PyArrayObject *e1 = nullptr,
                                          PyArrayObject *s2 = nullptr, PyArrayObject *e2 = nullptr)
{
    std::vector<GInterval> pairs;
    if (can_split_pairs(keys.size())) {
        for (const auto &key : keys) {
            const auto &rows = groups.at(key);
            int64_t work = rows.size();
            if (s1) {
                work = 0;
                for (auto i : rows)
                    work += std::max(*(int64_t *)PyArray_GETPTR1(e1, i) - *(int64_t *)PyArray_GETPTR1(s1, i),
                                     *(int64_t *)PyArray_GETPTR1(e2, i) - *(int64_t *)PyArray_GETPTR1(s2, i));
            }
            pairs.emplace_back(pairs.size(), 0, work);
        }
        if (g_pymisha->min_scope4process() && total_intervals_scope(pairs) <= (s1 ? 500000 : 50000))
            pairs.clear();
    }
    return pairs;
}

template<class Scan, class... Columns>
static void collect_objects_2d(const std::vector<GInterval> &pairs, Scan &&scan, Columns &...cols)
{
    size_t kids = fork_pairs(pairs, (sizeof(typename Columns::value_type) + ...),
                             [&](size_t first, size_t last) {
        scan(first, last);
        size_t n = std::get<0>(std::tie(cols...)).size();
        void *ptr = PyMisha::allocate_res(n);
        if (n) (pack_data(ptr, cols.front(), n), ...);
    });
    if (!kids) {
        scan(0, pairs.size());
        return;
    }
    for (size_t k = 0; k < kids; ++k) {
        size_t n = PyMisha::get_kid_res_size(k);
        if (!n) continue;
        void *ptr = PyMisha::get_kid_res(k);
        auto append = [&](auto &column) {
            size_t offset = column.size();
            column.resize(offset + n);
            unpack_data(ptr, column[offset], n);
        };
        (append(cols), ...);
    }
}

//---------------------------------------------------------------------------
// pm_extract_2d
//
// Native object-enumeration path for `gextract(track, intervals)` on a 2D
// RECTS / POINTS track. Replaces the per-interval Python loop in
// pymisha.extract._gextract_2d_single.
//
// Args:
//   track_name : str           - physical 2D track name
//   intervals  : dict          - chrom1 / start1 / end1 / chrom2 / start2 / end2
//                                arrays (chromids as int32, coords as int64)
//   band       : tuple|None    - (d1, d2) diagonal-band filter, or None
//
// Returns:
//   dict-of-arrays with keys "chrom1" (int32), "start1" (int64), "end1" (int64),
//   "chrom2" (int32), "start2" (int64), "end2" (int64), "value" (float64),
//   "intervalID" (int64). Or Py_None if no rows.
//
// Python caller maps chromids back to names and assembles the DataFrame.
//---------------------------------------------------------------------------

PyObject *pm_extract_2d(PyObject *self, PyObject *args)
{
    (void)self;
    const char *track_name = NULL;
    PyObject   *intervals_dict = NULL;
    PyObject   *band_obj = Py_None;

    if (!PyArg_ParseTuple(args, "sO!O",
                          &track_name,
                          &PyDict_Type, &intervals_dict,
                          &band_obj)) {
        return NULL;
    }

    // Parse band.
    bool has_band = false;
    long long band_d1 = 0, band_d2 = 0;
    if (band_obj && band_obj != Py_None) {
        PyObject *seq = PySequence_Fast(band_obj, "band must be a 2-tuple or None");
        if (!seq) return NULL;
        if (PySequence_Fast_GET_SIZE(seq) != 2) {
            Py_DECREF(seq);
            PyErr_SetString(PyExc_ValueError, "band must have length 2");
            return NULL;
        }
        band_d1 = PyLong_AsLongLong(PySequence_Fast_GET_ITEM(seq, 0));
        band_d2 = PyLong_AsLongLong(PySequence_Fast_GET_ITEM(seq, 1));
        Py_DECREF(seq);
        if (PyErr_Occurred()) return NULL;
        if (band_d1 >= band_d2) {
            PyErr_SetString(PyExc_ValueError, "band d1 must be < d2");
            return NULL;
        }
        has_band = true;
    }

    // Pull intervals arrays.
    PyArrayObject *arr_c1, *arr_s1, *arr_e1, *arr_c2, *arr_s2, *arr_e2;
    if (_pm_test_2d_get_array(intervals_dict, "chrom1", &arr_c1) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "start1", &arr_s1) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "end1",   &arr_e1) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "chrom2", &arr_c2) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "start2", &arr_s2) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "end2",   &arr_e2) < 0) return NULL;

    npy_intp n = PyArray_DIM(arr_c1, 0);
    if (PyArray_DIM(arr_s1, 0) != n || PyArray_DIM(arr_e1, 0) != n ||
        PyArray_DIM(arr_c2, 0) != n || PyArray_DIM(arr_s2, 0) != n ||
        PyArray_DIM(arr_e2, 0) != n) {
        PyErr_SetString(PyExc_ValueError, "intervals arrays must all be the same length");
        return NULL;
    }

    // Group intervals by (chromid1, chromid2). For each group store the
    // original buffer index so we can stamp intervalID correctly later.
    struct PairKey {
        int c1, c2;
        bool operator==(const PairKey &o) const { return c1 == o.c1 && c2 == o.c2; }
    };
    struct PairKeyHash {
        size_t operator()(const PairKey &k) const noexcept {
            return (static_cast<size_t>(static_cast<uint32_t>(k.c1)) << 32) |
                   static_cast<uint32_t>(k.c2);
        }
    };

    std::unordered_map<PairKey, std::vector<int64_t>, PairKeyHash> by_pair;
    by_pair.reserve(32);
    for (npy_intp i = 0; i < n; ++i) {
        PairKey key{
            static_cast<int>(*(int32_t *)PyArray_GETPTR1(arr_c1, i)),
            static_cast<int>(*(int32_t *)PyArray_GETPTR1(arr_c2, i)),
        };
        by_pair[key].push_back(static_cast<int64_t>(i));
    }

    // Output accumulators.
    std::vector<int32_t> out_c1, out_c2;
    std::vector<int64_t> out_s1, out_e1, out_s2, out_e2;
    std::vector<double>  out_val;
    std::vector<int64_t> out_id;

    quadtree::DiagonalBand band_real;
    const quadtree::DiagonalBand *band_ptr = nullptr;
    if (has_band) {
        band_real = quadtree::DiagonalBand(band_d1, band_d2);
        band_ptr = &band_real;
    }

    try {
        PyMisha pymisha;
        // measured: 194 to 202 bytes at 4M to 18M objects, in one process and in 4
        g_pymisha->set_record_bytes("gextract", 200);
        PMGenomeTrack2D track;
        track.init(track_name);  // throws on bad / non-2D / non-RECTS-POINTS

        std::vector<PairKey> keys;
        for (const auto &kv : by_pair)
            keys.push_back(kv.first);
        auto scan = [&](size_t first, size_t last) {
            for (size_t i = first; i < last; ++i) {
                const auto &key = keys[i];
                const auto &idxs = by_pair.at(key);

                bool have_data = track.set_chrom_pair(key.c1, key.c2);
                if (!have_data) continue;

                const bool is_points = track.is_points();

                for (int64_t orig_idx : idxs) {
                    int64_t s1 = *(int64_t *)PyArray_GETPTR1(arr_s1, orig_idx);
                    int64_t e1 = *(int64_t *)PyArray_GETPTR1(arr_e1, orig_idx);
                    int64_t s2 = *(int64_t *)PyArray_GETPTR1(arr_s2, orig_idx);
                    int64_t e2 = *(int64_t *)PyArray_GETPTR1(arr_e2, orig_idx);

                    quadtree::QueryObjects qresult =
                        track.query_objects(s1, s2, e1, e2, band_ptr);

                    size_t m = qresult.ids.size();
                    for (size_t j = 0; j < m; ++j) {
                        out_c1.push_back(static_cast<int32_t>(key.c1));
                        out_c2.push_back(static_cast<int32_t>(key.c2));
                        if (is_points) {
                            // POINTS: x1==x2-1==x, y1==y2-1==y (the Python path
                            // returns end = x+1 and end = y+1).
                            out_s1.push_back(qresult.x1s[j]);
                            out_e1.push_back(qresult.x1s[j] + 1);
                            out_s2.push_back(qresult.y1s[j]);
                            out_e2.push_back(qresult.y1s[j] + 1);
                        } else {
                            out_s1.push_back(qresult.x1s[j]);
                            out_e1.push_back(qresult.x2s[j]);
                            out_s2.push_back(qresult.y1s[j]);
                            out_e2.push_back(qresult.y2s[j]);
                        }
                        out_val.push_back(static_cast<double>(qresult.vals[j]));
                        out_id.push_back(orig_idx);
                    }
                    g_pymisha->verify_memory(out_id.size());
                    if (PyMisha::is_kid() && g_pymisha->memory_budget())
                        PyMisha::report_res_data_size(out_id.size());
                }
            }
        };
        auto pairs = query_pairs(keys, by_pair, arr_s1, arr_e1, arr_s2, arr_e2);
        if (pairs.empty())
            scan(0, keys.size());
        else
            collect_objects_2d(pairs, scan, out_c1, out_c2, out_s1, out_e1, out_s2, out_e2, out_id, out_val);
    } catch (const TGLException &e) {
        set_2d_error(e.msg());
        return NULL;
    } catch (const std::exception &e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return NULL;
    }

    if (out_c1.empty()) {
        Py_RETURN_NONE;
    }

    npy_intp out_n = static_cast<npy_intp>(out_c1.size());
    npy_intp dims[1] = {out_n};

    PyObject *result = PyDict_New();
    if (!result) return NULL;

    auto set_int32 = [&](const char *name, const std::vector<int32_t> &v) {
        PyObject *a = pm_new_array(1, dims, NPY_INT32);
        std::memcpy(PyArray_DATA((PyArrayObject *)a), v.data(), out_n * sizeof(int32_t));
        PyDict_SetItemString(result, name, a);
        Py_DECREF(a);
    };
    auto set_int64 = [&](const char *name, const std::vector<int64_t> &v) {
        PyObject *a = pm_new_array(1, dims, NPY_INT64);
        std::memcpy(PyArray_DATA((PyArrayObject *)a), v.data(), out_n * sizeof(int64_t));
        PyDict_SetItemString(result, name, a);
        Py_DECREF(a);
    };
    auto set_f64 = [&](const char *name, const std::vector<double> &v) {
        PyObject *a = pm_new_array(1, dims, NPY_FLOAT64);
        std::memcpy(PyArray_DATA((PyArrayObject *)a), v.data(), out_n * sizeof(double));
        PyDict_SetItemString(result, name, a);
        Py_DECREF(a);
    };

    try {
        set_int32("chrom1", out_c1);
        set_int64("start1", out_s1);
        set_int64("end1",   out_e1);
        set_int32("chrom2", out_c2);
        set_int64("start2", out_s2);
        set_int64("end2",   out_e2);
        set_f64  ("value",  out_val);
        set_int64("intervalID", out_id);
    } catch (const std::bad_alloc &) {
        Py_DECREF(result);
        return PyErr_NoMemory();
    }

    return result;
}

//---------------------------------------------------------------------------
// pm_extract_2d_objects
//
// Native object-level reduction path for the 2D vtrack object funcs
// (exists / size / first / last / sample / quantile). One row per input interval.
// Replaces the per-interval Python loop in
// pymisha.extract._gextract_2d_vtrack_objects.
//
// Args:
//   track_name : str           - physical 2D track name (RECTS / POINTS)
//   intervals  : dict          - chrom1 / start1 / end1 / chrom2 / start2 / end2
//                                arrays (chromids as int32, coords as int64)
//   band       : tuple|None    - (d1, d2) diagonal-band filter, or None
//   func       : str           - "exists" | "size" | "first" | "last" | "sample" | "quantile"
//   seed       : int           - unused: "sample" draws as every other random draw
//                                (pm::pm_rnd_func, seeded from numpy's generator)
//   percentile : float         - of "quantile" (optional)
//
// Returns:
//   dict {"value": np.ndarray[n] of float64}
//
// Defaults when no object intersects an interval:
//   exists / size : 0.0
//   first / last / sample / quantile : NaN
//---------------------------------------------------------------------------

PyObject *pm_extract_2d_objects(PyObject *self, PyObject *args)
{
    (void)self;
    const char *track_name = NULL;
    PyObject   *intervals_dict = NULL;
    PyObject   *band_obj = Py_None;
    const char *func_str = NULL;
    long long   seed = 60427;
    double      percentile = 0.5;

    if (!PyArg_ParseTuple(args, "sO!OsL|d",
                          &track_name,
                          &PyDict_Type, &intervals_dict,
                          &band_obj,
                          &func_str,
                          &seed,
                          &percentile)) {
        return NULL;
    }

    // Parse func.
    enum ObjFunc { F_EXISTS, F_SIZE, F_FIRST, F_LAST, F_SAMPLE, F_QUANTILE };
    ObjFunc func;
    if      (strcmp(func_str, "exists") == 0) func = F_EXISTS;
    else if (strcmp(func_str, "size")   == 0) func = F_SIZE;
    else if (strcmp(func_str, "first")  == 0) func = F_FIRST;
    else if (strcmp(func_str, "last")   == 0) func = F_LAST;
    else if (strcmp(func_str, "sample") == 0) func = F_SAMPLE;
    else if (strcmp(func_str, "quantile") == 0) func = F_QUANTILE;
    else {
        PyErr_Format(PyExc_ValueError,
                     "pm_extract_2d_objects: unknown func '%s' (expected one of "
                     "exists/size/first/last/sample/quantile)", func_str);
        return NULL;
    }

    // Parse band.
    bool has_band = false;
    long long band_d1 = 0, band_d2 = 0;
    if (band_obj && band_obj != Py_None) {
        PyObject *seq = PySequence_Fast(band_obj, "band must be a 2-tuple or None");
        if (!seq) return NULL;
        if (PySequence_Fast_GET_SIZE(seq) != 2) {
            Py_DECREF(seq);
            PyErr_SetString(PyExc_ValueError, "band must have length 2");
            return NULL;
        }
        band_d1 = PyLong_AsLongLong(PySequence_Fast_GET_ITEM(seq, 0));
        band_d2 = PyLong_AsLongLong(PySequence_Fast_GET_ITEM(seq, 1));
        Py_DECREF(seq);
        if (PyErr_Occurred()) return NULL;
        if (band_d1 >= band_d2) {
            PyErr_SetString(PyExc_ValueError, "band d1 must be < d2");
            return NULL;
        }
        has_band = true;
    }

    // Pull intervals arrays.
    PyArrayObject *arr_c1, *arr_s1, *arr_e1, *arr_c2, *arr_s2, *arr_e2;
    if (_pm_test_2d_get_array(intervals_dict, "chrom1", &arr_c1) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "start1", &arr_s1) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "end1",   &arr_e1) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "chrom2", &arr_c2) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "start2", &arr_s2) < 0) return NULL;
    if (_pm_test_2d_get_array(intervals_dict, "end2",   &arr_e2) < 0) return NULL;

    npy_intp n = PyArray_DIM(arr_c1, 0);
    if (PyArray_DIM(arr_s1, 0) != n || PyArray_DIM(arr_e1, 0) != n ||
        PyArray_DIM(arr_c2, 0) != n || PyArray_DIM(arr_s2, 0) != n ||
        PyArray_DIM(arr_e2, 0) != n) {
        PyErr_SetString(PyExc_ValueError,
                        "pm_extract_2d_objects: intervals arrays must all be the same length");
        return NULL;
    }

    // Default values per func (exists/size -> 0, the others -> NaN).
    double default_val = (func == F_EXISTS || func == F_SIZE)
        ? 0.0
        : std::numeric_limits<double>::quiet_NaN();

    // Output values, length n, initialized to default.
    npy_intp dims[1] = {n};
    PyObject *out_arr = PyArray_SimpleNew(1, dims, NPY_FLOAT64);
    if (!out_arr) return NULL;
    double *out = (double *)PyArray_DATA((PyArrayObject *)out_arr);
    for (npy_intp i = 0; i < n; ++i) out[i] = default_val;

    // Empty input -> return empty result.
    if (n == 0) {
        PyObject *result = PyDict_New();
        if (!result) { Py_DECREF(out_arr); return NULL; }
        PyDict_SetItemString(result, "value", out_arr);
        Py_DECREF(out_arr);
        return result;
    }

    // Group intervals by (chromid1, chromid2).
    struct PairKey2 {
        int c1, c2;
        bool operator==(const PairKey2 &o) const { return c1 == o.c1 && c2 == o.c2; }
    };
    struct PairKey2Hash {
        size_t operator()(const PairKey2 &k) const noexcept {
            return (static_cast<size_t>(static_cast<uint32_t>(k.c1)) << 32) |
                   static_cast<uint32_t>(k.c2);
        }
    };

    std::unordered_map<PairKey2, std::vector<int64_t>, PairKey2Hash> by_pair;
    by_pair.reserve(32);
    for (npy_intp i = 0; i < n; ++i) {
        PairKey2 key{
            static_cast<int>(*(int32_t *)PyArray_GETPTR1(arr_c1, i)),
            static_cast<int>(*(int32_t *)PyArray_GETPTR1(arr_c2, i)),
        };
        by_pair[key].push_back(static_cast<int64_t>(i));
    }

    quadtree::DiagonalBand band_real;
    const quadtree::DiagonalBand *band_ptr = nullptr;
    if (has_band) {
        band_real = quadtree::DiagonalBand(band_d1, band_d2);
        band_ptr = &band_real;
    }

    // "sample" draws through pm::pm_rnd_func
    (void)seed;

    try {
        PyMisha pymisha;
        PMGenomeTrack2D track;
        track.init(track_name);

        // Visit the pairs in chrom order, not hash order: the sample draws
        // follow the visit order, which must not depend on the C++ library.
        std::vector<PairKey2> keys;
        keys.reserve(by_pair.size());
        for (const auto &kv : by_pair)
            keys.push_back(kv.first);
        std::sort(keys.begin(), keys.end(), [](const PairKey2 &a, const PairKey2 &b) {
            return a.c1 != b.c1 ? a.c1 < b.c1 : a.c2 < b.c2;
        });

        auto visit = [&](size_t first, size_t last, auto process) {
            for (size_t i = first; i < last; ++i)
                for (auto idx : by_pair.at(keys[i]))
                    process(keys[i], idx);
        };
        // an object a query finds, with the set of the ids it has seen (computed); a query's objects are held
        // in each process
        g_pymisha->set_record_bytes("gextract", 130, "objects of a query", false);
        StreamPercentiler<float> sp(g_pymisha->max_window_sample(),
                                    PyMisha::QUANTILE_EDGE_DATA_SIZE,
                                    PyMisha::QUANTILE_EDGE_DATA_SIZE);
        auto query = [&](const PairKey2 &key, int64_t orig_idx) {
            if (!track.set_chrom_pair(key.c1, key.c2)) return default_val;
            int64_t s1 = *(int64_t *)PyArray_GETPTR1(arr_s1, orig_idx);
            int64_t e1 = *(int64_t *)PyArray_GETPTR1(arr_e1, orig_idx);
            int64_t s2 = *(int64_t *)PyArray_GETPTR1(arr_s2, orig_idx);
            int64_t e2 = *(int64_t *)PyArray_GETPTR1(arr_e2, orig_idx);
            if (func == F_QUANTILE)
                return static_cast<double>(track.quantile(s1, s2, e1, e2, band_ptr, percentile, sp));
            quadtree::QueryObjects qresult =
                track.query_objects(s1, s2, e1, e2, band_ptr);
            size_t m = qresult.ids.size();
            switch (func) {
            case F_EXISTS: return m ? 1.0 : 0.0;
            case F_SIZE: return static_cast<double>(m);
            case F_FIRST: return m ? qresult.vals.front() : default_val;
            case F_LAST: return m ? qresult.vals.back() : default_val;
            case F_SAMPLE:
                if (m) {
                    size_t pick = std::min((size_t)(pm::pm_rnd_func() * m), m - 1);
                    return static_cast<double>(qresult.vals[pick]);
                }
                break;
            case F_QUANTILE:
                break;      // above
            }
            return default_val;
        };
        auto pairs = query_pairs(keys, by_pair);
        if (pairs.empty() || func == F_SAMPLE) {
            visit(0, keys.size(), [&](const auto &key, auto idx) { out[idx] = query(key, idx); });
        } else {
            std::vector<int64_t> ids;
            std::vector<double> values;
            collect_objects_2d(pairs, [&](size_t first, size_t last) {
                visit(first, last, [&](const auto &key, auto idx) {
                    ids.push_back(idx);
                    values.push_back(query(key, idx));
                });
            }, ids, values);
            for (size_t i = 0; i < ids.size(); ++i)
                out[ids[i]] = values[i];
        }
    } catch (const TGLException &e) {
        Py_DECREF(out_arr);
        set_2d_error(e.msg());
        return NULL;
    } catch (const std::exception &e) {
        Py_DECREF(out_arr);
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return NULL;
    }

    PyObject *result = PyDict_New();
    if (!result) { Py_DECREF(out_arr); return NULL; }
    PyDict_SetItemString(result, "value", out_arr);
    Py_DECREF(out_arr);
    return result;
}

//---------------------------------------------------------------------------
// pm_test_track_rects_iterator
//
// Test-only binding that constructs a PMTrackExpressionTrackRectsIterator
// and collects all emitted (track_object x scope_rect) intersections.
//
// Args:
//   track_name   : str  - 2D RECTS or POINTS track name
//   intervals    : dict of 6 numpy arrays (chrom1/start1/end1/chrom2/start2/end2)
//   band         : (int, int) | None
//
// Returns: dict with keys chrom1/start1/end1/chrom2/start2/end2 (numpy arrays).
//---------------------------------------------------------------------------

PyObject *pm_test_track_rects_iterator(PyObject *self, PyObject *args)
{
    (void)self;
    const char *track_name = nullptr;
    PyObject   *intervals_dict = nullptr;
    PyObject   *band_obj = Py_None;

    if (!PyArg_ParseTuple(args, "sOO", &track_name, &intervals_dict, &band_obj))
        return nullptr;

    // Parse scope dict.
    std::vector<GInterval2D> scope;
    if (_parse_scope_dict(intervals_dict, scope) < 0) return nullptr;

    // Parse optional band.
    std::unique_ptr<quadtree::DiagonalBand> band_ptr;
    if (band_obj != Py_None) {
        long long d1, d2;
        if (!PyArg_ParseTuple(band_obj, "LL", &d1, &d2))
            return nullptr;
        band_ptr = std::make_unique<quadtree::DiagonalBand>(
            static_cast<int64_t>(d1), static_cast<int64_t>(d2));
    }

    std::vector<int>     out_c1, out_c2;
    std::vector<int64_t> out_s1, out_e1, out_s2, out_e2;

    try {
        if (!g_pmdb)
            throw std::runtime_error("Database not initialized");

        const GenomeChromKey &chromkey = g_pmdb->chromkey();

        PMTrackExpressionTrackRectsIterator it(
            track_name,
            std::move(scope),
            chromkey,
            band_ptr.get());
        it.begin();

        while (!it.isend()) {
            const GInterval2D &iv = it.last_interval();
            out_c1.push_back(iv.chromid1);
            out_c2.push_back(iv.chromid2);
            out_s1.push_back(iv.start1);
            out_e1.push_back(iv.end1);
            out_s2.push_back(iv.start2);
            out_e2.push_back(iv.end2);
            it.next();
        }
    } catch (const TGLException &e) {
        PyErr_SetString(PyExc_RuntimeError, e.msg());
        return nullptr;
    } catch (const std::exception &e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }

    npy_intp m = static_cast<npy_intp>(out_c1.size());
    npy_intp dims[1] = {m};

    PyObject *result = PyDict_New();
    if (!result) return nullptr;

    #define SET_INT32_TRI(name, vec)                                          \
        do {                                                                  \
            PyObject *a = PyArray_SimpleNew(1, dims, NPY_INT32);              \
            if (!a) { Py_DECREF(result); return nullptr; }                    \
            if (m > 0) {                                                      \
                int32_t *ptr = (int32_t *)PyArray_DATA((PyArrayObject *)a);   \
                for (npy_intp i = 0; i < m; ++i) ptr[i] = (vec)[i];          \
            }                                                                 \
            PyDict_SetItemString(result, name, a);                            \
            Py_DECREF(a);                                                     \
        } while (0)

    #define SET_INT64_TRI(name, vec)                                          \
        do {                                                                  \
            PyObject *a = PyArray_SimpleNew(1, dims, NPY_INT64);              \
            if (!a) { Py_DECREF(result); return nullptr; }                    \
            if (m > 0)                                                        \
                memcpy(PyArray_DATA((PyArrayObject *)a),                      \
                       (vec).data(), m * sizeof(int64_t));                    \
            PyDict_SetItemString(result, name, a);                            \
            Py_DECREF(a);                                                     \
        } while (0)

    SET_INT32_TRI("chrom1", out_c1);
    SET_INT64_TRI("start1", out_s1);
    SET_INT64_TRI("end1",   out_e1);
    SET_INT32_TRI("chrom2", out_c2);
    SET_INT64_TRI("start2", out_s2);
    SET_INT64_TRI("end2",   out_e2);

    #undef SET_INT32_TRI
    #undef SET_INT64_TRI

    return result;
}

// Test-only: pm_test_track_rects_whole_pair(flag) makes the iterators over a 2D
// track read all the objects of each chromosome pair (flag true) or only the part
// the scope of the pair reaches (false, the default); returns the previous setting.
// Forked processes inherit it.
PyObject *pm_test_track_rects_whole_pair(PyObject *self, PyObject *args)
{
    (void)self;
    int whole_pair;
    if (!PyArg_ParseTuple(args, "p", &whole_pair))
        return nullptr;
    return PyBool_FromLong(PMTrackExpressionTrackRectsIterator::set_whole_pair_query(whole_pair != 0));
}

//---------------------------------------------------------------------------
// pm_test_cartesian_grid_iterator
//
// Test-only binding: construct a CartesianGridIterator and return all emitted
// 2D intervals as a 6-array dict.
//
// Args:
//   intervals1_dict  : dict {chrom: int32[N], start: int64[N], end: int64[N]}
//   expansion1       : int64 numpy array (at least 2 unique values)
//   intervals2_dict  : dict or None  (None => reuse intervals1)
//   expansion2       : int64 numpy array or None  (None => reuse expansion1)
//   band_idx         : (min_idx, max_idx) tuple of ints or None
//   scope_dict       : 6-array 2D-intervals dict (chrom1/start1/end1/chrom2/start2/end2)
//   band             : (d1, d2) tuple or None
//
// Returns: dict with keys chrom1/start1/end1/chrom2/start2/end2.
//---------------------------------------------------------------------------

// Helper: parse a 1D intervals dict {chrom: int32[], start: int64[], end: int64[]}
// into a vector of GridPoints (coord = floor((start+end)/2)).
static int _parse_1d_intervals_to_centers(
    PyObject *d,
    std::vector<PMTrackExpressionCartesianGridIterator::GridPoint> &out)
{
    PyObject *key_chrom = PyUnicode_FromString("chrom");
    PyObject *key_start = PyUnicode_FromString("start");
    PyObject *key_end   = PyUnicode_FromString("end");
    PyObject *arr_c = PyDict_GetItem(d, key_chrom);
    PyObject *arr_s = PyDict_GetItem(d, key_start);
    PyObject *arr_e = PyDict_GetItem(d, key_end);
    Py_DECREF(key_chrom); Py_DECREF(key_start); Py_DECREF(key_end);

    if (!arr_c || !arr_s || !arr_e) {
        PyErr_SetString(PyExc_KeyError, "intervals dict must have 'chrom', 'start', 'end' keys");
        return -1;
    }
    if (!PyArray_Check(arr_c) || !PyArray_Check(arr_s) || !PyArray_Check(arr_e)) {
        PyErr_SetString(PyExc_ValueError, "'chrom', 'start', 'end' must be numpy arrays");
        return -1;
    }

    PyArrayObject *ac = (PyArrayObject *)arr_c;
    PyArrayObject *as_ = (PyArrayObject *)arr_s;
    PyArrayObject *ae = (PyArrayObject *)arr_e;

    npy_intp n = PyArray_DIM(ac, 0);
    if (PyArray_DIM(as_, 0) != n || PyArray_DIM(ae, 0) != n) {
        PyErr_SetString(PyExc_ValueError, "chrom/start/end arrays must have same length");
        return -1;
    }

    out.reserve(static_cast<size_t>(n));
    for (npy_intp i = 0; i < n; ++i) {
        int32_t chromid = *(int32_t *)PyArray_GETPTR1(ac, i);
        int64_t start   = *(int64_t *)PyArray_GETPTR1(as_, i);
        int64_t end_    = *(int64_t *)PyArray_GETPTR1(ae, i);
        int64_t coord   = (start + end_) / 2;
        out.emplace_back(chromid, coord);
    }
    return 0;
}

PyObject *pm_test_cartesian_grid_iterator(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *intervals1_dict = nullptr;
    PyObject *expansion1_obj  = nullptr;
    PyObject *intervals2_dict = nullptr;   // may be None
    PyObject *expansion2_obj  = nullptr;   // may be None
    PyObject *band_idx_obj    = nullptr;   // may be None
    PyObject *scope_dict      = nullptr;
    PyObject *band_obj        = nullptr;   // may be None

    if (!PyArg_ParseTuple(args, "OOOOOOO",
                          &intervals1_dict, &expansion1_obj,
                          &intervals2_dict, &expansion2_obj,
                          &band_idx_obj, &scope_dict, &band_obj))
        return nullptr;

    try {
        if (!g_pmdb)
            throw std::runtime_error("Database not initialized");
        const GenomeChromKey &chromkey = g_pmdb->chromkey();

        // Parse intervals1.
        std::vector<PMTrackExpressionCartesianGridIterator::GridPoint> centers1;
        if (_parse_1d_intervals_to_centers(intervals1_dict, centers1) < 0)
            return nullptr;

        // Parse expansion1.
        if (!PyArray_Check(expansion1_obj)) {
            PyErr_SetString(PyExc_ValueError, "expansion1 must be a numpy array");
            return nullptr;
        }
        PyArrayObject *exp1_arr = (PyArrayObject *)expansion1_obj;
        npy_intp ne1 = PyArray_DIM(exp1_arr, 0);
        std::vector<int64_t> expansion1;
        expansion1.reserve(static_cast<size_t>(ne1));
        for (npy_intp i = 0; i < ne1; ++i)
            expansion1.push_back(*(int64_t *)PyArray_GETPTR1(exp1_arr, i));
        std::sort(expansion1.begin(), expansion1.end());
        expansion1.erase(std::unique(expansion1.begin(), expansion1.end()), expansion1.end());
        if (expansion1.size() < 2) {
            PyErr_SetString(PyExc_RuntimeError, "expansion must contain at least 2 unique values");
            return nullptr;
        }

        // Parse intervals2 (None => reuse centers1).
        std::vector<PMTrackExpressionCartesianGridIterator::GridPoint> centers2;
        if (intervals2_dict == Py_None) {
            centers2 = centers1;
        } else {
            if (_parse_1d_intervals_to_centers(intervals2_dict, centers2) < 0)
                return nullptr;
        }

        // Parse expansion2 (None => reuse expansion1).
        std::vector<int64_t> expansion2;
        if (expansion2_obj == Py_None) {
            expansion2 = expansion1;
        } else {
            if (!PyArray_Check(expansion2_obj)) {
                PyErr_SetString(PyExc_ValueError, "expansion2 must be a numpy array or None");
                return nullptr;
            }
            PyArrayObject *exp2_arr = (PyArrayObject *)expansion2_obj;
            npy_intp ne2 = PyArray_DIM(exp2_arr, 0);
            expansion2.reserve(static_cast<size_t>(ne2));
            for (npy_intp i = 0; i < ne2; ++i)
                expansion2.push_back(*(int64_t *)PyArray_GETPTR1(exp2_arr, i));
            std::sort(expansion2.begin(), expansion2.end());
            expansion2.erase(std::unique(expansion2.begin(), expansion2.end()), expansion2.end());
            if (expansion2.size() < 2) {
                PyErr_SetString(PyExc_RuntimeError, "expansion2 must contain at least 2 unique values");
                return nullptr;
            }
        }

        // Build corrected grid points.
        auto gp_axis0 = PMTrackExpressionCartesianGridIterator::build_grid_points(
            centers1, expansion1, chromkey);
        auto gp_axis1 = PMTrackExpressionCartesianGridIterator::build_grid_points(
            centers2, expansion2, chromkey);

        // Parse band_idx (None or (min, max) tuple).
        bool    use_band_idx = false;
        int32_t min_band_idx = 0, max_band_idx = 0;
        if (band_idx_obj != Py_None) {
            long long bmin, bmax;
            if (!PyArg_ParseTuple(band_idx_obj, "LL", &bmin, &bmax))
                return nullptr;
            use_band_idx = true;
            min_band_idx = static_cast<int32_t>(bmin);
            max_band_idx = static_cast<int32_t>(bmax);
        }

        // Parse scope dict.
        std::vector<GInterval2D> scope;
        if (_parse_scope_dict(scope_dict, scope) < 0)
            return nullptr;

        // Parse band (None or (d1, d2) tuple).
        std::unique_ptr<quadtree::DiagonalBand> band_ptr;
        if (band_obj != Py_None) {
            long long d1, d2;
            if (!PyArg_ParseTuple(band_obj, "LL", &d1, &d2))
                return nullptr;
            band_ptr = std::make_unique<quadtree::DiagonalBand>(
                static_cast<int64_t>(d1), static_cast<int64_t>(d2));
        }

        // Construct and walk the iterator.
        std::vector<int>     out_c1, out_c2;
        std::vector<int64_t> out_s1, out_e1, out_s2, out_e2;

        PMTrackExpressionCartesianGridIterator it(
            std::move(gp_axis0),
            std::move(gp_axis1),
            expansion1,
            expansion2,
            use_band_idx,
            min_band_idx,
            max_band_idx,
            std::move(scope),
            chromkey,
            band_ptr.get());
        it.begin();

        while (!it.isend()) {
            const GInterval2D &iv = it.last_interval();
            out_c1.push_back(iv.chromid1);
            out_c2.push_back(iv.chromid2);
            out_s1.push_back(iv.start1);
            out_e1.push_back(iv.end1);
            out_s2.push_back(iv.start2);
            out_e2.push_back(iv.end2);
            it.next();
        }

        npy_intp m = static_cast<npy_intp>(out_c1.size());
        npy_intp dims[1] = {m};

        PyObject *result = PyDict_New();
        if (!result) return nullptr;

        #define SET_INT32_CGI(name, vec)                                          \
            do {                                                                  \
                PyObject *a = PyArray_SimpleNew(1, dims, NPY_INT32);              \
                if (!a) { Py_DECREF(result); return nullptr; }                    \
                if (m > 0) {                                                      \
                    int32_t *ptr = (int32_t *)PyArray_DATA((PyArrayObject *)a);   \
                    for (npy_intp i = 0; i < m; ++i) ptr[i] = (vec)[i];          \
                }                                                                 \
                PyDict_SetItemString(result, name, a);                            \
                Py_DECREF(a);                                                     \
            } while (0)

        #define SET_INT64_CGI(name, vec)                                          \
            do {                                                                  \
                PyObject *a = PyArray_SimpleNew(1, dims, NPY_INT64);              \
                if (!a) { Py_DECREF(result); return nullptr; }                    \
                if (m > 0)                                                        \
                    memcpy(PyArray_DATA((PyArrayObject *)a),                      \
                           (vec).data(), m * sizeof(int64_t));                    \
                PyDict_SetItemString(result, name, a);                            \
                Py_DECREF(a);                                                     \
            } while (0)

        SET_INT32_CGI("chrom1", out_c1);
        SET_INT64_CGI("start1", out_s1);
        SET_INT64_CGI("end1",   out_e1);
        SET_INT32_CGI("chrom2", out_c2);
        SET_INT64_CGI("start2", out_s2);
        SET_INT64_CGI("end2",   out_e2);

        #undef SET_INT32_CGI
        #undef SET_INT64_CGI

        return result;

    } catch (const TGLException &e) {
        PyErr_SetString(PyExc_RuntimeError, e.msg());
        return nullptr;
    } catch (const std::exception &e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
}

// =====================================================================
// pm_neighbors_2d — 2D NN iteration on one chrom-pair using MemQuadTree
// (Phase NN of the KICKOFF-5 deferred backlog). The caller pre-groups
// i1 / i2 by chrom-pair and invokes this per pair with int64 rect
// arrays.  Returns a dict of 4 int64 ndarrays:
//
//   q_local_idx : index into the query arrays of the matched row
//   t_local_idx : index into the target arrays of the matched row
//   dist1, dist2: per-axis unsigned gaps
//
// Rows are appended in the order the NN iterator surfaces them (per
// query, ascending Manhattan distance).  The Python wrapper re-sorts
// and joins back to global indices.
// =====================================================================

static PyObject *_emit_neighbors_2d_result(
        const std::vector<int64_t> &q_idx,
        const std::vector<int64_t> &t_idx,
        const std::vector<int64_t> &d1,
        const std::vector<int64_t> &d2) {
    npy_intp n = static_cast<npy_intp>(q_idx.size());
    PyObject *result = PyDict_New();
    if (!result) return NULL;

    auto build = [&](const std::vector<int64_t> &v, const char *key) -> bool {
        PyObject *arr = PyArray_SimpleNew(1, &n, NPY_INT64);
        if (!arr) return false;
        if (n > 0) memcpy(PyArray_DATA((PyArrayObject *)arr),
                          v.data(), n * sizeof(int64_t));
        PyDict_SetItemString(result, key, arr);
        Py_DECREF(arr);
        return true;
    };

    if (!build(q_idx, "q_local_idx") ||
        !build(t_idx, "t_local_idx") ||
        !build(d1,    "dist1") ||
        !build(d2,    "dist2")) {
        Py_DECREF(result);
        return NULL;
    }
    return result;
}

// The rectangles of one chromosome pair at dist1 = dist2 = 0 from a query (overlapping or touching
// it on both axes), in the order neighbors are kept: (start1, end1, start2, end2, row). The tree
// holds, for each run of the sorted rectangles, the largest end1, the smallest start2 and the
// largest end2, and a run that cannot hold a match is skipped whole. A query that overlaps K of
// them would otherwise walk all K in the nearest-neighbor iterator; here each one kept costs
// about O(log n). (R misha's ZeroDistNeighbors2D.)
class ZeroDistNeighbors2D {
public:
    struct Item {
        int64_t start1, end1, start2, end2;
        int64_t row;
        bool operator<(const Item &o) const {
            if (start1 != o.start1) return start1 < o.start1;
            if (end1 != o.end1) return end1 < o.end1;
            if (start2 != o.start2) return start2 < o.start2;
            if (end2 != o.end2) return end2 < o.end2;
            return row < o.row;
        }
    };

    bool empty() const { return m_items.empty() && !m_cap; }

    void build(std::vector<Item> &&items) {
        m_items = std::move(items);
        std::sort(m_items.begin(), m_items.end());
        m_cap = 1;
        while (m_cap < m_items.size())
            m_cap *= 2;
        m_nodes.assign(2 * m_cap, Node());
        for (size_t i = 0; i < m_items.size(); ++i)
            m_nodes[m_cap + i] = Node{m_items[i].end1, m_items[i].start2, m_items[i].end2};
        for (size_t i = m_cap - 1; i > 0; --i) {
            const Node &l = m_nodes[2 * i], &r = m_nodes[2 * i + 1];
            m_nodes[i] = Node{std::max(l.max_end1, r.max_end1), std::min(l.min_start2, r.min_start2),
                              std::max(l.max_end2, r.max_end2)};
        }
    }

    // Calls take(item) for the first n rectangles at distance 0 from the query [x1, x2) x [y1, y2),
    // in order
    template <class F> void first(int64_t x1, int64_t y1, int64_t x2, int64_t y2, int64_t n, F take) const {
        for (size_t i = find(1, 0, m_cap, 0, x1, y1, x2, y2); n > 0 && i < m_items.size();
             i = find(1, 0, m_cap, i + 1, x1, y1, x2, y2), --n)
            take(m_items[i]);
    }

private:
    struct Node {
        int64_t max_end1 = std::numeric_limits<int64_t>::min();
        int64_t min_start2 = std::numeric_limits<int64_t>::max();
        int64_t max_end2 = std::numeric_limits<int64_t>::min();
    };

    std::vector<Item> m_items;
    std::vector<Node> m_nodes;
    size_t            m_cap = 0;

    // the first index >= from of a rectangle at distance 0 from the query, or the number of items
    size_t find(size_t node, size_t lo, size_t hi, size_t from, int64_t x1, int64_t y1, int64_t x2, int64_t y2) const {
        const Node &nd = m_nodes[node];
        if (hi <= from || lo >= m_items.size() || m_items[lo].start1 > x2 || nd.max_end1 < x1 || nd.min_start2 > y2 || nd.max_end2 < y1)
            return m_items.size();
        if (hi - lo == 1)
            return lo;
        size_t mid = lo + (hi - lo) / 2;
        size_t res = find(2 * node, lo, mid, from, x1, y1, x2, y2);
        return res < m_items.size() ? res : find(2 * node + 1, mid, hi, from, x1, y1, x2, y2);
    }
};

PyObject *pm_neighbors_2d(PyObject *self, PyObject *args) {
    PyArrayObject *qx1_a, *qy1_a, *qx2_a, *qy2_a;
    PyArrayObject *tx1_a, *ty1_a, *tx2_a, *ty2_a;
    long long maxneighbors;
    long long mindist1, maxdist1, mindist2, maxdist2;

    if (!PyArg_ParseTuple(args, "OOOOOOOOLLLLL",
                          &qx1_a, &qy1_a, &qx2_a, &qy2_a,
                          &tx1_a, &ty1_a, &tx2_a, &ty2_a,
                          &maxneighbors,
                          &mindist1, &maxdist1, &mindist2, &maxdist2))
        return NULL;

    auto as_i64 = [](PyArrayObject *a) -> const int64_t * {
        return static_cast<const int64_t *>(PyArray_DATA(a));
    };
    auto count = [](PyArrayObject *a) -> npy_intp { return PyArray_DIM(a, 0); };

    npy_intp nq = count(qx1_a);
    npy_intp nt = count(tx1_a);

    if (nq == 0 || nt == 0) {
        std::vector<int64_t> empty;
        return _emit_neighbors_2d_result(empty, empty, empty, empty);
    }

    const int64_t *qx1 = as_i64(qx1_a), *qy1 = as_i64(qy1_a),
                  *qx2 = as_i64(qx2_a), *qy2 = as_i64(qy2_a);
    const int64_t *tx1 = as_i64(tx1_a), *ty1 = as_i64(ty1_a),
                  *tx2 = as_i64(tx2_a), *ty2 = as_i64(ty2_a);

    // Arena: bounding box of all i1 and i2 rects, plus a margin so all
    // objects are strictly inside (R's quadtree treats arena as
    // half-open).  +1 in each direction keeps insertions inside.
    int64_t x_lo = qx1[0], y_lo = qy1[0], x_hi = qx2[0], y_hi = qy2[0];
    for (npy_intp i = 0; i < nq; ++i) {
        if (qx1[i] < x_lo) x_lo = qx1[i];
        if (qy1[i] < y_lo) y_lo = qy1[i];
        if (qx2[i] > x_hi) x_hi = qx2[i];
        if (qy2[i] > y_hi) y_hi = qy2[i];
    }
    for (npy_intp i = 0; i < nt; ++i) {
        if (tx1[i] < x_lo) x_lo = tx1[i];
        if (ty1[i] < y_lo) y_lo = ty1[i];
        if (tx2[i] > x_hi) x_hi = tx2[i];
        if (ty2[i] > y_hi) y_hi = ty2[i];
    }
    x_hi += 1; y_hi += 1;

    // R's gintervals.neighbors refuses overlapping 2D targets
    // (GIntervals2D::verify_no_overlaps). The caller adds the chrom pair.
    try {
        RectsQuadTree check;
        check.reset(x_lo, y_lo, x_hi, y_hi);
        for (npy_intp i = 0; i < nt; ++i) {
            ::Rectangle r(tx1[i], ty1[i], tx2[i], ty2[i]);
            if (check.do_intersect(r)) {
                Rectangles hit;
                std::vector<uint64_t> hit_idx;
                check.intersect(r, hit, hit_idx);
                const npy_intp j = (npy_intp)hit_idx[0];
                PyErr_Format(s_pm_err, "overlapping 2D intervals: (%lld, %lld, %lld, %lld) and (%lld, %lld, %lld, %lld)",
                             (long long)tx1[i], (long long)tx2[i], (long long)ty1[i], (long long)ty2[i],
                             (long long)tx1[j], (long long)tx2[j], (long long)ty1[j], (long long)ty2[j]);
                return NULL;
            }
            check.insert(RectsQuadTree::ValueType(tx1[i], ty1[i], tx2[i], ty2[i], 0));
        }
    } catch (TGLException &e) {
        PyMisha::set_error(e.msg());
        return NULL;
    }

    memqt::MemQuadTree tree;
    tree.init(x_lo, y_lo, x_hi, y_hi);
    for (npy_intp i = 0; i < nt; ++i) {
        tree.insert(memqt::RectObj(
            memqt::Rectangle(tx1[i], ty1[i], tx2[i], ty2[i]),
            static_cast<int64_t>(i)));
    }

    std::vector<int64_t> out_q, out_t, out_d1, out_d2;
    int64_t per_q = maxneighbors > 16 ? 16 : maxneighbors;
    if (per_q < 1) per_q = 1;
    out_q.reserve(nq * per_q);
    out_t.reserve(nq * per_q);
    out_d1.reserve(nq * per_q);
    out_d2.reserve(nq * per_q);

    // Manhattan cutoff: if both maxdists are finite, the iterator can
    // stop once dist1 + dist2 exceeds the sum.  We treat "unbounded" as
    // any maxdist >= 1e9 (the Python `_BIG` sentinel).
    constexpr int64_t BIG = 1000000000LL;
    int64_t max_manhattan = INT64_MAX;
    if (maxdist1 < BIG && maxdist2 < BIG)
        max_manhattan = maxdist1 + maxdist2;

    // Neighbors are chosen by dist1 + dist2, then by their coordinates (start1, end1, start2,
    // end2), then by row, whatever the input order (as R misha 5.17): after maxneighbors are found,
    // the iterator goes on through the ties at the cutoff, and the nearest are kept. The iterator
    // yields the rectangles by their exact dist1 + dist2.
    struct Cand {
        int64_t dist, x1, x2, y1, y2, t, d1, d2;
        bool operator<(const Cand &o) const {
            if (dist != o.dist) return dist < o.dist;
            if (x1 != o.x1) return x1 < o.x1;
            if (x2 != o.x2) return x2 < o.x2;
            if (y1 != o.y1) return y1 < o.y1;
            if (y2 != o.y2) return y2 < o.y2;
            return t < o.t;
        }
    };
    std::vector<Cand> cands;
    ZeroDistNeighbors2D zero_dist;  // built when a query first needs it

    for (npy_intp j = 0; j < nq; ++j) {
        memqt::MemQuadTree::NNIterator it(&tree);
        memqt::Rectangle qr(qx1[j], qy1[j], qx2[j], qy2[j]);
        if (!it.begin(qr)) continue;
        cands.clear();
        int64_t num_neighbors = 0;
        int64_t cutoff = 0;  // the largest dist1 + dist2 of the first maxneighbors neighbors found
        bool zero_dist_ties = false;
        do {
            const memqt::RectObj &t = *it;
            int64_t d1 = 0;
            if (t.rect.x1 >= qr.x2)      d1 = t.rect.x1 - qr.x2;
            else if (qr.x1 >= t.rect.x2) d1 = qr.x1 - t.rect.x2;
            int64_t d2 = 0;
            if (t.rect.y1 >= qr.y2)      d2 = t.rect.y1 - qr.y2;
            else if (qr.y1 >= t.rect.y2) d2 = qr.y1 - t.rect.y2;
            int64_t M = d1 + d2;
            if (M > max_manhattan) break;
            if (num_neighbors >= maxneighbors && M > cutoff) break;
            if (d1 >= mindist1 && d1 <= maxdist1 &&
                d2 >= mindist2 && d2 <= maxdist2) {
                cands.push_back(Cand{M, t.rect.x1, t.rect.x2, t.rect.y1, t.rect.y2, t.id, d1, d2});
                if (num_neighbors < maxneighbors)
                    cutoff = std::max(cutoff, M);
                ++num_neighbors;
                // maxneighbors at distance 0: the ties can be all the rectangles the query
                // overlaps, taken below in their order instead of walked here
                if (num_neighbors == maxneighbors && cutoff == 0) {
                    zero_dist_ties = true;
                    break;
                }
            }
        } while (it.next());

        // Distance 0 on both axes is in range here (it was reached), so every rectangle at it is
        // a candidate, and the ones kept are the first maxneighbors in their order
        if (zero_dist_ties) {
            if (zero_dist.empty()) {
                std::vector<ZeroDistNeighbors2D::Item> items;
                items.reserve(nt);
                for (npy_intp i = 0; i < nt; ++i)
                    items.push_back({tx1[i], tx2[i], ty1[i], ty2[i], (int64_t)i});
                zero_dist.build(std::move(items));
            }
            cands.clear();
            zero_dist.first(qx1[j], qy1[j], qx2[j], qy2[j], maxneighbors, [&](const ZeroDistNeighbors2D::Item &item) {
                cands.push_back(Cand{0, item.start1, item.end1, item.start2, item.end2, item.row, 0, 0});
            });
        }

        // keep the maxneighbors nearest by dist1 + dist2, ties by the smallest coordinates
        if ((int64_t)cands.size() > maxneighbors) {
            std::sort(cands.begin(), cands.end());
            cands.resize(maxneighbors);
        }
        for (const Cand &c : cands) {
            out_q.push_back(static_cast<int64_t>(j));
            out_t.push_back(c.t);
            out_d1.push_back(c.d1);
            out_d2.push_back(c.d2);
        }
    }

    return _emit_neighbors_2d_result(out_q, out_t, out_d1, out_d2);
}

// pm_memory_budget(): PyMisha::memory_budget(), the bytes a call that starts now may add under the
// memory limit of the process's cgroup; 0 for no check
PyObject *pm_memory_budget(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(false);
        return PyLong_FromUnsignedLongLong(pymisha.memory_budget());
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    }
}

// pm_verify_memory(func, num_records, record_bytes, unit, has_chroms): the error of num_records records
// of record_bytes bytes that do not fit in pm_memory_budget(), for the checks made on the Python side
// (PyMisha::set_record_bytes and verify_memory)
PyObject *pm_verify_memory(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(false);
        const char *func, *unit;
        unsigned long long num_records, record_bytes;
        int has_chroms;
        if (!PyArg_ParseTuple(args, "sKKsp", &func, &num_records, &record_bytes, &unit, &has_chroms))
            verror("Invalid arguments to pm_verify_memory");
        pymisha.set_record_bytes(func, record_bytes, unit, has_chroms != 0);
        pymisha.verify_memory(num_records);
        return_none();
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    }
}

// pm_verify_max_data_size(size[, name[, unit]]): the error of a result of size records over
// CONFIG['max_data_size'] (PyMisha::verify_max_data_size), for the checks made on the Python side
PyObject *pm_verify_max_data_size(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        unsigned long long size;
        const char *name = "Result";
        const char *unit = "records";
        if (!PyArg_ParseTuple(args, "K|ss", &size, &name, &unit))
            verror("Invalid arguments to pm_verify_max_data_size");
        pymisha.verify_max_data_size(size, name, unit);
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    }
    Py_RETURN_NONE;
}

// The order in which R sorts 2D intervals by chromosome pair (r_2d_sort_order, which
// reproduces GIntervals2D::sort's std::sort), for the Python code that must walk them
// as R does. Takes the chromosome ids of the two sides, returns the row indices.
PyObject *pm_r_2d_sort_order(PyObject *self, PyObject *args) {
    PyObject *c1_obj, *c2_obj;
    if (!PyArg_ParseTuple(args, "OO", &c1_obj, &c2_obj))
        return NULL;
    PMPY c1(PyArray_FROM_OTF(c1_obj, NPY_INT64, NPY_ARRAY_IN_ARRAY), true);
    PMPY c2(PyArray_FROM_OTF(c2_obj, NPY_INT64, NPY_ARRAY_IN_ARRAY), true);
    if (!*c1 || !*c2)
        return NULL;
    npy_intp n = PyArray_SIZE((PyArrayObject *)*c1);
    if (PyArray_SIZE((PyArrayObject *)*c2) != n) {
        PyErr_SetString(PyExc_ValueError, "chromid arrays differ in length");
        return NULL;
    }
    const int64_t *a = (const int64_t *)PyArray_DATA((PyArrayObject *)*c1);
    const int64_t *b = (const int64_t *)PyArray_DATA((PyArrayObject *)*c2);
    std::vector<GInterval2D> intervs;
    intervs.reserve(n);
    for (npy_intp i = 0; i < n; ++i)
        intervs.push_back(GInterval2D((int)a[i], 0, 1, (int)b[i], 0, 1));
    std::vector<size_t> order = r_2d_sort_order(intervs);
    npy_intp dims[1] = { n };
    PyObject *out = PyArray_SimpleNew(1, dims, NPY_INT64);
    if (!out)
        return NULL;
    int64_t *o = (int64_t *)PyArray_DATA((PyArrayObject *)out);
    for (npy_intp i = 0; i < n; ++i)
        o[i] = (int64_t)order[i];
    return out;
}

// Stable LSD radix sort of the indices idx by key(i), a non-negative integer, 16 bits at a time
template <typename Key>
static void radix_sort_indices(std::vector<uint32_t> &idx, Key key)
{
    uint64_t max_key = 0;
    for (uint32_t i : idx)
        max_key = std::max(max_key, key(i));
    std::vector<uint32_t> tmp(idx.size());
    std::vector<size_t> count(1 << 16);
    for (int shift = 0; shift < 64 && (max_key >> shift); shift += 16) {
        std::fill(count.begin(), count.end(), 0);
        for (uint32_t i : idx)
            ++count[(key(i) >> shift) & 0xffff];
        size_t pos = 0;
        for (size_t &c : count) {
            size_t n = c;
            c = pos;
            pos += n;
        }
        for (uint32_t i : idx)
            tmp[count[(key(i) >> shift) & 0xffff]++] = i;
        idx.swap(tmp);
    }
}

// pm_2d_known_disjoint(chromid1, start1, end1, chromid2, start2, end2): True if the 2D intervals,
// in any order, are known to be disjoint without a quad tree: sorted by chromosome pair, start1
// and start2, the intervals of one x range of a pair have disjoint y ranges, and each x range of
// a pair starts after the x ranges before it end. False if this cannot tell.
PyObject *pm_2d_known_disjoint(PyObject *self, PyObject *args) {
    try {
        PyMisha pymisha(true);

        PyObject *objs[6];
        if (!PyArg_ParseTuple(args, "OOOOOO", &objs[0], &objs[1], &objs[2], &objs[3], &objs[4], &objs[5]))
            return NULL;
        PMPY arrs[6];
        const int64_t *cols[6];
        npy_intp n = 0;
        for (int k = 0; k < 6; ++k) {
            arrs[k].assign(PyArray_FROM_OTF(objs[k], NPY_INT64, NPY_ARRAY_IN_ARRAY), true);
            if (!*arrs[k])
                return NULL;
            if (k == 0)
                n = PyArray_SIZE((PyArrayObject *)*arrs[k]);
            else if (PyArray_SIZE((PyArrayObject *)*arrs[k]) != n)
                verror("2D interval columns differ in length");
            cols[k] = (const int64_t *)PyArray_DATA((PyArrayObject *)*arrs[k]);
        }
        if (n > (npy_intp)std::numeric_limits<uint32_t>::max())
            Py_RETURN_FALSE;
        for (npy_intp i = 0; i < n; ++i) {
            if (cols[1][i] < 0 || cols[4][i] < 0)
                Py_RETURN_FALSE;
        }
        // the rows in the order of chromosome pair, start1 and start2
        std::vector<uint32_t> idx(n);
        for (npy_intp i = 0; i < n; ++i)
            idx[i] = (uint32_t)i;
        radix_sort_indices(idx, [&](uint32_t i) { return (uint64_t)cols[4][i]; });
        radix_sort_indices(idx, [&](uint32_t i) { return (uint64_t)cols[1][i]; });
        radix_sort_indices(idx, [&](uint32_t i) {
            return ((uint64_t)(uint32_t)cols[0][i] << 32) | (uint32_t)cols[3][i];
        });
        std::vector<GInterval2D> rects;
        rects.reserve(n);
        for (uint32_t i : idx)
            rects.push_back(GInterval2D((int)cols[0][i], cols[1][i], cols[2][i], (int)cols[3][i], cols[4][i], cols[5][i]));

        int64_t xs_end = 0;     // the end of the x ranges of the pair before
        int64_t y_end = 0;      // the end of the y ranges of this x range
        for (size_t k = 0; k < rects.size(); ++k) {
            const GInterval2D &r = rects[k];
            const GInterval2D *prev = k && rects[k - 1].is_same_chrom_pair(r) ? &rects[k - 1] : nullptr;
            if (prev && r.start1 == prev->start1 && r.end1 == prev->end1) {
                if (r.start2 < y_end)
                    Py_RETURN_FALSE;
            } else {
                xs_end = prev ? std::max(xs_end, prev->end1) : std::numeric_limits<int64_t>::min();
                if (r.start1 < xs_end)
                    Py_RETURN_FALSE;
                y_end = std::numeric_limits<int64_t>::min();
            }
            y_end = std::max(y_end, r.end2);
        }
        Py_RETURN_TRUE;
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// R's GIntervals2D::verify_no_overlaps: 2D intervals given in R's sorted order (rows of a
// chromosome pair together) must not overlap; the first overlap is an error naming both
// intervals. Takes the chromosome ids and coordinates of the two sides.
PyObject *pm_verify_no_overlaps_2d(PyObject *self, PyObject *args) {
    try {
        PyMisha pymisha(true);

        PyObject *objs[6];
        if (!PyArg_ParseTuple(args, "OOOOOO", &objs[0], &objs[1], &objs[2], &objs[3], &objs[4], &objs[5]))
            return NULL;
        PMPY arrs[6];
        const int64_t *cols[6];
        npy_intp n = 0;
        for (int k = 0; k < 6; ++k) {
            arrs[k].assign(PyArray_FROM_OTF(objs[k], NPY_INT64, NPY_ARRAY_IN_ARRAY), true);
            if (!*arrs[k])
                return NULL;
            if (k == 0)
                n = PyArray_SIZE((PyArrayObject *)*arrs[k]);
            else if (PyArray_SIZE((PyArrayObject *)*arrs[k]) != n)
                verror("2D interval columns differ in length");
            cols[k] = (const int64_t *)PyArray_DATA((PyArrayObject *)*arrs[k]);
        }
        std::vector<GInterval2D> intervs;
        intervs.reserve(n);
        for (npy_intp i = 0; i < n; ++i)
            intervs.push_back(GInterval2D((int)cols[0][i], cols[1][i], cols[2][i], (int)cols[3][i], cols[4][i], cols[5][i]));

        const GenomeChromKey &chromkey = g_pmdb->chromkey();
        RectsQuadTree qtree;
        size_t first = 0;
        for (size_t i = 1; i <= intervs.size(); ++i) {
            if (i == intervs.size() || !intervs[i].is_same_chrom_pair(intervs[first])) {
                build_scope_qtree(qtree, intervs, first, i, chromkey);
                first = i;
            }
        }
        Py_RETURN_NONE;
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    }
}

// pm_readahead_stats(reset=False, buffer_bytes=-1) -> (calls, bytes): the WILLNEED calls made by the
// scans of this process and the bytes they asked for (ReadAhead.h); reset sets both to 0 after
// reading them. buffer_bytes, for tests: sets the most a buffer asks for (0: the default)
PyObject *pm_readahead_stats(PyObject *self, PyObject *args)
{
    int reset = 0;
    long long buffer_bytes = -1;
    if (!PyArg_ParseTuple(args, "|pL", &reset, &buffer_bytes))
        return NULL;
    if (buffer_bytes >= 0)
        ReadAhead::set_buffer_bytes((uint64_t)buffer_bytes);
    uint64_t calls = 0, bytes = 0;
    ReadAhead::stats(calls, bytes, reset != 0);
    return Py_BuildValue("(KK)", (unsigned long long)calls, (unsigned long long)bytes);
}
