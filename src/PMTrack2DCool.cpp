// The pixels of a cooler file from the contacts of POINTS tracks (gtrack_2d_export_cool): the points
// of a strip of rows of one chromosome, read from its pairs with itself and with the chromosomes after
// it, combined by pixel (summed by default) and sorted by (bin1, bin2), the order of a cooler's pixel table.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "pymisha.h"
#include "PMDb.h"
#include "PMGenomeTrack2D.h"

namespace {

struct CoolPair {
    std::unique_ptr<PMGenomeTrack2D> track;
    int64_t col_offset;     // the bin id of the first bin of the pair's second chromosome
    int64_t length2;        // the size of that chromosome
    bool    cis;            // the chromosome with itself: only its points with x <= y are read
};

struct CoolReader {
    std::vector<CoolPair> pairs;
    int64_t binsize{0};
    int64_t row_offset{0};  // the bin id of the first bin of the chromosome of the rows
    int64_t length1{0};
    std::vector<quadtree::PointHit> points;
};

// How the values of a pixel are combined
enum CoolOp { COOL_SUM, COOL_MIN, COOL_MAX };

CoolOp cool_op_of(const char *name)
{
    const std::string s(name);
    if (s == "sum")
        return COOL_SUM;
    if (s == "min")
        return COOL_MIN;
    if (s == "max")
        return COOL_MAX;
    verror("Invalid operation on the values of a pixel: %s", name);
    return COOL_SUM;
}

inline double cool_combine(CoolOp op, double a, double b)
{
    return op == COOL_SUM ? a + b : op == COOL_MIN ? std::min(a, b) : std::max(a, b);
}

// The value of a pixel's first point: a sum starts at 0, so that one of -0 alone is 0
inline double cool_first(CoolOp op, double v)
{
    return op == COOL_SUM ? 0. + v : v;
}

const char *COOL_READER_CAPSULE = "pymisha.CoolReader";

void free_cool_reader(PyObject *capsule)
{
    delete (CoolReader *)PyCapsule_GetPointer(capsule, COOL_READER_CAPSULE);
}

CoolReader *cool_reader_of(PyObject *capsule)
{
    CoolReader *r = PyCapsule_IsValid(capsule, COOL_READER_CAPSULE) ?
        (CoolReader *)PyCapsule_GetPointer(capsule, COOL_READER_CAPSULE) : nullptr;
    if (!r)
        verror("Invalid cooler reader");
    return r;
}

template <typename T>
PMPY numpy_array(const std::vector<T> &v, int type)
{
    npy_intp dims[1] = {(npy_intp)v.size()};
    PMPY a(PyArray_SimpleNew(1, dims, type), true);
    if (!a)
        verror("Out of memory");
    if (!v.empty())
        memcpy(PyArray_DATA((PyArrayObject *)*a), v.data(), v.size() * sizeof(T));
    return a;
}

} // namespace

// pm_track_2d_cool_open(tracks, chromid1, chromids2, col_offsets, binsize, row_offset, prefetch)
//   -> (reader, num_objs)
// Entry i of tracks, chromids2 and col_offsets is the pair (chromid1, chromids2[i]) of a track, its
// columns starting at bin id col_offsets[i]. A pair without data is left out; num_objs is the number of
// points of the pairs kept. prefetch reads each pair kept once, sequentially, into the page cache.
PyObject *pm_track_2d_cool_open(PyObject *, PyObject *args)
{
    try {
        PyMisha pymisha(true);
        PyObject *py_tracks, *py_chroms2, *py_offsets;
        int chromid1, prefetch;
        long long binsize, row_offset;
        if (!PyArg_ParseTuple(args, "O!iO!O!LLp", &PyList_Type, &py_tracks, &chromid1, &PyList_Type, &py_chroms2,
                              &PyList_Type, &py_offsets, &binsize, &row_offset, &prefetch))
            return nullptr;
        if (!g_pmdb || !g_pmdb->is_initialized())
            verror("Database not initialized");
        const auto &key = g_pmdb->chromkey();
        const Py_ssize_t n = PyList_Size(py_tracks);
        if (PyList_Size(py_chroms2) != n || PyList_Size(py_offsets) != n)
            verror("Invalid cooler reader pairs");
        if (chromid1 < 0 || (uint64_t)chromid1 >= key.get_num_chroms() || binsize < 1 || row_offset < 0)
            verror("Invalid cooler reader arguments");

        std::unique_ptr<CoolReader> r(new CoolReader());
        r->binsize = binsize;
        r->row_offset = row_offset;
        r->length1 = (int64_t)key.get_chrom_size(chromid1);
        uint64_t num_objs = 0;
        for (Py_ssize_t i = 0; i < n; ++i) {
            const char *name = PyUnicode_AsUTF8(PyList_GetItem(py_tracks, i));
            if (!name)
                return nullptr;
            const long chromid2 = PyLong_AsLong(PyList_GetItem(py_chroms2, i));
            const long long col_offset = PyLong_AsLongLong(PyList_GetItem(py_offsets, i));
            if (PyErr_Occurred())
                return nullptr;
            if (chromid2 < 0 || (uint64_t)chromid2 >= key.get_num_chroms() || col_offset < 0)
                verror("Invalid cooler reader pair");
            std::unique_ptr<PMGenomeTrack2D> track(new PMGenomeTrack2D());
            track->init(name);
            if (!track->is_points())
                verror("Track %s is not a points track", name);
            if (!track->set_chrom_pair(chromid1, (int)chromid2))
                continue;
            if (prefetch)
                track->prefetch();
            num_objs += track->num_objs();
            r->pairs.push_back({std::move(track), col_offset, (int64_t)key.get_chrom_size(chromid2),
                                chromid2 == chromid1});
        }

        PMPY capsule(PyCapsule_New(r.get(), COOL_READER_CAPSULE, free_cool_reader), true);
        if (!capsule)
            verror("Out of memory");
        r.release();
        PMPY objs(PyLong_FromUnsignedLongLong(num_objs), true);
        PMPY res(PyTuple_Pack(2, (PyObject *)*capsule, (PyObject *)*objs), true);
        if (!res)
            verror("Out of memory");
        return_py(res);
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
    } catch (const std::bad_alloc &) {
        PyMisha::handle_error("Out of memory");
    }
    return nullptr;
}

// pm_track_2d_cool_read(reader, x0, x1, op, ones, sizes) -> (bin1, bin2, count, sizes, integral, num_points)
// The pixels of the rows [x0, x1) of the chromosome: each point (x, y) of the pairs, x in [x0, x1), goes
// into the pixel (row_offset + x / binsize, col_offset + y / binsize). A point with y < x of the chromosome
// with itself is skipped, and so is a point with a NaN value, unless ones is true: every point then has
// the value 1. The pixels are sorted by (bin1, bin2); count is the values of their points combined by op
// ("sum", "min" or "max"), in double. sizes: the number of points of each pixel, in double, or None if
// the argument is false. integral: every value combined is a whole number. num_points: the points the pairs held in the strip, those skipped included. x0 must be a
// multiple of binsize, and x1 too unless it is the size of the chromosome.
//
// With max_points (a seventh argument, not 0) the strip is first narrowed, a half of its rows at a
// time down to one row, until the pairs hold at most max_points points in it by the statistics of
// their trees: a strip sized by the points of the one before it would otherwise hold tens of
// millions of points where a dense region follows an empty one. The end of the strip that was read
// is returned as a seventh value.
PyObject *pm_track_2d_cool_read(PyObject *, PyObject *args)
{
    try {
        PyMisha pymisha(true);
        PyObject *capsule;
        long long x0, x1;
        const char *op_name;
        int ones, with_sizes;
        unsigned long long max_points = 0;
        if (!PyArg_ParseTuple(args, "OLLspp|K", &capsule, &x0, &x1, &op_name, &ones, &with_sizes, &max_points))
            return nullptr;
        const CoolOp op = cool_op_of(op_name);
        CoolReader *r = cool_reader_of(capsule);
        const int64_t binsize = r->binsize;
        if (x0 < 0 || x1 <= x0 || x1 > r->length1 || x0 % binsize || (x1 % binsize && x1 != r->length1))
            verror("Invalid cooler reader strip [%lld, %lld)", x0, x1);
        int64_t nrows = (x1 - x0 + binsize - 1) / binsize;
        while (max_points && nrows > 1) {
            uint64_t held = 0;
            for (const auto &pair : r->pairs) {
                const int64_t rect[4] = {x0, pair.cis ? x0 : 0, x1, pair.length2};
                const quadtree::BatchQueryStats stats = pair.track->query_stats_batch(rect, 1, nullptr);
                held += (uint64_t)stats.occupied_area[0];     // a point has an area of 1
            }
            if (held <= max_points)
                break;
            nrows /= 2;
            x1 = x0 + nrows * binsize;
            check_interrupt();
        }
        if (nrows > (int64_t)UINT32_MAX)
            verror("Invalid cooler reader strip [%lld, %lld)", x0, x1);

        struct Hit {
            int64_t  col;
            float    val;
            uint32_t row;
        };
        std::vector<Hit> hits;
        bool integral = true;
        uint64_t num_points = 0;
        for (const auto &pair : r->pairs) {
            r->points.clear();
            pair.track->query_points(x0, pair.cis ? x0 : 0, x1, pair.length2, r->points);
            check_interrupt();
            num_points += r->points.size();
            for (const auto &p : r->points) {
                if ((pair.cis && p.y < p.x) || (!ones && std::isnan(p.val)))
                    continue;
                const float v = ones ? 1.f : p.val;
                if (integral && !(std::isfinite(v) && std::floor(v) == v))
                    integral = false;
                hits.push_back({pair.col_offset + p.y / binsize, v, (uint32_t)((p.x - x0) / binsize)});
            }
        }
        if (r->points.capacity() > ((size_t)1 << 20))
            std::vector<quadtree::PointHit>().swap(r->points);

        // the hits by row (a counting sort), then each row by column
        std::vector<uint64_t> first(nrows + 1, 0);
        for (const auto &h : hits)
            ++first[h.row + 1];
        for (int64_t i = 0; i < nrows; ++i)
            first[i + 1] += first[i];
        std::vector<std::pair<int64_t, float>> cells(hits.size());
        {
            std::vector<uint64_t> pos(first.begin(), first.end() - 1);
            for (const auto &h : hits)
                cells[pos[h.row]++] = {h.col, h.val};
        }
        std::vector<Hit>().swap(hits);
        check_interrupt();

        std::vector<int64_t> bin1, bin2;
        std::vector<double> count, sizes;
        const int64_t row0 = r->row_offset + x0 / binsize;
        for (int64_t row = 0; row < nrows; ++row) {
            auto it = cells.begin() + first[row], end = cells.begin() + first[row + 1];
            std::sort(it, end, [](const std::pair<int64_t, float> &a, const std::pair<int64_t, float> &b) {
                return a.first < b.first;
            });
            while (it != end) {
                const int64_t col = it->first;
                const auto pixel = it;
                double val = cool_first(op, it->second);
                for (++it; it != end && it->first == col; ++it)
                    val = cool_combine(op, val, it->second);
                bin1.push_back(row0 + row);
                bin2.push_back(col);
                count.push_back(val);
                if (with_sizes)
                    sizes.push_back((double)(it - pixel));
            }
        }

        PMPY py_bin1 = numpy_array(bin1, NPY_INT64);
        PMPY py_bin2 = numpy_array(bin2, NPY_INT64);
        PMPY py_count = numpy_array(count, NPY_FLOAT64);
        PMPY py_sizes;
        if (with_sizes)
            py_sizes = numpy_array(sizes, NPY_FLOAT64);
        PMPY py_points(PyLong_FromUnsignedLongLong(num_points), true);
        PMPY py_x1(PyLong_FromLongLong(x1), true);
        PMPY res(PyTuple_Pack(7, (PyObject *)*py_bin1, (PyObject *)*py_bin2, (PyObject *)*py_count,
                              with_sizes ? (PyObject *)*py_sizes : Py_None, integral ? Py_True : Py_False,
                              (PyObject *)*py_points, (PyObject *)*py_x1), true);
        if (!res)
            verror("Out of memory");
        return_py(res);
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
    } catch (const std::bad_alloc &) {
        PyMisha::handle_error("Out of memory");
    }
    return nullptr;
}

// pm_track_2d_cool_coarsen(bin1, bin2, count, parent_offsets, child_offsets, chromid1, mult, op)
//   -> (bin1, bin2, count)
// The pixels of a resolution mult times coarser, the values combined by op ("sum", "min" or "max") from pixels sorted by (bin1, bin2) whose rows
// are bins of chromosome chromid1: a bin i of chromosome c is bin child_offsets[c] + (i -
// parent_offsets[c]) / mult of the coarser one. The pixels returned are sorted by (bin1, bin2).
PyObject *pm_track_2d_cool_coarsen(PyObject *, PyObject *args)
{
    try {
        PyMisha pymisha(false);
        PyObject *py_bin1, *py_bin2, *py_count, *py_poff, *py_coff;
        int chromid1;
        long long mult;
        const char *op_name;
        if (!PyArg_ParseTuple(args, "OOOOOiLs", &py_bin1, &py_bin2, &py_count, &py_poff, &py_coff, &chromid1, &mult,
                              &op_name))
            return nullptr;
        const CoolOp op = cool_op_of(op_name);
        PMPY bin1(PyArray_FROM_OTF(py_bin1, NPY_INT64, NPY_ARRAY_IN_ARRAY), true);
        PMPY bin2(PyArray_FROM_OTF(py_bin2, NPY_INT64, NPY_ARRAY_IN_ARRAY), true);
        PMPY count(PyArray_FROM_OTF(py_count, NPY_FLOAT64, NPY_ARRAY_IN_ARRAY), true);
        PMPY poff(PyArray_FROM_OTF(py_poff, NPY_INT64, NPY_ARRAY_IN_ARRAY), true);
        PMPY coff(PyArray_FROM_OTF(py_coff, NPY_INT64, NPY_ARRAY_IN_ARRAY), true);
        if (!PMIS1D(bin1) || !PMIS1D(bin2) || !PMIS1D(count) || !PMIS1D(poff) || !PMIS1D(coff) ||
            PMLEN(bin2) != PMLEN(bin1) || PMLEN(count) != PMLEN(bin1) || PMLEN(poff) != PMLEN(coff) ||
            PMLEN(poff) < 2 || chromid1 < 0 || (size_t)chromid1 + 1 >= PMLEN(poff) || mult < 1)
            verror("Invalid pixels to coarsen");
        const int64_t *b1 = (const int64_t *)PyArray_DATA((PyArrayObject *)*bin1);
        const int64_t *b2 = (const int64_t *)PyArray_DATA((PyArrayObject *)*bin2);
        const double *val = (const double *)PyArray_DATA((PyArrayObject *)*count);
        const int64_t *po = (const int64_t *)PyArray_DATA((PyArrayObject *)*poff);
        const int64_t *co = (const int64_t *)PyArray_DATA((PyArrayObject *)*coff);
        const size_t n = PMLEN(bin1), nchroms = PMLEN(poff) - 1;

        std::vector<int64_t> out1, out2;
        std::vector<double> outv;
        std::vector<std::pair<int64_t, double>> row;
        for (size_t i = 0; i < n;) {
            const int64_t crow = co[chromid1] + (b1[i] - po[chromid1]) / mult;
            row.clear();
            size_t c = 0;   // the chromosome of the column, found again at each parent row
            int64_t prev = -1;
            for (; i < n && co[chromid1] + (b1[i] - po[chromid1]) / mult == crow; ++i) {
                if (b2[i] < prev)
                    c = 0;
                prev = b2[i];
                while (c + 1 < nchroms && b2[i] >= po[c + 1])
                    ++c;
                row.push_back({co[c] + (b2[i] - po[c]) / mult, val[i]});
            }
            std::sort(row.begin(), row.end(),
                      [](const std::pair<int64_t, double> &a, const std::pair<int64_t, double> &b) {
                          return a.first < b.first;
                      });
            for (auto it = row.begin(); it != row.end();) {
                const int64_t col = it->first;
                double val = cool_first(op, it->second);
                for (++it; it != row.end() && it->first == col; ++it)
                    val = cool_combine(op, val, it->second);
                out1.push_back(crow);
                out2.push_back(col);
                outv.push_back(val);
            }
            check_interrupt();
        }
        PMPY r1 = numpy_array(out1, NPY_INT64);
        PMPY r2 = numpy_array(out2, NPY_INT64);
        PMPY rv = numpy_array(outv, NPY_FLOAT64);
        PMPY res(PyTuple_Pack(3, (PyObject *)*r1, (PyObject *)*r2, (PyObject *)*rv), true);
        if (!res)
            verror("Out of memory");
        return_py(res);
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
    } catch (const std::bad_alloc &) {
        PyMisha::handle_error("Out of memory");
    }
    return nullptr;
}
