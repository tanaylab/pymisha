// Centered cis pile-ups on POINTS tracks. Read each x strip once per track,
// then scatter a point to all the windows containing both of its coordinates.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <new>
#include <vector>

#include "pymisha.h"
#include "PMDb.h"
#include "PMGenomeTrack2D.h"

namespace {

struct Window {
    int64_t start;
    npy_intp row;
};

using Windows = std::vector<Window>;

// First anchor window whose left edge is strictly greater than pos.
auto after(const Windows &windows, int64_t pos)
{
    return std::upper_bound(windows.begin(), windows.end(), pos,
                            [](int64_t p, const Window &w) { return p < w.start; });
}

// Length of the union of the windows [start, start + span), cut to [0, length).
int64_t covered(const Windows &windows, int64_t span, int64_t length)
{
    int64_t total = 0, end = 0;
    for (const auto &w : windows) {
        const int64_t lo = std::max({w.start, end, int64_t(0)}), hi = std::min(w.start + span, length);
        if (hi > lo)
            total += hi - lo;
        end = std::max(end, hi);
    }
    return total;
}

void pileup(PMGenomeTrack2D &track, const Windows &windows, int64_t length, int64_t step,
            int64_t side, bool upper, int64_t cells, npy_intp groups, double *out)
{
    constexpr int64_t strip = 131072;
    const int64_t span = side * step;
    std::vector<quadtree::PointHit> points;
    // Skip gaps between windows. Merge overlapping windows only up to the strip limit.
    int64_t x0 = std::max<int64_t>(0, windows.front().start);
    while (x0 < length) {
        auto first = after(windows, x0 - span);
        if (first == windows.end())
            break;
        x0 = std::max(x0, first->start);
        const int64_t limit = std::min(length, x0 + strip);
        int64_t x1 = std::min(limit, first->start + span);
        auto last = first;
        while (last + 1 != windows.end() && (last + 1)->start < x1) {
            ++last;
            x1 = std::min(limit, last->start + span);
        }
        const int64_t y0 = std::max<int64_t>(0, first->start);
        const int64_t y1 = std::min(length, last->start + span);
        points.clear();
        track.query_points(x0, y0, x1, y1, points);
        check_interrupt();
        for (size_t p = 0; p < points.size(); ++p) {
            if (!(p % 65536))
                check_interrupt();
            const double val = points[p].val;
            if (std::isnan(val))
                continue;
            const int64_t x = points[p].x, y = points[p].y;
            const int64_t hi = std::max(x, y), lo = std::min(x, y);
            // start <= min(x,y) and start + span > max(x,y).
            for (auto w = after(windows, hi - span); w != windows.end() && w->start <= lo; ++w) {
                const int64_t i = (x - w->start) / step;
                const int64_t j = (y - w->start) / step;
                if (upper && j < i)
                    continue;
                // Drop the first 1 + 2 + ... + i entries skipped by upper-triangle packing.
                const int64_t cell = i * side + j - (upper ? i * (i + 1) / 2 : 0);
                out[(w->row * cells + cell) * groups] += val;
            }
        }
        x0 = x1;
    }
}

} // namespace

PyObject *pm_pileup(PyObject *, PyObject *args)
{
    try {
        PyMisha pymisha(true);
        PyObject *tracks, *chroms, *centers;
        long long step, radius;
        int upper, pooled;
        if (!PyArg_ParseTuple(args, "O!OOLLpp", &PyList_Type, &tracks, &chroms, &centers,
                              &step, &radius, &upper, &pooled))
            return nullptr;
        if (!g_pmdb || !g_pmdb->is_initialized())
            verror("Database not initialized");
        if (step < 1 || step > INT64_MAX / 4 || radius < 0 || radius > INT64_MAX / 4 ||
            radius % step || radius / step > 1000000000)
            verror("Invalid pile-up dimensions");
        const auto &key = g_pmdb->chromkey();
        const int64_t side = 2 * (radius / step) + 1;
        const int64_t cells = upper ? side * (side + 1) / 2 : side * side;
        PMPY chrom(PyArray_FROM_OTF(chroms, NPY_INT64, NPY_ARRAY_IN_ARRAY), true);
        PMPY center(PyArray_FROM_OTF(centers, NPY_INT64, NPY_ARRAY_IN_ARRAY), true);
        if (!PMIS1D(chrom) || !PMIS1D(center) || PMLEN(chrom) != PMLEN(center))
            verror("Invalid anchor columns");
        const npy_intp n = PMLEN(center), groups = PyList_Size(tracks);
        std::map<int, Windows> windows;
        for (npy_intp r = 0; r < n; ++r) {
            const int64_t id = PMLONG(chrom, r), pos = PMLONG(center, r);
            if (id < 0 || (uint64_t)id >= key.get_num_chroms() || pos < 0 ||
                (uint64_t)pos >= key.get_chrom_size(id) || key.get_chrom_size(id) > INT64_MAX / 4)
                verror("Invalid anchor at row %lld", (long long)r);
            windows[id].push_back({pos - radius - step / 2, pooled ? 0 : r});
        }
        for (auto &pair : windows)
            std::sort(pair.second.begin(), pair.second.end(),
                      [](const Window &a, const Window &b) { return a.start < b.start; });

        npy_intp dims[] = {n, cells, groups};
        PMPY result(PyArray_ZEROS(pooled ? 2 : 3, dims + pooled, NPY_DOUBLE, 0), true);
        if (!result)
            return nullptr;
        auto out = (double *)PyArray_DATA((PyArrayObject *)*result);
        for (npy_intp g = 0; g < groups; ++g) {
            PyObject *names = PyList_GetItem(tracks, g);
            if (!PyList_Check(names))
                verror("Expected a list of track names");
            for (Py_ssize_t t = 0; t < PyList_Size(names); ++t) {
                const char *name = PyUnicode_AsUTF8(PyList_GetItem(names, t));
                if (!name)
                    return nullptr;
                PMGenomeTrack2D track;
                track.init(name);
                if (!track.is_points())
                    verror("gpileup requires a POINTS track, got %s", name);
                for (const auto &pair : windows) {
                    const int id = pair.first;
                    if (!track.set_chrom_pair(id, id))
                        continue;
                    // Windows covering half the chromosome read most of a cis pair: one
                    // sequential read beats a page fault per 4 KB on NFS (25x on Micro-C).
                    if (2 * covered(pair.second, side * step, key.get_chrom_size(id)) >= (int64_t)key.get_chrom_size(id))
                        track.prefetch();
                    pileup(track, pair.second, key.get_chrom_size(id), step, side, upper, cells, groups, out + g);
                }
            }
        }
        return_py(result);
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
    } catch (const std::bad_alloc &) {
        PyErr_NoMemory();
    }
    return nullptr;
}
