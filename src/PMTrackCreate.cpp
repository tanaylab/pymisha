/*
 * PMTrackCreate.cpp
 *
 * Track creation backends for pymisha (dense/sparse 1D).
 */

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <queue>
#include <set>
#include <string>
#include <system_error>
#include <new>
#include <thread>
#include <vector>
#include <climits>
#include <sys/stat.h>
#include <unistd.h>

#include <Python.h>

#include "pymisha.h"
#include "PMDataFrame.h"
#include "PMDb.h"
#include "CRC64.h"
#include "GenomeTrack.h"
#include "GenomeTrackFixedBin.h"
#include "GenomeTrackSparse.h"
#include "PMTrackExpressionScanner.h"
#include "PMTrackExpressionIterator.h"
#include "PMMultitask.h"
#include "PMTrackCreate.h"
#include "IndexedTrackWriter.h"
#include "TrackImport.h"
#include "TrackIndex.h"

using namespace std;

// Thread-local override for the directory pm_track_create_* should mkdir into.
// When non-empty, track_name_to_dir() returns this exact path instead of the
// path computed from the track name. Set/cleared by pm_set_create_dir_override
// and pm_clear_create_dir_override. Mirrors R misha .create_dir_override
// (R 5.6.30 81635130) and enables atomic gtrack.create via tmp dir + rename.
namespace pymisha_track_create {
    thread_local std::string g_create_dir_override;

    // Worker count for pm_track_create_sparse's empty-chrom signature-file
    // dispatch. Set by Python wrapper from pm.CONFIG (multitasking +
    // max_processes); 0 means "use default" (4); 1 forces sequential.
    // Capped to a sane upper bound in the C++ side so misconfiguration
    // can't spawn hundreds of threads per call.
    thread_local int g_create_empty_writers = 0;
}

namespace {

struct TrackRec {
    int64_t start;
    int64_t end;
    int chromid;
    float value;
};

static bool less_rec(const TrackRec &a, const TrackRec &b)
{
    if (a.chromid != b.chromid) return a.chromid < b.chromid;
    if (a.start != b.start) return a.start < b.start;
    return a.end < b.end;
}

static bool is_strictly_sorted(const vector<TrackRec> &recs)
{
    return adjacent_find(recs.begin(), recs.end(),
                         [](const TrackRec &a, const TrackRec &b) { return !less_rec(a, b); }) == recs.end();
}

static bool file_exists(const string &path)
{
    struct stat st;
    return stat(path.c_str(), &st) == 0;
}

static bool db_is_indexed()
{
    if (!g_pmdb || !g_pmdb->is_initialized())
        return false;
    const string base = g_pmdb->groot() + "/seq/";
    return file_exists(base + "genome.idx") && file_exists(base + "genome.seq");
}

// A track of that name is an error, unless the track is built in a staging directory
// (_atomic_track_create), whose caller checked the name as R's .gconfirmtrackcreate does: a
// loaded dataset's track of the name is allowed, and the new one then wins.
static void check_new_track_name(const string &track_name)
{
    if (pymisha_track_create::g_create_dir_override.empty() && g_pmdb->track_exists(track_name))
        verror("Track '%s' already exists", track_name.c_str());
}

static string track_name_to_dir(const string &track_name)
{
    if (!pymisha_track_create::g_create_dir_override.empty())
        return pymisha_track_create::g_create_dir_override;

    if (!g_pmdb || !g_pmdb->is_initialized())
        TGLError("Database not initialized. Call gdb_init() first.");

    return g_pmdb->new_track_path(track_name);
}

static void ensure_track_dir(const string &track_dir)
{
    namespace fs = std::filesystem;
    fs::path p(track_dir);
    fs::create_directories(p.parent_path());
    fs::create_directories(p);
}

static int col_idx(PMDataFrame &df, const char *name)
{
    for (size_t i = 0; i < df.num_cols(); ++i) {
        if (!strcmp(df.col_name(i), name))
            return (int)i;
    }
    TGLError("Input data frame is missing '%s' column", name);
    return -1;
}

// Write a 4-byte sparse-track signature to `path`. Used for empty per-chrom
// files in non-indexed DBs. Uses low-level posix syscalls (open/write/close)
// so we can dispatch many in parallel via std::thread without the libc
// stdio FILE* mutex contention that fopen() introduces. A failure is reported
// back via `first_errno` so the caller can raise after all workers finish
// (misha's write_empty_sparse_signature).
static void write_empty_sparse_file_syscall(const string &path, int32_t sig,
                                            std::atomic<int> &first_errno)
{
    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0664);
    if (fd < 0) {
        int e = errno ? errno : EIO;
        int expected = 0;
        first_errno.compare_exchange_strong(expected, e);
        return;
    }
    ssize_t n = ::write(fd, &sig, sizeof(sig));
    int werr = (n != (ssize_t)sizeof(sig)) ? (errno ? errno : EIO) : 0;
    if (::close(fd) && !werr)   // NFS reports a failed write here
        werr = errno ? errno : EIO;
    if (werr) {
        int expected = 0;
        first_errno.compare_exchange_strong(expected, werr);
    }
}

// Create the empty per-chrom files for chroms not yet written. Dispatches
// the open/write/close syscalls across a small thread pool so the NFS
// server can pipeline create requests. On hg38 (455 chroms, 1 chrom with
// data) this drops ~1.0 s of wall time to ~0.5 s. Mirrors the sequential
// loop semantics: each chrom that was not touched by the main write loop
// gets a 4-byte signature file at its canonical 1d filename.
//
// Worker count is controlled by pymisha_track_create::g_create_empty_writers
// (set by the Python wrapper from pm.CONFIG -- multitasking off => 1,
// otherwise min(max_processes, hard cap)). Value 0 means "use default".
static void create_empty_sparse_files_parallel(const string &track_dir,
                                               const GenomeChromKey &chromkey,
                                               uint32_t num_chroms,
                                               const vector<bool> &created)
{
    // Collect target paths upfront so the workers do no chromkey lookup.
    const int32_t sig = GenomeTrack::FORMAT_SIGNATURES[GenomeTrack::SPARSE];
    vector<string> paths;
    paths.reserve(num_chroms);
    for (uint32_t cid = 0; cid < num_chroms; ++cid) {
        if (created[cid]) continue;
        paths.emplace_back(track_dir + "/" +
                           GenomeTrack::get_1d_filename(chromkey, (int)cid));
    }
    if (paths.empty()) return;

    // Default: 4 workers (empirically saturates NFSv3 CREATE pipelining
    // for the hg38-on-NFS case); user can override via pm.CONFIG. Hard cap
    // at 16 so a misconfigured max_processes can't spawn hundreds of
    // threads here -- empty-file creates don't benefit from more.
    int requested = pymisha_track_create::g_create_empty_writers;
    if (requested <= 0) requested = 4;
    if (requested > 16) requested = 16;
    unsigned nworkers = std::min<unsigned>((unsigned)requested,
                                           (unsigned)paths.size());
    std::atomic<int> first_errno{0};

    if (nworkers <= 1) {
        for (const string &p : paths)
            write_empty_sparse_file_syscall(p, sig, first_errno);
    } else {
        std::atomic<size_t> next{0};
        auto worker = [&]() {
            for (;;) {
                size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= paths.size()) return;
                write_empty_sparse_file_syscall(paths[i], sig, first_errno);
            }
        };

        // As many threads as start (misha 5.17.0): a thread that cannot start (e.g. under a limit
        // of processes) leaves its files to the others and to this thread, as the workers take
        // the next path until none is left. An exception here with joinable threads alive would
        // call std::terminate.
        vector<std::thread> threads;
        try {
            threads.reserve(nworkers - 1);
            for (unsigned t = 0; t < nworkers - 1; ++t)
                threads.emplace_back(worker);
        } catch (...) {
        }
        worker();  // current thread does its share
        for (auto &th : threads) th.join();
    }

    int e = first_errno.load();
    if (e != 0)
        TGLError("Failed to create empty chromosome track file: %s", strerror(e));
}

static void parse_track_data(PyObject *py_df, vector<TrackRec> &out)
{
    PMPY pm_df(py_df, false);
    PMDataFrame df(pm_df, "track_data");

    int ichrom = col_idx(df, "chrom");
    int istart = col_idx(df, "start");
    int iend = col_idx(df, "end");
    int ivalue = col_idx(df, "value");

    const GenomeChromKey &chromkey = g_pmdb->chromkey();
    out.clear();
    out.reserve(df.num_rows());

    for (size_t i = 0; i < df.num_rows(); ++i) {
        const char *chrom = df.val_str(i, ichrom);
        if (!chrom)
            continue;

        int chromid = chromkey.chrom2id(chrom);
        if (chromid < 0)
            continue;

        int64_t start = (int64_t)df.val_long(i, istart);
        int64_t end = (int64_t)df.val_long(i, iend);
        double value = df.val_double(i, ivalue);

        if (start < 0 || end <= start)
            continue;

        TrackRec rec;
        rec.chromid = chromid;
        rec.start = start;
        rec.end = end;
        rec.value = (float)value;
        out.push_back(rec);
    }

    // Records from gextract or giterator_intervals come sorted and distinct: no sort then, as
    // misha. Equal intervals still go through the sort, whose order of them is the order their
    // values are summed in.
    if (!is_strictly_sorted(out))
        sort(out.begin(), out.end(), less_rec);
}

static long parse_iterator_policy_local(PyObject *py_iterator, long default_policy, const char *context)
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

static PyObject *get_progress_cb_local(PyObject *py_config)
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

static void parse_intervals_from_df(PyObject *py_intervals, vector<GInterval> &intervals)
{
    PMPY pm_df(py_intervals, false);
    PMDataFrame df(pm_df, "intervals");

    int ichrom = -1, istart = -1, iend = -1;
    for (size_t i = 0; i < df.num_cols(); ++i) {
        if (!strcmp(df.col_name(i), "chrom")) ichrom = (int)i;
        else if (!strcmp(df.col_name(i), "start")) istart = (int)i;
        else if (!strcmp(df.col_name(i), "end")) iend = (int)i;
    }
    if (ichrom < 0 || istart < 0 || iend < 0)
        TGLError("intervals must contain 'chrom', 'start', and 'end' columns");

    const GenomeChromKey &chromkey = g_pmdb->chromkey();
    intervals.clear();
    intervals.reserve(df.num_rows());

    for (size_t i = 0; i < df.num_rows(); ++i) {
        const char *chrom = df.val_str(i, ichrom);
        int64_t start = (int64_t)df.val_long(i, istart);
        int64_t end = (int64_t)df.val_long(i, iend);
        if (!chrom)
            continue;
        int chromid = chromkey.chrom2id(chrom);
        if (chromid < 0)
            TGLError("Unknown chromosome: %s", chrom);
        if (start < 0 || end <= start)
            continue;
        intervals.emplace_back(chromid, start, end);
    }
}

} // namespace

PyObject *pm_track_create_sparse(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        const char *track = nullptr;
        PyObject *py_data = nullptr;
        if (!PyArg_ParseTuple(args, "sO", &track, &py_data))
            verror("Invalid arguments to pm_track_create_sparse");

        string track_name(track);
        check_new_track_name(track_name);

        string track_dir = track_name_to_dir(track_name);
        if (file_exists(track_dir))
            verror("Track directory already exists: %s", track_dir.c_str());
        ensure_track_dir(track_dir);

        vector<TrackRec> recs;
        parse_track_data(py_data, recs);

        for (size_t i = 1; i < recs.size(); ++i) {
            if (recs[i - 1].chromid == recs[i].chromid && recs[i].start < recs[i - 1].end) {
                verror("Sparse intervals must be non-overlapping within each chromosome");
            }
        }

        const GenomeChromKey &chromkey = g_pmdb->chromkey();
        const bool indexed_db = db_is_indexed();
        const uint32_t num_chroms = (uint32_t)chromkey.get_num_chroms();

        if (indexed_db) {
            // Direct write of track.dat + track.idx, bypassing per-chrom
            // files. Byte-identical to the per-chrom + convert pipeline:
            // for each chrom with data we emit [sparse signature (4 bytes,
            // little-endian int -8)] + N x [start(8) end(8) value(4)] in
            // chromid order; empty chroms contribute zero bytes. Mirrors
            // R misha 5.6.30 94a6446d.
            IndexedTrackWriter writer(track_dir, MishaTrackType::SPARSE, num_chroms);

            const int32_t sig = GenomeTrack::FORMAT_SIGNATURES[GenomeTrack::SPARSE];
            size_t cursor = 0;
            for (int chromid = 0; chromid < (int)num_chroms; ++chromid) {
                size_t begin = cursor;
                while (begin < recs.size() && recs[begin].chromid < chromid)
                    ++begin;
                size_t end = begin;
                while (end < recs.size() && recs[end].chromid == chromid)
                    ++end;
                cursor = end;

                if (begin == end) {
                    // Empty chrom: no per-chrom file would be created in
                    // indexed mode, so contribute zero bytes here.
                    writer.append_chrom(chromid, nullptr, 0);
                    continue;
                }

                writer.begin_chrom(chromid);
                writer.stream_bytes(&sig, sizeof(sig));
                for (size_t i = begin; i < end; ++i) {
                    const TrackRec &r = recs[i];
                    int64_t s = r.start;
                    int64_t e = r.end;
                    float v = r.value;
                    writer.stream_bytes(&s, sizeof(s));
                    writer.stream_bytes(&e, sizeof(e));
                    writer.stream_bytes(&v, sizeof(v));
                }
                writer.end_chrom();
            }
            writer.finish();
        } else {
            vector<bool> created(num_chroms, false);
            GenomeTrackSparse gtrack;
            int cur_chromid = -1;
            for (const auto &r : recs) {
                if (cur_chromid != r.chromid) {
                    cur_chromid = r.chromid;
                    string path = track_dir + "/" + GenomeTrack::get_1d_filename(chromkey, cur_chromid);
                    gtrack.init_write(path.c_str(), cur_chromid);
                    created[cur_chromid] = true;
                }
                GInterval interv(cur_chromid, r.start, r.end);
                gtrack.write_next_interval(interv, r.value);
            }
            // init_write() flushes each chromosome as it moves to the next; the
            // last one has nobody to flush it but us. Without this a full disk
            // truncates it silently and the create reports success.
            gtrack.flush_writes();
            // Empty per-chrom files: each is a 4-byte signature. For
            // genomes with many small alt contigs the create+close
            // roundtrip per file dominates on NFS (~2 ms / file -> -1.0 s
            // on hg38). Issue the open/write/close syscalls from a small
            // thread pool so the NFS server can pipeline create requests.
            // Empirically saturates at ~4 threads on NFSv3 (~2x speedup).
            create_empty_sparse_files_parallel(track_dir, chromkey, num_chroms, created);
        }

        return_none();
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return_err();
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return_err();
    }
}

// Per-bin aggregation knob added in R misha 5.6.32 (068a02a2, 5e69c2c8).
// WMEAN keeps the historical streaming-sum fast path; the others collect
// contributions into a small per-bin vector and reduce.
enum class DenseAggFunc {
    WMEAN,
    WSUM,
    MAX,
    MIN,
    WMEDIAN,
    COUNT,
    COVERAGE,
};

static DenseAggFunc parse_dense_agg_func(const char *s)
{
    if (!strcmp(s, "weighted.mean"))   return DenseAggFunc::WMEAN;
    if (!strcmp(s, "weighted.sum"))    return DenseAggFunc::WSUM;
    if (!strcmp(s, "max"))             return DenseAggFunc::MAX;
    if (!strcmp(s, "min"))             return DenseAggFunc::MIN;
    if (!strcmp(s, "weighted.median")) return DenseAggFunc::WMEDIAN;
    if (!strcmp(s, "count"))           return DenseAggFunc::COUNT;
    if (!strcmp(s, "coverage"))        return DenseAggFunc::COVERAGE;
    verror("Unknown func '%s' for gtrack_create_dense", s);
    return DenseAggFunc::WMEAN;  // unreachable
}

namespace {
struct Contribution {
    double value;
    double overlap;  // base-pair overlap with the bin
};
}  // namespace

static float reduce_bin(DenseAggFunc func, vector<Contribution> &contribs, double bin_width)
{
    if (contribs.empty()) {
        return (func == DenseAggFunc::COUNT)
                   ? 0.0f
                   : std::numeric_limits<float>::quiet_NaN();
    }

    switch (func) {
    case DenseAggFunc::WMEAN: {
        double sum = 0.0, w = 0.0;
        for (const auto &c : contribs) {
            sum += c.value * c.overlap;
            w   += c.overlap;
        }
        return w > 0.0 ? (float)(sum / w)
                       : std::numeric_limits<float>::quiet_NaN();
    }
    case DenseAggFunc::WSUM: {
        double sum = 0.0;
        for (const auto &c : contribs)
            sum += c.value * c.overlap;
        return (float)sum;
    }
    case DenseAggFunc::MAX: {
        double m = contribs[0].value;
        for (size_t i = 1; i < contribs.size(); ++i)
            if (contribs[i].value > m) m = contribs[i].value;
        return (float)m;
    }
    case DenseAggFunc::MIN: {
        double m = contribs[0].value;
        for (size_t i = 1; i < contribs.size(); ++i)
            if (contribs[i].value < m) m = contribs[i].value;
        return (float)m;
    }
    case DenseAggFunc::WMEDIAN: {
        // Lower weighted median: sort by value asc, accumulate overlap;
        // return first value whose running overlap reaches total/2.
        std::sort(contribs.begin(), contribs.end(),
                  [](const Contribution &a, const Contribution &b) {
                      return a.value < b.value;
                  });
        double total = 0.0;
        for (const auto &c : contribs) total += c.overlap;
        if (total <= 0.0)
            return std::numeric_limits<float>::quiet_NaN();
        double half = total / 2.0;
        double acc = 0.0;
        for (const auto &c : contribs) {
            acc += c.overlap;
            if (acc >= half) return (float)c.value;
        }
        return (float)contribs.back().value;  // defensive
    }
    case DenseAggFunc::COUNT:
        return (float)contribs.size();
    case DenseAggFunc::COVERAGE: {
        // sum(v_i * ov_i / bin_width). With v=1 and defval=0 this is the
        // average per-base signal in the bin (ChIP-seq pileup).
        if (bin_width <= 0.0)
            return std::numeric_limits<float>::quiet_NaN();
        double sum = 0.0;
        for (const auto &c : contribs)
            sum += c.value * (c.overlap / bin_width);
        return (float)sum;
    }
    }
    return std::numeric_limits<float>::quiet_NaN();  // unreachable
}

namespace {

// Turns the records of a chromosome, sorted by start (then by end), into the bins of a dense track as they
// arrive, and passes the bins to write a batch at a time. Records may overlap: a bin is reduced from the
// records in their order, and defval weighs the bases that no record with a value covers. Held are the
// records that reach into the next bin and, for the functions other than the weighted mean, the
// contributions to the current one.
class DenseBinner {
public:
    typedef std::function<void(const float *bins, size_t num_bins)> Write;

    DenseBinner(unsigned binsize, double defval, DenseAggFunc func, Write write) :
        m_binsize(binsize), m_defval(defval), m_func(func), m_write(std::move(write))
    {
        m_batch.reserve(BATCH_SIZE);
        if (func != DenseAggFunc::WMEAN)
            m_contribs.reserve(64);
    }

    void begin_chrom(uint64_t chrom_size)
    {
        m_chrom_size = chrom_size;
        m_carried.clear();
        begin_bin(0);
    }

    void add(int64_t start, int64_t end, float value)
    {
        while ((uint64_t)start >= m_end) {
            if (m_end >= m_chrom_size)   // the record starts past the chromosome end
                return;
            next_bin();
        }
        contribute(start, end, value);
        if ((uint64_t)end > m_end)
            m_carried.push_back(Carried{ end, value });
    }

    void end_chrom()
    {
        while (m_start < m_chrom_size)
            next_bin();
        flush();
    }

private:
    static constexpr size_t BATCH_SIZE = 10000;

    // A record that ends past the current bin
    struct Carried {
        int64_t end;
        float   value;
    };

    const uint64_t       m_binsize;
    const double         m_defval;
    const DenseAggFunc   m_func;
    Write                m_write;
    uint64_t             m_chrom_size{0};
    vector<float>        m_batch;
    vector<Carried>      m_carried;

    // The current bin
    uint64_t             m_start{0};
    uint64_t             m_end{0};
    // Its bases under at least one record with a value. Records may overlap, so this is the length of their
    // union, not the sum of their overlaps.
    uint64_t             m_covered{0};
    uint64_t             m_covered_end{0};
    double               m_sum{0};      // weighted mean
    uint64_t             m_weight{0};
    vector<Contribution> m_contribs;    // the other functions

    void begin_bin(uint64_t start)
    {
        m_start = start;
        m_end = std::min(start + m_binsize, m_chrom_size);
        m_covered = 0;
        m_covered_end = start;
        m_sum = 0;
        m_weight = 0;
        m_contribs.clear();
    }

    void contribute(int64_t start, int64_t end, float value)
    {
        if (std::isnan(value))
            return;

        uint64_t ov_start = std::max(m_start, (uint64_t)start);
        uint64_t ov_end = std::min(m_end, (uint64_t)end);
        uint64_t ov = ov_end - ov_start;

        if (m_func == DenseAggFunc::WMEAN) {
            m_sum += (double)value * (double)ov;
            m_weight += ov;
        } else
            m_contribs.push_back({ (double)value, (double)ov });
        // ov_start does not decrease along the sorted records
        if (ov_end > m_covered_end) {
            m_covered += ov_end - std::max(ov_start, m_covered_end);
            m_covered_end = ov_end;
        }
    }

    void next_bin()
    {
        uint64_t width = m_end - m_start;
        uint64_t uncovered = std::isnan(m_defval) ? 0 : width - m_covered;

        if (m_func == DenseAggFunc::WMEAN) {
            if (uncovered) {
                m_sum += m_defval * (double)uncovered;
                m_weight += uncovered;
            }
            m_batch.push_back(m_weight ? (float)(m_sum / (double)m_weight) : std::numeric_limits<float>::quiet_NaN());
        } else {
            // the count is of the records alone
            if (uncovered && m_func != DenseAggFunc::COUNT)
                m_contribs.push_back({ m_defval, (double)uncovered });
            m_batch.push_back(reduce_bin(m_func, m_contribs, (double)width));
        }
        if (m_batch.size() >= BATCH_SIZE)
            flush();

        begin_bin(m_start + m_binsize);
        if (m_start >= m_chrom_size)
            return;

        size_t num_carried = 0;
        for (const Carried &rec : m_carried) {
            if ((uint64_t)rec.end > m_start) {
                contribute(m_start, rec.end, rec.value);
                m_carried[num_carried++] = rec;
            }
        }
        m_carried.resize(num_carried);
    }

    void flush()
    {
        if (!m_batch.empty())
            m_write(m_batch.data(), m_batch.size());
        m_batch.clear();
    }
};

// Writes the records of an import into a track directory, a dense track of binsize bp bins or a sparse one
// (binsize 0). The chromosomes come in any order, each once. The directory is created with the first of them.
class ImportedTrack : public RecordSink {
public:
    ImportedTrack(const string &track_dir, unsigned binsize, double defval, DenseAggFunc func) :
        m_track_dir(track_dir), m_chromkey(g_pmdb->chromkey()), m_num_chroms((uint32_t)m_chromkey.get_num_chroms()),
        m_binsize(binsize), m_written(m_num_chroms, false),
        m_binner(binsize, defval, func, [this](const float *bins, size_t n) { write_bins(bins, n); }) {}

    void add(int chromid, int64_t start, int64_t end, float value) override
    {
        if (chromid != m_chromid) {
            end_chrom();
            begin_chrom(chromid);
        }
        if (m_binsize)
            m_binner.add(start, end, value);
        else if (m_indexed) {
            m_indexed->stream_bytes(&start, sizeof(start));
            m_indexed->stream_bytes(&end, sizeof(end));
            m_indexed->stream_bytes(&value, sizeof(value));
        } else
            m_sparse.write_next_interval(GInterval(chromid, start, end), value);
    }

    // After the last record: writes the chromosomes that had none
    void finish()
    {
        end_chrom();
        open();
        if (m_binsize) {
            for (uint32_t chromid = 0; chromid < m_num_chroms; ++chromid) {
                if (!m_written[chromid]) {
                    begin_chrom((int)chromid);
                    end_chrom();
                    check_interrupt();
                }
            }
        } else if (m_indexed) {
            for (uint32_t chromid = 0; chromid < m_num_chroms; ++chromid) {
                if (!m_written[chromid])
                    m_indexed->append_chrom((int)chromid, nullptr, 0);
            }
        } else
            create_empty_sparse_files_parallel(m_track_dir, m_chromkey, m_num_chroms, m_written);
        if (m_indexed)
            m_indexed->finish();
    }

private:
    const string                   m_track_dir;
    const GenomeChromKey          &m_chromkey;
    const uint32_t                 m_num_chroms;
    const unsigned                 m_binsize;
    bool                           m_opened{false};
    int                            m_chromid{-1};
    vector<bool>                   m_written;
    DenseBinner                    m_binner;
    GenomeTrackFixedBin            m_dense;
    GenomeTrackSparse              m_sparse;
    unique_ptr<IndexedTrackWriter> m_indexed;    // on an indexed database
    vector<uint64_t>               m_offsets;    // of each chromosome of a dense track in track.dat

    void open()
    {
        if (m_opened)
            return;
        m_opened = true;
        ensure_track_dir(m_track_dir);
        if (!db_is_indexed())
            return;
        m_indexed.reset(new IndexedTrackWriter(m_track_dir, m_binsize ? MishaTrackType::DENSE : MishaTrackType::SPARSE,
                                               m_num_chroms));
        uint64_t offset = 0;
        for (uint32_t chromid = 0; m_binsize && chromid < m_num_chroms; ++chromid) {
            m_offsets.push_back(offset);
            offset += sizeof(m_binsize) + (m_chromkey.get_chrom_size(chromid) + m_binsize - 1) / m_binsize * sizeof(float);
        }
    }

    void begin_chrom(int chromid)
    {
        open();
        m_chromid = chromid;
        m_written[chromid] = true;

        const string path = m_track_dir + "/" + GenomeTrack::get_1d_filename(m_chromkey, chromid);
        if (m_binsize) {
            if (m_indexed) {
                m_indexed->begin_chrom_at(chromid, m_offsets[chromid]);
                m_indexed->stream_bytes(&m_binsize, sizeof(m_binsize));
            } else
                m_dense.init_write(path.c_str(), m_binsize, chromid);
            m_binner.begin_chrom(m_chromkey.get_chrom_size(chromid));
        } else if (m_indexed) {
            const int32_t sig = GenomeTrack::FORMAT_SIGNATURES[GenomeTrack::SPARSE];
            m_indexed->begin_chrom(chromid);
            m_indexed->stream_bytes(&sig, sizeof(sig));
        } else
            m_sparse.init_write(path.c_str(), chromid);
    }

    void end_chrom()
    {
        if (m_chromid < 0)
            return;
        m_chromid = -1;
        if (m_binsize)
            m_binner.end_chrom();
        if (m_indexed)
            m_indexed->end_chrom();
        else if (m_binsize)
            m_dense.flush_writes();   // raised here, not lost when the file is closed
        else
            m_sparse.flush_writes();
    }

    void write_bins(const float *bins, size_t num_bins)
    {
        if (m_indexed)
            m_indexed->stream_bytes(bins, num_bins * sizeof(float));
        else
            m_dense.write_next_bins(bins, num_bins);
    }
};

// Sorts any number of records by chromosome, start and end; equal intervals keep the order they were added
// in. The records are sorted BUFFER_RECORDS at a time; past the first buffer, the sorted runs are kept in a
// temporary file of tmpdir (24 bytes per record) and merged.
class RecordSorter {
public:
    explicit RecordSorter(const string &tmpdir) : m_tmpdir(tmpdir) {}
    ~RecordSorter() { if (m_fp) fclose(m_fp); }

    RecordSorter(const RecordSorter &) = delete;
    RecordSorter &operator=(const RecordSorter &) = delete;

    void add(const TrackRec &rec)
    {
        if (m_recs.size() == BUFFER_RECORDS)
            write_run();
        m_recs.push_back(rec);
    }

    // Calls f with each record, in order
    template <class F> void for_each(F f)
    {
        if (!m_fp) {
            sort_buffer();
            for (const TrackRec &rec : m_recs)
                f(rec);
            return;
        }
        if (!m_recs.empty())
            write_run();
        if (fflush(m_fp))
            fail("write");

        // the buffers of all the runs together take about as much as the one they were sorted in
        const size_t run_buffer = std::max(BUFFER_RECORDS / m_runs.size(), (size_t)1024);
        vector<TrackRec>().swap(m_recs);

        auto after = [this](size_t a, size_t b) {
            const TrackRec &ra = m_runs[a].front(), &rb = m_runs[b].front();
            return less_rec(rb, ra) || (!less_rec(ra, rb) && a > b);
        };
        std::priority_queue<size_t, vector<size_t>, decltype(after)> heads(after);

        for (size_t irun = 0; irun < m_runs.size(); ++irun) {
            fill(m_runs[irun], run_buffer);
            heads.push(irun);
        }
        while (!heads.empty()) {
            size_t irun = heads.top();
            Run &run = m_runs[irun];

            heads.pop();
            f(run.front());
            if (++run.pos == run.recs.size())
                fill(run, run_buffer);
            if (run.pos < run.recs.size())
                heads.push(irun);
        }
    }

private:
    static constexpr size_t BUFFER_RECORDS = (size_t)1 << 21;   // 48 MB, and as much again to sort them

    struct Run {
        off_t            offset;       // of its first record that was not read yet
        size_t           num_left;     // records that were not read yet
        vector<TrackRec> recs;
        size_t           pos{0};

        Run(off_t _offset, size_t num_recs) : offset(_offset), num_left(num_recs) {}
        const TrackRec &front() const { return recs[pos]; }
    };

    const string     m_tmpdir;
    vector<TrackRec> m_recs;
    vector<Run>      m_runs;
    FILE            *m_fp{nullptr};

    [[noreturn]] void fail(const char *action)
    {
        TGLError("Failed to %s a temporary file in %s: %s", action, m_tmpdir.c_str(), strerror(errno));
    }

    void sort_buffer()
    {
        if (!is_strictly_sorted(m_recs))
            std::stable_sort(m_recs.begin(), m_recs.end(), less_rec);
    }

    void write_run()
    {
        if (!m_fp) {
            string path = m_tmpdir + "/pymisha-import-XXXXXX";
            int fd = mkstemp(&path[0]);

            if (fd < 0)
                fail("create");
            unlink(path.c_str());   // the file goes when it is closed, however the process ends
            m_fp = fdopen(fd, "w+b");
            if (!m_fp) {
                ::close(fd);
                fail("create");
            }
        }
        sort_buffer();
        m_runs.emplace_back(ftello(m_fp), m_recs.size());
        if (fwrite(m_recs.data(), sizeof(TrackRec), m_recs.size(), m_fp) != m_recs.size())
            fail("write");
        m_recs.clear();
        check_interrupt();
    }

    void fill(Run &run, size_t num_recs)
    {
        run.recs.resize(std::min(num_recs, run.num_left));
        run.pos = 0;
        if (run.recs.empty())
            return;
        if (fseeko(m_fp, run.offset, SEEK_SET))
            fail("read");
        if (fread(run.recs.data(), sizeof(TrackRec), run.recs.size(), m_fp) != run.recs.size())
            fail("read");
        run.offset += (off_t)(run.recs.size() * sizeof(TrackRec));
        run.num_left -= run.recs.size();
        check_interrupt();
    }
};

// Adds the records of a batch, (chrom ids, starts, ends, values): arrays of one length of int64, int64, int64
// and float64
void add_batch(PyObject *py_batch, RecordSorter &sorter)
{
    PyObject *py_cols[4];

    if (!PyArg_ParseTuple(py_batch, "OOOO", py_cols, py_cols + 1, py_cols + 2, py_cols + 3))
        throw_py_error();

    PMPY cols[4];
    for (int i = 0; i < 4; ++i) {
        cols[i].assign(PyArray_FROMANY(py_cols[i], i < 3 ? NPY_INT64 : NPY_FLOAT64, 1, 1, NPY_ARRAY_CARRAY_RO), true);
        if (!cols[i])
            throw_py_error();
        if (PMLEN(cols[i]) != PMLEN(cols[0]))
            verror("Columns of an import batch differ in length");
    }

    const int64_t *chromids = (const int64_t *)PyArray_DATA((PyArrayObject *)*cols[0]);
    const int64_t *starts = (const int64_t *)PyArray_DATA((PyArrayObject *)*cols[1]);
    const int64_t *ends = (const int64_t *)PyArray_DATA((PyArrayObject *)*cols[2]);
    const double *values = (const double *)PyArray_DATA((PyArrayObject *)*cols[3]);

    for (size_t i = 0; i < PMLEN(cols[0]); ++i)
        sorter.add(TrackRec{ starts[i], ends[i], (int)chromids[i], (float)values[i] });
}

// The records of a Python iterator of batches (add_batch), in any order, written sorted. In a sparse track
// they must not overlap.
void import_batches(PyObject *batches, const string &tmpdir, bool sparse, ImportedTrack &out)
{
    RecordSorter sorter(tmpdir);
    PMPY iter(PyObject_GetIter(batches), true);

    if (!iter)
        throw_py_error();
    while (1) {
        PMPY batch(PyIter_Next(iter), true);

        if (!batch) {
            if (PyErr_Occurred())
                throw_py_error();
            break;
        }
        add_batch(batch, sorter);
        check_interrupt();
    }

    int last_chromid = -1;
    int64_t last_end = 0;

    sorter.for_each([&](const TrackRec &rec) {
        if (sparse && rec.chromid == last_chromid && rec.start < last_end) {
            PyErr_SetString(PyExc_ValueError, "Sparse intervals must be sorted and non-overlapping per chromosome");
            throw_py_error();
        }
        last_chromid = rec.chromid;
        last_end = rec.end;
        out.add(rec.chromid, rec.start, rec.end, rec.value);
    });
}

}  // namespace

/*
 * pm_import_track(track, format, source, name, binsize, defval, func, tmpdir) -> dict | None
 *
 * Creates a track from the records of a file as they are read: a dense one of binsize bp bins, or a sparse
 * one (binsize 0). The memory does not depend on the number of records.
 *
 * format, source:
 *   "wig":     a Python binary file object of WIG / bedGraph text
 *   "bigwig":  the path of a bigWig file
 *   "records": a Python iterator of batches of records in any order, each a tuple of arrays: chrom ids,
 *              starts, ends (int64) and values (float64). The records must be intervals within their
 *              chromosome.
 * name is what messages call the file, tmpdir the directory for the temporary file that sorts more than
 * 2 million "records".
 *
 * Returns None for "records". For the others, a dict of what the file held, with the keys of pm_parse_bigwig
 * from "unknown" to "first_clipped" (for "wig", first_clipped starts with the line of the record), and
 *   - "not_wig": why the text is not a WIG / bedGraph file ("" if it is)
 *   - "error": why its records break the rules ("" if they do not)
 *   - "bad_record": the first record that is not an interval, (chrom, start, end), or None
 * If one of these is set, or if the database has none of the chromosomes the file names, no complete track
 * was written: the caller raises the error and discards the directory, if there is one.
 */
PyObject *pm_import_track(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        const char *track, *format, *name, *func_str, *tmpdir;
        PyObject *source;
        unsigned binsize;
        double defval;

        if (!PyArg_ParseTuple(args, "ssOsIdss", &track, &format, &source, &name, &binsize, &defval, &func_str, &tmpdir))
            return_err();

        string track_name(track);
        check_new_track_name(track_name);

        string track_dir = track_name_to_dir(track_name);
        if (file_exists(track_dir))
            verror("Track directory already exists: %s", track_dir.c_str());

        ImportedTrack out(track_dir, binsize, defval, parse_dense_agg_func(func_str));

        if (!strcmp(format, "records")) {
            import_batches(source, tmpdir, !binsize, out);
            out.finish();
            return_none();
        }

        const GenomeChromKey &chromkey = g_pmdb->chromkey();
        ImportReport report;

        if (!strcmp(format, "bigwig")) {
            const char *path = PyUnicode_AsUTF8(source);
            if (!path)
                return_err();
            read_bigwig(path, chromkey, out, report);
        } else if (!strcmp(format, "wig"))
            read_wig(source, name, chromkey, out, report);
        else
            verror("Unknown import format %s", format);

        if (!report.failed() && !report.no_chrom_matched())
            out.finish();

        PMPY result(PyDict_New(), true);
        PMPY not_wig(PyUnicode_DecodeUTF8(report.not_wig.data(), report.not_wig.size(), "backslashreplace"), true);
        PMPY error(PyUnicode_DecodeUTF8(report.error.data(), report.error.size(), "backslashreplace"), true);
        PMPY bad_record;
        if (report.bad_chromid >= 0)
            bad_record.assign(Py_BuildValue("(sLL)", chromkey.id2chrom(report.bad_chromid).c_str(),
                                            (long long)report.bad_start, (long long)report.bad_end), true);
        else
            bad_record.assign(Py_None);
        if (!result || !not_wig || !error || !bad_record || !report_to_dict(result, report) ||
            PyDict_SetItemString(result, "not_wig", not_wig) || PyDict_SetItemString(result, "error", error) ||
            PyDict_SetItemString(result, "bad_record", bad_record))
            return_err();
        return_py(result);
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return_err();
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return_err();
    }
}

PyObject *pm_track_create_dense(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        const char *track = nullptr;
        PyObject *py_data = nullptr;
        unsigned binsize = 0;
        double defval = std::numeric_limits<double>::quiet_NaN();
        const char *func_str = nullptr;

        if (!PyArg_ParseTuple(args, "sOIds", &track, &py_data, &binsize, &defval, &func_str))
            verror("Invalid arguments to pm_track_create_dense");

        if (binsize == 0)
            verror("binsize must be positive");

        const DenseAggFunc func = parse_dense_agg_func(func_str);

        string track_name(track);
        check_new_track_name(track_name);

        string track_dir = track_name_to_dir(track_name);
        if (file_exists(track_dir))
            verror("Track directory already exists: %s", track_dir.c_str());
        ensure_track_dir(track_dir);

        vector<TrackRec> recs;
        parse_track_data(py_data, recs);

        const GenomeChromKey &chromkey = g_pmdb->chromkey();
        const bool indexed_db = db_is_indexed();
        const uint32_t num_chroms = (uint32_t)chromkey.get_num_chroms();
        size_t data_idx = 0;

        // Optional indexed writer (constructed only when indexed_db).
        unique_ptr<IndexedTrackWriter> writer;
        if (indexed_db) {
            // Direct write of track.dat + track.idx. Dense per-chrom files
            // contain [binsize uint32 (4 bytes)] + [chrom_size/binsize x
            // float32] with NO format signature byte (see
            // GenomeTrackFixedBin::init_write). We mirror that byte layout
            // chunk-for-chunk into track.dat. Mirrors R misha 5.6.30 b2ca08cc.
            writer.reset(new IndexedTrackWriter(track_dir, MishaTrackType::DENSE, num_chroms));
        }

        GenomeTrackFixedBin gtrack;
        DenseBinner binner(binsize, defval, func, [&](const float *bins, size_t num_bins) {
            if (indexed_db)
                writer->stream_bytes(bins, num_bins * sizeof(float));
            else
                gtrack.write_next_bins(bins, num_bins);
        });

        for (int chromid = 0; chromid < (int)num_chroms; ++chromid) {
            if (indexed_db) {
                writer->begin_chrom(chromid);
                writer->stream_bytes(&binsize, sizeof(binsize));
            } else {
                string path = track_dir + "/" + GenomeTrack::get_1d_filename(chromkey, chromid);
                gtrack.init_write(path.c_str(), binsize, chromid);
            }

            while (data_idx < recs.size() && recs[data_idx].chromid < chromid)
                ++data_idx;
            binner.begin_chrom(chromkey.get_chrom_size(chromid));
            for (; data_idx < recs.size() && recs[data_idx].chromid == chromid; ++data_idx)
                binner.add(recs[data_idx].start, recs[data_idx].end, recs[data_idx].value);
            binner.end_chrom();

            if (indexed_db)
                writer->end_chrom();
            else
                // Raised here: a deferred ENOSPC/EDQUOT has nobody to report to
                // when the file is closed.
                gtrack.flush_writes();
        }

        if (indexed_db)
            writer->finish();

        return_none();
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return_err();
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return_err();
    }
}

// Writes the files of the chromosomes the scan of scanner (prepared) over intervals reaches: dense of
// binsize bp bins, or sparse (binsize 0); value(scanner) is the value of the scanner's current interval
template <class Value>
static void write_track_files(PMTrackExprScanner &scanner, const vector<GInterval> &intervals, const string &track_dir,
                              int64_t binsize, const Value &value)
{
    const GenomeChromKey &chromkey = g_pmdb->chromkey();
    int cur_chromid = -1;

    scanner.start(intervals);
    if (binsize > 0) {
        GenomeTrackFixedBin gtrack;
        for (; !scanner.isend(); scanner.next()) {
            const GInterval &interv = scanner.last_interval();
            if (interv.chromid != cur_chromid) {
                cur_chromid = interv.chromid;
                string path = track_dir + "/" + GenomeTrack::get_1d_filename(chromkey, cur_chromid);
                gtrack.init_write(path.c_str(), (unsigned)binsize, cur_chromid);
            }
            gtrack.write_next_bin(value(scanner));
        }
        gtrack.flush_writes();   // the last file written; see pm_track_create_sparse
    } else {
        GenomeTrackSparse gtrack;
        for (; !scanner.isend(); scanner.next()) {
            const GInterval &interv = scanner.last_interval();
            if (interv.chromid != cur_chromid) {
                cur_chromid = interv.chromid;
                string path = track_dir + "/" + GenomeTrack::get_1d_filename(chromkey, cur_chromid);
                gtrack.init_write(path.c_str(), cur_chromid);
            }
            gtrack.write_next_interval(interv, value(scanner));
        }
        gtrack.flush_writes();
    }
}

// The files of a track in track_dir from the scan of scanner (prepared) over intervals: see
// pymisha_track_create::create_by_scan. Returns the bin size of the track, 0 for a sparse one.
template <class Value>
static int64_t create_scanned_track(const string &track_dir, PMTrackExprScanner &scanner, const vector<GInterval> &intervals,
                                 PyObject *py_config, const char *func, const Value &value)
{
    const int64_t binsize = scanner.fixed_bin_size();   // 0: a sparse track
    const GenomeChromKey &chromkey = g_pmdb->chromkey();

    // As R misha's gtrack.create: kids of whole chromosomes, each writing the files of its
    // chromosomes, in a scope whose chromosomes are in order, so that every file is written by
    // one process in one go (a chromosome met again would be rewritten from its start). R
    // writes an indexed database's track.dat in one process; pymisha writes the per-chromosome
    // files there too, and converts them after, so it multitasks on both formats.
    std::vector<std::vector<SplitInterval>> plan;
    plan = plan_scan_kids(func, scanner, intervals, 0, 0);

    if (!plan.empty() && PyMisha::prepare4multitasking(plan.size(), 0, 0)) {
        fork_kids(plan, get_progress_cb_local(py_config),
                  [&](int, const std::vector<GInterval> &sub, const std::vector<uint64_t> &) {
            write_track_files(scanner, sub, track_dir, binsize, value);
            // a file whose last buffer failed to reach the disk when it was closed
            if (*BufferedFile::write_error())
                verror("%s", BufferedFile::write_error());
        });
    } else {
        PyObject *progress_cb = get_progress_cb_local(py_config);
        if (progress_cb) {
            scanner.set_progress_callback(progress_cb);
            scanner.report_progress(false);
        }
        write_track_files(scanner, intervals, track_dir, binsize, value);
    }

    // The chromosomes the scan did not reach: on a per-chromosome database every one gets a
    // file; on an indexed one a sparse track of no interval gets a file per chromosome too,
    // which tells the indexed conversion that the track is sparse
    // (the files there are, from one listing of the directory: a stat of each chromosome's file is
    // a round trip to a file server per chromosome)
    const bool indexed_db = db_is_indexed();
    vector<bool> created(chromkey.get_num_chroms(), false);
    bool any_created = false;
    std::set<string> names;
    for (const auto &entry : std::filesystem::directory_iterator(track_dir))
        names.insert(entry.path().filename().string());
    for (int chromid = 0; chromid < (int)chromkey.get_num_chroms(); ++chromid) {
        created[chromid] = names.count(GenomeTrack::get_1d_filename(chromkey, chromid)) > 0;
        any_created |= created[chromid];
    }
    if (!indexed_db || (!binsize && !any_created)) {
        GenomeTrackFixedBin dense;
        GenomeTrackSparse sparse;
        for (int chromid = 0; chromid < (int)chromkey.get_num_chroms(); ++chromid) {
            if (created[chromid])
                continue;
            string path = track_dir + "/" + GenomeTrack::get_1d_filename(chromkey, chromid);
            if (binsize)
                dense.init_write(path.c_str(), (unsigned)binsize, chromid);
            else
                sparse.init_write(path.c_str(), chromid);
        }
        dense.flush_writes();   // the last file written; see pm_track_create_sparse
        sparse.flush_writes();
    }
    return binsize;
}

bool pymisha_track_create::create_by_scan(const string &track_name, PMTrackExprScanner &scanner,
                                          const vector<GInterval> &intervals, PyObject *py_config, const char *func,
                                          int64_t binsize, const std::function<float(PMTrackExprScanner &)> &value)
{
    check_new_track_name(track_name);
    if (binsize > 0 && scanner.fixed_bin_size() != binsize)
        return false;

    string track_dir = track_name_to_dir(track_name);
    if (file_exists(track_dir))
        verror("Track directory already exists: %s", track_dir.c_str());
    ensure_track_dir(track_dir);
    create_scanned_track(track_dir, scanner, intervals, py_config, func, value);
    return true;
}

void pymisha_track_create::scope_intervals(PyObject *py_intervals, vector<GInterval> &intervals)
{
    parse_intervals_from_df(py_intervals, intervals);
}

PyObject *pm_track_create_expr(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        const char *track = nullptr;
        const char *expr = nullptr;
        PyObject *py_intervals = nullptr;
        PyObject *py_iterator = nullptr;
        PyObject *py_config = nullptr;
        PyObject *py_vtracks = nullptr;

        if (!PyArg_ParseTuple(args, "ssO|OOO", &track, &expr, &py_intervals, &py_iterator, &py_config, &py_vtracks))
            verror("Invalid arguments to pm_track_create_expr");
        if (py_vtracks == Py_None)
            py_vtracks = nullptr;

        string track_name(track);
        check_new_track_name(track_name);

        long iterator_policy = parse_iterator_policy_local(py_iterator, 0, "pm_track_create_expr");

        vector<GInterval> intervals;
        parse_intervals_from_df(py_intervals, intervals);
        // An intervals iterator (-1: the scope already cut to its intervals) of no intervals
        // makes an empty sparse track, as in misha
        if (intervals.empty() && iterator_policy != -1)
            verror("intervals are empty");

        string track_dir = track_name_to_dir(track_name);
        if (file_exists(track_dir))
            verror("Track directory already exists: %s", track_dir.c_str());
        ensure_track_dir(track_dir);

        PMTrackExprScanner scanner;
        scanner.prepare({string(expr)}, PMTrackExprScanner::REAL_T, iterator_policy, py_vtracks);
        const int64_t binsize = create_scanned_track(track_dir, scanner, intervals, py_config, "gtrack_create",
                                                     [](PMTrackExprScanner &s) { return (float)s.vdouble(); });

        // the bin size of the track written, 0 for a sparse one
        return PyLong_FromLongLong(binsize);
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return_err();
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return_err();
    }
}


namespace {

// gtrack_modify was the only pymisha writer that edited a track in place ("rb+"
// straight into the live file), so an interrupt, a bad expression or a full disk
// left the track durably half-old/half-new under its real name, structurally
// valid, with nothing to mark it as damaged. Worse than misha's on an indexed
// database, where "rb+" opens the consolidated track.dat and rewrites bins inside
// the shared file, and track.idx's CRC64 covers only (chrom_id, offset, length),
// never content - so nothing detects it afterwards.
//
// It is now staged like every other writer: the data files the modification
// touches are copied into a staging directory, the new values are written there,
// and the result is committed by renaming the staged files back over the
// originals. Until the commit the live track is untouched. Ported from misha
// 5.11.22 (src/GenomeTrackModify.cpp), including 5.11.24's fsync.
//
// Whole-track atomicity is only as good as the number of files: on an indexed
// database there is exactly one data file, so the commit is a single rename and
// is atomic. On a per-chromosome track it is one rename per touched chromosome,
// back to back with no interruptible work in between; each file is still
// individually consistent.
class Stager {
public:
    Stager(const string &track_dir, const string &stage_dir) :
        m_track_dir(track_dir), m_stage_dir(stage_dir),
        m_indexed(GenomeTrack::get_track_index(track_dir) != nullptr) {}

    bool enabled() const { return !m_stage_dir.empty(); }

    // Returns the path to open for update for this chromosome, copying whatever
    // backing file the chromosome lives in on first use.
    string stage(const string &chrom_filename)
    {
        if (m_indexed) {
            // All chromosomes share track.dat; the index is needed alongside it
            // so the staged copy resolves the same offsets.
            stage_file("track.idx", false);
            stage_file("track.dat", true);
        } else
            stage_file(chrom_filename, true);

        return m_stage_dir + "/" + chrom_filename;
    }

    // Renames the staged data files over the originals. Nothing else may be
    // interposed here: this is the commit. Each staged file is fsynced first and
    // the track directory after - a rename is atomic against other processes but
    // not against a machine death, which could otherwise leave the live name
    // pointing at bytes that never reached stable storage.
    void commit()
    {
        for (vector<string>::const_iterator i = m_committable.begin(); i != m_committable.end(); ++i)
            fsync_path(m_stage_dir + "/" + *i, false);

        for (vector<string>::const_iterator i = m_committable.begin(); i != m_committable.end(); ++i) {
            string src = m_stage_dir + "/" + *i;
            string dst = m_track_dir + "/" + *i;
            if (rename(src.c_str(), dst.c_str()))
                verror("Failed to commit %s to %s: %s", src.c_str(), dst.c_str(), strerror(errno));
        }

        if (!m_committable.empty())
            fsync_path(m_track_dir, true);

        m_committable.clear();
    }

private:
    string         m_track_dir;
    string         m_stage_dir;
    bool           m_indexed;
    set<string>    m_staged;
    vector<string> m_committable;

    // A directory fsync answers EINVAL on filesystems that do not implement it;
    // that means "unsupported", not "lost data".
    static void fsync_path(const string &path, bool is_dir)
    {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0)
            verror("Failed to open %s for fsync: %s", path.c_str(), strerror(errno));

        int rc = fsync(fd);
        int err = errno;
        close(fd);

        if (rc && !(is_dir && err == EINVAL))
            verror("Failed to fsync %s: %s", path.c_str(), strerror(err));
    }

    void stage_file(const string &name, bool committable)
    {
        if (!m_staged.insert(name).second)
            return;
        copy_file(m_track_dir + "/" + name, m_stage_dir + "/" + name);
        if (committable)
            m_committable.push_back(name);
    }

    static void copy_file(const string &src, const string &dst)
    {
        int in = ::open(src.c_str(), O_RDONLY);
        if (in < 0)
            verror("Cannot open %s: %s", src.c_str(), strerror(errno));

        int out = ::open(dst.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0666);
        if (out < 0) {
            int err = errno;
            ::close(in);
            verror("Cannot create %s: %s", dst.c_str(), strerror(err));
        }

        // The staged file is renamed over the original, so it must carry the
        // original's permissions rather than whatever the umask happens to be.
        struct stat st;
        if (!::fstat(in, &st))
            (void)::fchmod(out, st.st_mode & 07777);

        vector<char> buf(1 << 20);
        while (1) {
            ssize_t nread = ::read(in, &buf[0], buf.size());
            if (nread < 0) {
                if (errno == EINTR)
                    continue;
                int err = errno;
                ::close(in);
                ::close(out);
                verror("Reading %s: %s", src.c_str(), strerror(err));
            }
            if (!nread)
                break;

            ssize_t written = 0;
            while (written < nread) {
                ssize_t n = ::write(out, &buf[written], nread - written);
                if (n < 0) {
                    if (errno == EINTR)
                        continue;
                    int err = errno;
                    ::close(in);
                    ::close(out);
                    verror("Writing %s: %s", dst.c_str(), strerror(err));
                }
                written += n;
            }

            // A multi-GB track.dat must stay interruptible.
            try {
                check_interrupt();
            } catch (...) {
                ::close(in);
                ::close(out);
                throw;
            }
        }

        ::close(in);
        // close() is where a deferred ENOSPC/EDQUOT surfaces on some filesystems.
        if (::close(out))
            verror("Writing %s: %s", dst.c_str(), strerror(errno));
    }
};

}

PyObject *pm_modify(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        const char *track = nullptr;
        const char *expr = nullptr;
        PyObject *py_intervals = nullptr;
        long iterator_policy = 0;
        PyObject *py_vtracks = nullptr;
        const char *stage_dir = nullptr;

        if (!PyArg_ParseTuple(args, "ssOl|Oz", &track, &expr, &py_intervals, &iterator_policy, &py_vtracks, &stage_dir))
            verror("Invalid arguments to pm_modify");
        if (py_vtracks == Py_None)
            py_vtracks = nullptr;

        string track_name(track);
        if (!g_pmdb->track_exists(track_name))
            verror("%s", with_unlisted_hint(std::string("Track '") + track + "' does not exist", {track_name}).c_str());

        string track_dir = track_name_to_dir(track_name);

        vector<GInterval> intervals;
        parse_intervals_from_df(py_intervals, intervals);
        if (intervals.empty())
            verror("intervals are empty");

        PMTrackExprScanner scanner;
        vector<string> exprs = {string(expr)};
        scanner.begin(exprs, PMTrackExprScanner::REAL_T, intervals, iterator_policy, py_vtracks);

        PMFixedBinIterator *fitr = dynamic_cast<PMFixedBinIterator *>(scanner.get_iterator());
        if (!fitr)
            verror("gtrack_modify requires a fixed-bin (dense) iterator");

        GenomeTrackFixedBin gtrack;
        int cur_chromid = -1;
        Stager stager(track_dir, stage_dir ? string(stage_dir) : string());
        const GenomeTrack::ChromFiles &files = g_pmdb->chrom_files(track_dir);
        std::set<int> modified;

        for (; !scanner.isend(); scanner.next()) {
            const GInterval &interv = scanner.last_interval();

            if (interv.chromid != cur_chromid) {
                cur_chromid = interv.chromid;
                const string &fname = files.filename(cur_chromid);
                string path = track_dir + "/" + fname;
                // The values go to the staging copy; the live track keeps the old
                // ones until commit() below.
                if (stager.enabled()) {
                    gtrack.init_update(stager.stage(fname).c_str(), cur_chromid);
                    modified.insert(cur_chromid);
                } else
                    gtrack.init_update(path.c_str(), cur_chromid);
            }

            uint64_t bin_idx = interv.start / gtrack.get_bin_size();
            // A bin the track does not hold (an empty contig of an indexed track): there the write
            // would land in another chromosome's bytes of the shared track.dat
            if (bin_idx >= (uint64_t)gtrack.get_num_samples())
                verror("Cannot modify track %s: it holds no data on %s", track,
                       g_pmdb->chromkey().id2chrom(interv.chromid).c_str());
            gtrack.goto_bin(bin_idx);
            float v = (float)scanner.vdouble();
            gtrack.write_next_bin(v);
        }

        // Everything is written and reported before anything is published: a
        // short write must fail here, not silently at fclose() after commit.
        gtrack.flush_writes();
        // A chromosome's staged file is closed when the next one is opened, and a failure there
        // is only recorded (BufferedFile::write_error): it must stop the commit too.
        if (BufferedFile::write_error()[0])
            verror("%s", BufferedFile::write_error());
        stager.commit();

        // The commit replaced the file each modified chromosome was read from. Its other names (links to the
        // same file, copies with the same bytes, or files the read one hid) become names of the committed file,
        // so they do not differ from it and whatever links to them reads the new data (R's gtrack_modify).
        for (const GenomeTrack::ChromFiles::File &file : files.files()) {
            if (file.chromid < 0 || !modified.count(file.chromid))
                continue;
            const string &committed = files.filename(file.chromid);
            string name = track_dir + "/" + file.name;
            struct stat st1, st2;
            // not one that leads to the committed file already (a symlink to it)
            if (file.name != committed && (stat(name.c_str(), &st1) || stat((track_dir + "/" + committed).c_str(), &st2) ||
                                           st1.st_dev != st2.st_dev || st1.st_ino != st2.st_ino)) {
                string tmp = track_dir + "/." + file.name + ".link";  // hidden from the listing
                unlink(tmp.c_str());
                if (!link((track_dir + "/" + committed).c_str(), tmp.c_str()) && rename(tmp.c_str(), name.c_str()))
                    unlink(tmp.c_str());
            }
        }

        return_none();
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return_err();
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return_err();
    }
}

namespace {

// Running-sum window smoothers, as R misha's GenomeTrackSmooth.cpp: each sample updates the
// window sums instead of rescanning the whole window. A sample is written once the samples to
// its right are read; finish() writes the last ones of the chromosome.
class Smoother {
public:
    Smoother(GenomeTrackFixedBin &gtrack, unsigned num_samples_aside, bool smooth_nans) :
        m_gtrack(gtrack), m_smooth_nans(smooth_nans), m_counter(0), m_num_read_samples(0),
        m_num_samples(2 * num_samples_aside + 1), m_num_samples_aside(num_samples_aside),
        m_left_idx(0), m_peak_idx(num_samples_aside)
    {
        m_vals.resize(m_num_samples, numeric_limits<double>::quiet_NaN());
        m_inf_signs.resize(m_num_samples, 0);
    }
    virtual ~Smoother() {}

    virtual void set_next_sample(double sample) = 0;

    void finish()
    {
        for (unsigned i = 0; i <= m_num_samples_aside; ++i)
            set_next_sample(numeric_limits<double>::quiet_NaN());
    }

protected:
    // An infinite value stays out of the running sums, where it would leave a NaN (inf - inf) behind:
    // they hold a 0 for it, with its weight, and the infinite values of the window are counted, and their signs summed.

    // The new sample as the sums take it, which replaces the leftmost one of the window
    double take_sample(double sample)
    {
        return m_num_infs || std::isinf(sample) ? take_sample_infs(sample) : sample;
    }

    // (apart, so that the scan of finite values stays as fast)
    double __attribute__((noinline)) take_sample_infs(double sample)
    {
        signed char &sign = m_inf_signs[m_left_idx];
        if (sign) {
            --m_num_infs;
            m_sum_inf_signs -= sign;
        }
        sign = !std::isinf(sample) ? 0 : sample < 0 ? -1 : 1;
        if (!sign)
            return sample;
        ++m_num_infs;
        m_sum_inf_signs += sign;
        return 0;
    }

    // The mean of the window, given that of its sums
    double window_mean(double mean) const
    {
        if (!m_num_infs)
            return mean;
        if ((unsigned)abs(m_sum_inf_signs) < m_num_infs)    // of both signs
            return numeric_limits<double>::quiet_NaN();
        return m_sum_inf_signs < 0 ? -numeric_limits<double>::infinity() : numeric_limits<double>::infinity();
    }

    GenomeTrackFixedBin &m_gtrack;
    vector<signed char> m_inf_signs;    // of the samples in m_vals
    unsigned       m_num_infs{0};
    int            m_sum_inf_signs{0};
    bool           m_smooth_nans;
    int            m_counter;
    unsigned       m_num_read_samples;
    unsigned       m_num_samples;
    unsigned       m_num_samples_aside;
    vector<double> m_vals;
    unsigned       m_left_idx;
    unsigned       m_peak_idx;
};

class LinearRampSmoother : public Smoother {
public:
    LinearRampSmoother(GenomeTrackFixedBin &gtrack, unsigned num_samples_aside, double weight_thr, bool smooth_nans) :
        Smoother(gtrack, num_samples_aside, smooth_nans),
        m_weight_thr(weight_thr * (num_samples_aside + 1)),
        m_left_nans(num_samples_aside), m_right_nans(num_samples_aside + 1),
        m_left_weights_sum(0), m_right_weights_sum(0), m_left_vals_sum(0), m_right_vals_sum(0),
        m_left_weighted_vals_sum(0), m_right_weighted_vals_sum(0) {}

    void set_next_sample(double sample) override
    {
        if (m_num_read_samples > m_num_samples_aside) {
            float mean;
            double weight = m_left_weights_sum + m_right_weights_sum;

            if ((!m_smooth_nans && std::isnan(m_vals[m_peak_idx])) || !weight || weight < m_weight_thr)
                mean = numeric_limits<float>::quiet_NaN();
            else
                mean = window_mean((m_left_weighted_vals_sum + m_right_weighted_vals_sum) / weight);
            m_gtrack.write_next_bin(mean);
            m_counter++;
        } else
            m_num_read_samples++;

        // shift all elements left to the peak one position left
        m_left_weights_sum -= m_num_samples_aside - m_left_nans;
        m_left_weighted_vals_sum -= m_left_vals_sum;

        // release the leftmost element
        if (std::isnan(m_vals[m_left_idx]))
            m_left_nans--;
        else
            m_left_vals_sum -= m_vals[m_left_idx];

        // shift the peak element left
        if (std::isnan(m_vals[m_peak_idx])) {
            m_left_nans++;
            m_right_nans--;
        } else {
            m_left_weights_sum += m_num_samples_aside;
            m_left_vals_sum += m_vals[m_peak_idx];
            m_left_weighted_vals_sum += m_vals[m_peak_idx] * m_num_samples_aside;

            m_right_weights_sum -= m_num_samples_aside + 1;
            m_right_vals_sum -= m_vals[m_peak_idx];
            m_right_weighted_vals_sum -= m_vals[m_peak_idx] * (m_num_samples_aside + 1);
        }

        // shift all elements right to the peak one position left
        m_right_weights_sum += m_num_samples_aside - m_right_nans;
        m_right_weighted_vals_sum += m_right_vals_sum;

        // add the new element at the rightmost position
        sample = take_sample(sample);
        if (std::isnan(sample))
            m_right_nans++;
        else {
            m_right_weights_sum++;
            m_right_vals_sum += sample;
            m_right_weighted_vals_sum += sample;
        }
        m_vals[m_left_idx] = sample;

        if (++m_left_idx >= m_num_samples) m_left_idx = 0;
        if (++m_peak_idx >= m_num_samples) m_peak_idx = 0;

        // The running sums lose precision over time: recalculate them every half window of
        // written samples (the weights sums hold integers and stay exact). Not while the window
        // fills, when m_counter stays 0.
        if (m_num_read_samples > m_num_samples_aside && m_counter % m_num_samples_aside == 0) {
            double val;

            m_left_vals_sum = m_right_vals_sum = 0;
            m_left_weighted_vals_sum = m_right_weighted_vals_sum = 0;

            for (unsigned i = 1; i <= m_num_samples_aside; ++i) {
                // left of the peak
                val = m_vals[(m_peak_idx + m_num_samples - i) % m_num_samples];
                if (!std::isnan(val))
                    m_left_vals_sum += val;
                m_left_weighted_vals_sum += m_left_vals_sum;

                // right of the peak
                val = m_vals[(m_peak_idx + i) % m_num_samples];
                if (!std::isnan(val))
                    m_right_vals_sum += val;
                m_right_weighted_vals_sum += m_right_vals_sum;
            }

            // the peak itself (it is counted at the right)
            val = m_vals[m_peak_idx];
            if (!std::isnan(val)) {
                m_right_weighted_vals_sum += val * (m_num_samples_aside + 1);
                m_right_vals_sum += val;
            }
        }
    }

private:
    double   m_weight_thr;
    // left = the samples left to the peak, right = the peak sample and the samples right to it
    unsigned m_left_nans;
    unsigned m_right_nans;
    double   m_left_weights_sum;
    double   m_right_weights_sum;
    double   m_left_vals_sum;
    double   m_right_vals_sum;
    double   m_left_weighted_vals_sum;
    double   m_right_weighted_vals_sum;
};

class MeanSmoother : public Smoother {
public:
    MeanSmoother(GenomeTrackFixedBin &gtrack, unsigned num_samples_aside, double weight_thr, bool smooth_nans) :
        Smoother(gtrack, num_samples_aside, smooth_nans), m_weight_thr(weight_thr), m_weights_sum(0), m_vals_sum(0) {}

    void set_next_sample(double sample) override
    {
        if (m_num_read_samples > m_num_samples_aside) {
            float mean = (!m_smooth_nans && std::isnan(m_vals[m_peak_idx])) || !m_weights_sum || m_weights_sum < m_weight_thr ?
                numeric_limits<float>::quiet_NaN() : window_mean(m_vals_sum / m_weights_sum);
            m_gtrack.write_next_bin(mean);
            m_counter++;
        } else
            m_num_read_samples++;

        sample = take_sample(sample);
        if (!std::isnan(m_vals[m_left_idx])) {
            m_weights_sum--;
            m_vals_sum -= m_vals[m_left_idx];
        }

        if (!std::isnan(sample)) {
            m_weights_sum++;
            m_vals_sum += sample;
        }

        m_vals[m_left_idx] = sample;

        if (++m_left_idx >= m_num_samples) m_left_idx = 0;
        if (++m_peak_idx >= m_num_samples) m_peak_idx = 0;

        // The running sum loses precision over time: recalculate it every half window of
        // written samples. Not while the window fills, when m_counter stays 0.
        if (m_num_read_samples > m_num_samples_aside && m_counter % m_num_samples_aside == 0) {
            m_vals_sum = 0;
            for (vector<double>::iterator i = m_vals.begin(); i != m_vals.end(); ++i) {
                if (!std::isnan(*i))
                    m_vals_sum += *i;
            }
        }
    }

private:
    double m_weight_thr;
    double m_weights_sum;
    double m_vals_sum;
};

}  // namespace

// Smooths the expression of scanner (prepared) over intervals into the files of the chromosomes the
// scan reaches, a smoother per chromosome
static void smooth_track_files(PMTrackExprScanner &scanner, const vector<GInterval> &intervals,
                               const string &track_dir, int64_t binsize, unsigned num_samples_aside,
                               double weight_thr, bool smooth_nans, bool use_linear_ramp)
{
    const GenomeChromKey &chromkey = g_pmdb->chromkey();
    GenomeTrackFixedBin out_track;
    int cur_chromid = -1;
    std::unique_ptr<Smoother> smoother;

    for (scanner.start(intervals); !scanner.isend(); scanner.next()) {
        const GInterval &interv = scanner.last_interval();

        if (interv.chromid != cur_chromid) {
            // the previous chromosome's last bins, before init_write() moves to the next one
            if (smoother)
                smoother->finish();

            cur_chromid = interv.chromid;
            string path = track_dir + "/" + GenomeTrack::get_1d_filename(chromkey, cur_chromid);
            out_track.init_write(path.c_str(), (unsigned)binsize, cur_chromid);

            if (use_linear_ramp)
                smoother.reset(new LinearRampSmoother(out_track, num_samples_aside, weight_thr, smooth_nans));
            else
                smoother.reset(new MeanSmoother(out_track, num_samples_aside, weight_thr, smooth_nans));
        }

        smoother->set_next_sample(scanner.vdouble());
    }

    if (smoother)
        smoother->finish();
}

PyObject *pm_smooth(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        const char *track = nullptr;
        const char *expr = nullptr;
        PyObject *py_intervals = nullptr;
        long iterator_policy = 0;
        double winsize = 0;
        double weight_thr = 0;
        int smooth_nans = 0;
        const char *alg = nullptr;
        PyObject *py_vtracks = nullptr;

        if (!PyArg_ParseTuple(args, "ssOlddis|O", &track, &expr, &py_intervals, &iterator_policy, &winsize, &weight_thr, &smooth_nans, &alg, &py_vtracks))
            verror("Invalid arguments to pm_smooth");
        if (py_vtracks == Py_None)
            py_vtracks = nullptr;

        string track_name(track);
        check_new_track_name(track_name);

        string alg_str(alg);
        bool use_linear_ramp = false;
        if (alg_str == "LINEAR_RAMP")
            use_linear_ramp = true;
        else if (alg_str == "MEAN")
            use_linear_ramp = false;
        else
            verror("Invalid smoothing algorithm '%s'. Use 'LINEAR_RAMP' or 'MEAN'.", alg);

        vector<GInterval> intervals;
        parse_intervals_from_df(py_intervals, intervals);
        if (intervals.empty())
            verror("intervals are empty");

        string track_dir = track_name_to_dir(track_name);
        if (file_exists(track_dir))
            verror("Track directory already exists: %s", track_dir.c_str());
        ensure_track_dir(track_dir);

        PMTrackExprScanner scanner;
        scanner.prepare({string(expr)}, PMTrackExprScanner::REAL_T, iterator_policy, py_vtracks);
        const int64_t binsize = scanner.fixed_bin_size();
        if (!binsize)
            verror("gtrack_smooth requires a fixed-bin (dense) iterator");
        if (binsize < 0)
            verror("Failed to infer dense iterator binsize");

        // the window size is taken as a whole number, as R does
        unsigned num_samples_aside = (unsigned)(0.5 * std::floor(winsize) / binsize + 0.5);
        if (!num_samples_aside)
            verror("Smoothing window is narrow and does not cover any other values around the center");
        g_pymisha->verify_max_data_size(2 * (uint64_t)num_samples_aside + 1, "Smoothing window");

        auto smooth = [&](const vector<GInterval> &scope) {
            smooth_track_files(scanner, scope, track_dir, binsize, num_samples_aside, weight_thr, smooth_nans,
                               use_linear_ramp);
        };

        // As R misha's gtrack.smooth: kids of whole chromosomes, each smoothing its chromosomes into
        // their files (a chromosome is smoothed from its start to its end in one process)
        std::vector<std::vector<SplitInterval>> plan;
        plan = plan_scan_kids("gtrack_smooth", scanner, intervals, 0, 0);

        if (!plan.empty() && PyMisha::prepare4multitasking(plan.size(), 0, 0)) {
            fork_kids(plan, nullptr, [&](int, const std::vector<GInterval> &sub, const std::vector<uint64_t> &) {
                smooth(sub);
                // a file whose last buffer failed to reach the disk when it was closed
                if (*BufferedFile::write_error())
                    verror("%s", BufferedFile::write_error());
            });
        } else
            smooth(intervals);

        // the chromosomes the scan did not reach get a file on a per-chromosome database
        const GenomeChromKey &chromkey = g_pmdb->chromkey();
        if (!db_is_indexed()) {
            GenomeTrackFixedBin out_track;
            for (int chromid = 0; chromid < (int)chromkey.get_num_chroms(); ++chromid) {
                string path = track_dir + "/" + GenomeTrack::get_1d_filename(chromkey, chromid);
                if (!file_exists(path))
                    out_track.init_write(path.c_str(), (unsigned)binsize, chromid);
            }
        }

        return_none();
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return_err();
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return_err();
    }
}

PyObject *pm_set_create_dir_override(PyObject *self, PyObject *args)
{
    (void)self;
    const char *path = nullptr;
    if (!PyArg_ParseTuple(args, "s", &path))
        return nullptr;
    pymisha_track_create::g_create_dir_override.assign(path);
    Py_RETURN_NONE;
}

PyObject *pm_clear_create_dir_override(PyObject *self, PyObject *args)
{
    (void)self;
    (void)args;
    pymisha_track_create::g_create_dir_override.clear();
    Py_RETURN_NONE;
}

// Worker count for the empty-chrom signature-file dispatch inside
// pm_track_create_sparse. 0 means "default" (4 workers); 1 forces
// sequential. Thread-local so concurrent callers don't fight over
// a global. Python wrapper sets it from pm.CONFIG (multitasking +
// max_processes) before each pm_track_create_sparse call.
PyObject *pm_set_create_parallel_writers(PyObject *self, PyObject *args)
{
    (void)self;
    int n = 0;
    if (!PyArg_ParseTuple(args, "i", &n))
        return nullptr;
    pymisha_track_create::g_create_empty_writers = n;
    Py_RETURN_NONE;
}
