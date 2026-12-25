/*
 * PMTrackExpressionVars.cpp
 *
 * Manages track variables in expressions for pymisha
 */

#include <algorithm>
#include <cctype>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <limits>
#include <unistd.h>
#include <sys/stat.h>
#include <mutex>
#include <unordered_map>

#include <string>
#include "PMTrackExpressionVars.h"
#include "ReadAhead.h"
#include "TGLException.h"
#include "PWMScorer.h"
#include "PWMEditDistanceScorer.h"
#include "PWMLseEditDistanceScorer.h"
#include "PottsScorer.h"
#include "PMPottsParams.h"
#include "KmerCounter.h"
#include "MaskedBpCounter.h"
#include "GenomeSeqFetch.h"
#include "PMSeqEdited.h"
#include "BufferedFile.h"
#include "PMDb.h"
#include "TrackIndex.h"
#include "pmutils.h"

namespace {

// R misha's check of a dense track (TrackExprScanner): every chromosome the track holds
// has ceil(chromosome size / bin size) bins. A track whose files or index entries belong
// to other chromosomes fails it, e.g. an indexed track keyed by other chrom ids (such as
// one that pymisha 0.14 or earlier converted in a per-chromosome database).
void check_dense_num_bins_now(const std::string &track_name, const std::string &track_dir)
{
    const GenomeChromKey &chromkey = g_pmdb->chromkey();
    const int num_chroms = (int)chromkey.get_num_chroms();
    auto check = [&](int chromid, int64_t num_samples, int64_t bin_size) {
        const int64_t expected = (int64_t)ceil(chromkey.get_chrom_size(chromid) / (double)bin_size);
        if (num_samples != expected)
            TGLError("Number of bins in track %s, chrom %s do not match the chromosome size "
                     "(expecting: %lld, reading: %lld)",
                     track_name.c_str(), chromkey.id2chrom(chromid).c_str(),
                     (long long)expected, (long long)num_samples);
    };

    int32_t bin_size = 0;
    auto idx = GenomeTrack::get_track_index(track_dir);
    if (idx) {
        const std::string dat_path = track_dir + "/track.dat";
        for (const auto &entry : idx->get_all_entries()) {
            if (entry.length == 0)
                continue;
            if (!bin_size) {
                BufferedFile bf;
                if (bf.open(dat_path.c_str(), "rb"))
                    TGLError("Cannot open %s: %s", dat_path.c_str(), strerror(errno));
                if (bf.seek((long)entry.offset, SEEK_SET) ||
                    bf.read(&bin_size, sizeof(bin_size)) != sizeof(bin_size) || bin_size <= 0)
                    TGLError("Invalid fixed-bin header in %s", dat_path.c_str());
            }
            if (entry.length < sizeof(bin_size) || (entry.length - sizeof(bin_size)) % sizeof(float))
                TGLError("Invalid fixed-bin format in %s", dat_path.c_str());
            if ((int64_t)entry.chrom_id >= num_chroms)
                TGLError("Track %s index references chromosome id %u outside the current genome (stale index?)",
                         track_name.c_str(), entry.chrom_id);
            check((int)entry.chrom_id, (int64_t)((entry.length - sizeof(bin_size)) / sizeof(float)), bin_size);
        }
        return;
    }

    // a file per chromosome, named by any of its names (GenomeTrack::ChromFiles)
    const GenomeTrack::ChromFiles &files = g_pmdb->chrom_files(track_dir);
    for (int chromid : files.chromids()) {
        const std::string path = files.path(chromid);
        BufferedFile bf;
        if (bf.open(path.c_str(), "rb"))
            TGLError("Cannot open %s: %s", path.c_str(), strerror(errno));
        if (bf.read(&bin_size, sizeof(bin_size)) != sizeof(bin_size) || bin_size <= 0)
            TGLError("Invalid format of a dense track file %s", path.c_str());
        const uint64_t data_bytes = bf.file_size() - sizeof(bin_size);
        if (data_bytes % sizeof(float))
            TGLError("Invalid format of a dense track file %s", path.c_str());
        check(chromid, (int64_t)(data_bytes / sizeof(float)), bin_size);
    }
}

// The modification times of a track directory and of its track.idx (0 if none), which
// change when a file of the track is added, removed, renamed or its index rewritten.
std::pair<int64_t, int64_t> track_dir_mtimes(const std::string &track_dir)
{
    auto mtime = [](const std::string &path) -> int64_t {
        struct stat st;
        if (stat(path.c_str(), &st) != 0)
            return 0;
#ifdef __APPLE__
        const struct timespec &t = st.st_mtimespec;
#else
        const struct timespec &t = st.st_mtim;
#endif
        return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
    };
    return {mtime(track_dir), mtime(track_dir + "/track.idx")};
}

// check_dense_num_bins_now, skipped for a track already checked in this database since its
// files last changed. R checks on every call; that is an open per chromosome file, which
// made a small gextract of a dense hg38 track (455 files, over NFS) take 97 ms instead of 5.
void check_dense_num_bins(const std::string &track_name, const std::string &track_dir)
{
    static std::mutex mutex;
    static std::unordered_map<std::string, std::pair<std::string, std::pair<int64_t, int64_t>>> checked;
    const auto mtimes = track_dir_mtimes(track_dir);
    {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = checked.find(track_dir);
        if (it != checked.end() && it->second.first == g_pmdb->groot() && it->second.second == mtimes)
            return;
    }
    check_dense_num_bins_now(track_name, track_dir);
    std::lock_guard<std::mutex> lock(mutex);
    checked[track_dir] = {g_pmdb->groot(), mtimes};
}

}  // namespace

extern void convert_py_intervals(PyObject *py_intervals, std::vector<GInterval> &intervals);

// ---- helpers for reading Python spec dicts (same logic as PMVTrack.cpp) ----
namespace {

bool vt_str_to_bool(PyObject *obj, bool default_val) {
    if (!obj) return default_val;
    if (obj == Py_True) return true;
    if (obj == Py_False) return false;
    if (PyBool_Check(obj)) return obj == Py_True;
    if (PyNumber_Check(obj)) {
        PMPY tmp(PyNumber_Long(obj), true);
        if (!tmp) return default_val;
        long v = PyLong_AsLong(tmp);
        return v != 0;
    }
    return default_val;
}

int64_t vt_obj_to_int64(PyObject *obj, int64_t default_val, bool *found = nullptr) {
    if (!obj || obj == Py_None) {
        if (found) *found = false;
        return default_val;
    }
    if (found) *found = true;
    PMPY tmp(PyNumber_Long(obj), true);
    if (!tmp) {
        PyErr_Clear();
        return default_val;
    }
    return PyLong_AsLongLong(tmp);
}

double vt_obj_to_double(PyObject *obj, double default_val, bool *found = nullptr) {
    if (!obj || obj == Py_None) {
        if (found) *found = false;
        return default_val;
    }
    if (found) *found = true;
    PMPY tmp(PyNumber_Float(obj), true);
    if (!tmp) {
        PyErr_Clear();
        return default_val;
    }
    return PyFloat_AsDouble(tmp);
}

std::string vt_obj_to_string(PyObject *obj, const std::string &default_val) {
    if (!obj || obj == Py_None) return default_val;
    if (!PyUnicode_Check(obj)) return default_val;
    const char *s = PyUnicode_AsUTF8(obj);
    if (!s) return default_val;
    return std::string(s);
}

PyObject *vt_dict_get(PyObject *dict, const char *key) {
    if (!dict || !PyDict_Check(dict)) return nullptr;
    return PyDict_GetItemString(dict, key);
}

bool vt_parse_pssm(PyObject *obj, DnaPSSM &pssm, double prior) {
    if (!obj || obj == Py_None) return false;

    PMPY arr(PyArray_FROM_OTF(obj, NPY_DOUBLE, NPY_ARRAY_ALIGNED | NPY_ARRAY_FORCECAST), true);
    if (!arr || !PyArray_Check((PyArrayObject *)*arr) || PyArray_NDIM((PyArrayObject *)*arr) != 2) {
        PyErr_Clear();
        return false;
    }

    npy_intp rows = PyArray_DIM((PyArrayObject *)*arr, 0);
    npy_intp cols = PyArray_DIM((PyArrayObject *)*arr, 1);
    if (rows <= 0 || cols <= 0) return false;

    npy_intp len = rows;
    bool transposed = false;
    if (cols == 4) {
        len = rows;
        transposed = false;
    } else if (rows == 4) {
        len = cols;
        transposed = true;
    } else {
        return false;
    }

    pssm.resize((int)len);
    for (npy_intp i = 0; i < len; ++i) {
        double pa, pc, pg, pt;
        if (!transposed) {
            pa = *(double *)PyArray_GETPTR2((PyArrayObject *)*arr, i, 0);
            pc = *(double *)PyArray_GETPTR2((PyArrayObject *)*arr, i, 1);
            pg = *(double *)PyArray_GETPTR2((PyArrayObject *)*arr, i, 2);
            pt = *(double *)PyArray_GETPTR2((PyArrayObject *)*arr, i, 3);
        } else {
            pa = *(double *)PyArray_GETPTR2((PyArrayObject *)*arr, 0, i);
            pc = *(double *)PyArray_GETPTR2((PyArrayObject *)*arr, 1, i);
            pg = *(double *)PyArray_GETPTR2((PyArrayObject *)*arr, 2, i);
            pt = *(double *)PyArray_GETPTR2((PyArrayObject *)*arr, 3, i);
        }
        pssm[i] = DnaProbVec((float)pa, (float)pc, (float)pg, (float)pt);
    }

    if (prior > 0) {
        pssm.add_dirichlet_prior((float)prior);
    }
    return true;
}

// The mask of a filtered vtrack, spec["filter"]: intervals as _df2pymisha gives them, canonic
// (sorted, disjoint, touching intervals unified, as gvtrack_filter keeps them), or None (or no key)
// for none
std::shared_ptr<const Genome1DFilter> parse_filter(PyObject *py_filter)
{
    std::vector<GInterval> intervs;
    convert_py_intervals(py_filter, intervs);
    auto filter = std::make_shared<Genome1DFilter>();
    filter->per_chrom.resize(g_pmdb->chromkey().get_num_chroms());
    for (const GInterval &interv : intervs)
        filter->per_chrom[interv.chromid].emplace_back(interv.chromid, interv.start, interv.end, 0);
    return filter;
}

} // anonymous namespace

PMTrackExpressionVars::PMTrackExpressionVars()
    : m_bin_size(0),
      m_common_track_type(GenomeTrack::NUM_TYPES),
      m_common_track_type_valid(false)
{
}

PMTrackExpressionVars::~PMTrackExpressionVars()
{
}

void PMTrackExpressionVars::name2var(const std::string &name, std::string &var_name) const
{
    var_name = name;
    // Replace dots with underscores for Python variable name
    std::replace(var_name.begin(), var_name.end(), '.', '_');
}

PMTrackExpressionVars::TrackVar &PMTrackExpressionVars::add_track_var(const std::string &track_name)
{
    // Check if already exists
    auto it = m_var_map.find(track_name);
    if (it != m_var_map.end()) {
        return m_track_vars[it->second];
    }

    // Create new track variable
    m_track_vars.emplace_back();
    TrackVar &var = m_track_vars.back();
    var.name = track_name;
    name2var(track_name, var.var_name);
    var.values = nullptr;
    var.bin_size = 0;
    var.cur_chromid = -1;
    var.cur_chromid_valid = false;
    var.track_type = GenomeTrack::NUM_TYPES;

    // Check for variable name collision (e.g., "a.b" and "a_b" both normalize to "a_b")
    auto collision_it = m_varname_to_track.find(var.var_name);
    if (collision_it != m_varname_to_track.end() && collision_it->second != track_name) {
        TGLError("Track name collision: '%s' and '%s' both normalize to Python variable '%s'. "
                 "Rename one of the tracks to avoid ambiguity.",
                 track_name.c_str(), collision_it->second.c_str(), var.var_name.c_str());
    }
    m_varname_to_track[var.var_name] = track_name;

    // Get track path
    if (!g_pmdb || !g_pmdb->is_initialized()) {
        TGLError("Database not initialized");
    }

    var.track_path = g_pmdb->track_path(track_name);

    // Check track type
    // the directory listing of this call (PMDb::chrom_files), which the chromosomes' files are found in too
    GenomeTrack::Type track_type = g_pmdb->track_type(var.track_path);
    var.track_type = track_type;

    // These variables are read by a 1D iterator (R's TrackExpressionVars::init message)
    if (GenomeTrack::is_2d(track_type))
        TGLError("1D iterator is applied to a 2D track %s", track_name.c_str());

    if (!m_common_track_type_valid) {
        m_common_track_type = track_type;
        m_common_track_type_valid = true;
    } else if (track_type != m_common_track_type) {
        // R misha allows mixing the two 1D scalar formats - dense (FIXED_BIN)
        // and sparse (SPARSE) - in a single track expression, but only when an
        // explicit iterator is supplied (each track is read per iterator bin via
        // read_interval). Permit that combination and flag the expression as
        // mixed-format so implicit iterator inference refuses it (matching R's
        // "cannot implicitly determine iterator policy"). Any other type
        // mismatch (e.g. 1D vs 2D, arrays) remains unsupported.
        const bool a_scalar_1d = track_type == GenomeTrack::FIXED_BIN ||
                                 track_type == GenomeTrack::SPARSE ||
                                 track_type == GenomeTrack::ARRAYS;
        const bool b_scalar_1d = m_common_track_type == GenomeTrack::FIXED_BIN ||
                                 m_common_track_type == GenomeTrack::SPARSE ||
                                 m_common_track_type == GenomeTrack::ARRAYS;
        if (a_scalar_1d && b_scalar_1d) {
            // Keep m_common_track_type as the first track's type so any later
            // genuinely-incompatible track (2D/array) still trips this guard;
            // the sticky m_mixed_track_types flag is what callers consult.
            m_mixed_track_types = true;
        } else {
            TGLError("Mixed track types in expression are not supported: '%s' is %s, expected %s",
                     track_name.c_str(), GenomeTrack::TYPE_NAMES[track_type],
                     GenomeTrack::TYPE_NAMES[m_common_track_type]);
        }
    }

    if (track_type == GenomeTrack::FIXED_BIN) {
        check_dense_num_bins(track_name, var.track_path);

        // Create fixed bin track object
        var.track = std::make_unique<GenomeTrackFixedBin>();
        auto *fixed_bin = static_cast<GenomeTrackFixedBin *>(var.track.get());

        // Pre-load bin size from first available chromosome to enable proper iterator selection
        const GenomeChromKey &chromkey = g_pmdb->chromkey();
        for (unsigned i = 0; i < chromkey.get_num_chroms(); ++i) {
            std::string chrom_file = g_pmdb->chrom_files(var.track_path).filename(i);
            if (!chrom_file.empty()) {
                std::string full_path = var.track_path + "/" + chrom_file;
                fixed_bin->init_read(full_path.c_str(), i);
                var.bin_size = fixed_bin->get_bin_size();

                // The bin size the tracks share; dense tracks of different bin sizes are read
                // through an explicit iterator only (the implicit one is refused, as R misha)
                if (m_bin_size == 0 && !m_mixed_bin_sizes) {
                    m_bin_size = var.bin_size;
                } else if (m_bin_size != var.bin_size) {
                    m_bin_size = 0;
                    m_mixed_bin_sizes = true;
                }
                vdebug("Track '%s' bin size: %" PRId64 " (from chrom %d)\n",
                       track_name.c_str(), var.bin_size, i);
                break;
            }
        }
    } else if (track_type == GenomeTrack::SPARSE) {
        var.track = std::make_unique<GenomeTrackSparse>();
    } else if (track_type == GenomeTrack::ARRAYS) {
        // Array tracks reduce each bin's columns to a scalar (default: avg over
        // all columns) which is then aggregated over the iterator interval, just
        // like a sparse track. A column slice / reduction can be configured via
        // a vtrack (gvtrack.array.slice); a bare array name uses the default.
        var.track = std::make_unique<GenomeTrackArray>();
    } else {
        TGLError("Track type '%s' not yet supported for track: %s",
                 GenomeTrack::TYPE_NAMES[track_type], track_name.c_str());
    }

    m_var_map[track_name] = m_track_vars.size() - 1;
    return var;
}

void PMTrackExpressionVars::parse_exprs(const std::vector<std::string> &track_exprs,
                                        std::vector<std::string> &exprs4compile,
                                        PyObject *py_vtracks)
{
    m_track_vars.clear();
    m_var_map.clear();
    m_vtrack_vars.clear();
    m_vtrack_var_map.clear();
    m_varname_to_track.clear();
    m_bin_size = 0;
    m_mixed_bin_sizes = false;
    m_common_track_type = GenomeTrack::NUM_TYPES;
    m_common_track_type_valid = false;
    m_mixed_track_types = false;

    // Collect vtrack names from the dict so we can recognize them in expressions
    std::unordered_map<std::string, PyObject *> vtrack_specs;
    if (py_vtracks && PyDict_Check(py_vtracks)) {
        PyObject *key, *value;
        Py_ssize_t pos = 0;
        while (PyDict_Next(py_vtracks, &pos, &key, &value)) {
            if (PyUnicode_Check(key)) {
                vtrack_specs[PyUnicode_AsUTF8(key)] = value;
            }
        }
    }

    exprs4compile.resize(track_exprs.size());

    for (size_t iexpr = 0; iexpr < track_exprs.size(); ++iexpr) {
        const std::string &expr = track_exprs[iexpr];
        std::string &expr4compile = exprs4compile[iexpr];
        expr4compile = expr;

        // Scan for track/vtrack names in the expression
        // Track names contain letters, digits, underscores, and dots
        size_t pos = 0;
        while (pos < expr.size()) {
            // Skip non-identifier characters
            while (pos < expr.size() && !isalnum(expr[pos]) && expr[pos] != '_') {
                ++pos;
            }
            if (pos >= expr.size()) break;

            // Find end of potential identifier
            size_t start = pos;
            while (pos < expr.size() && (isalnum(expr[pos]) || expr[pos] == '_' || expr[pos] == '.')) {
                ++pos;
            }

            std::string name = expr.substr(start, pos - start);

            // Check if this is a vtrack name (check vtracks first, they shadow tracks)
            auto vit = vtrack_specs.find(name);
            if (vit != vtrack_specs.end()) {
                VTrackVar &vvar = add_vtrack_var(name, vit->second);
                // Replace vtrack name with variable name in expression
                size_t offset = expr4compile.size() - expr.size();
                expr4compile.replace(start + offset, name.size(), vvar.var_name);
                continue;
            }

            // Also check for dotted prefix matches against vtracks
            // (e.g., "my.vtrack" might appear as identifier "my.vtrack")
            if (name.find('.') != std::string::npos) {
                bool found_vtrack = false;
                // Try progressively shorter dotted prefixes
                size_t dot_pos = name.rfind('.');
                while (dot_pos != std::string::npos) {
                    std::string prefix = name.substr(0, dot_pos);
                    auto vit2 = vtrack_specs.find(prefix);
                    if (vit2 != vtrack_specs.end()) {
                        VTrackVar &vvar = add_vtrack_var(prefix, vit2->second);
                        size_t offset = expr4compile.size() - expr.size();
                        expr4compile.replace(start + offset, prefix.size(), vvar.var_name);
                        found_vtrack = true;
                        break;
                    }
                    if (dot_pos == 0) break;
                    dot_pos = name.rfind('.', dot_pos - 1);
                }
                if (found_vtrack) continue;
            }

            // Check if this is a physical track name
            if (g_pmdb->track_exists(name)) {
                TrackVar &var = add_track_var(name);

                // Replace track name with variable name in expression
                size_t offset = expr4compile.size() - expr.size();
                expr4compile.replace(start + offset, name.size(), var.var_name);
            }
        }
    }

    vdebug("Parsed expressions, found %lu track variables, %lu vtrack variables\n",
           m_track_vars.size(), m_vtrack_vars.size());
}

void PMTrackExpressionVars::define_py_vars(unsigned size, PMPY &ldict, bool use_python)
{
    npy_intp dims[1] = {(npy_intp)size};

    for (auto &var : m_track_vars) {
        if (use_python) {
            // Create NumPy array for this track variable
            var.py_var.assign(PyArray_SimpleNew(1, dims, NPY_DOUBLE), true);
            if (!var.py_var) {
                TGLError("Failed to create NumPy array for track variable: %s", var.name.c_str());
            }

            var.values = (double *)PyArray_DATA((PyArrayObject *)*var.py_var);

            // Add to local dictionary
            PyDict_SetItemString(ldict, var.var_name.c_str(), var.py_var);

            vdebug("Defined Python variable '%s' for track '%s' (size=%u)\n",
                   var.var_name.c_str(), var.name.c_str(), size);
        } else {
            // Use C++ vector storage
            var.cpp_values.resize(size);
            var.values = var.cpp_values.data();

            vdebug("Allocated C++ storage for track '%s' (size=%u)\n",
                   var.name.c_str(), size);
        }

        // Initialize with NaN
        for (unsigned i = 0; i < size; ++i) {
            var.values[i] = std::nan("");
        }
    }

    // Allocate arrays for vtrack variables (same pattern)
    for (auto &vvar : m_vtrack_vars) {
        if (use_python) {
            vvar.py_var.assign(PyArray_SimpleNew(1, dims, NPY_DOUBLE), true);
            if (!vvar.py_var) {
                TGLError("Failed to create NumPy array for vtrack variable: %s", vvar.name.c_str());
            }
            vvar.values = (double *)PyArray_DATA((PyArrayObject *)*vvar.py_var);
            PyDict_SetItemString(ldict, vvar.var_name.c_str(), vvar.py_var);
            vdebug("Defined Python variable '%s' for vtrack '%s' (size=%u)\n",
                   vvar.var_name.c_str(), vvar.name.c_str(), size);
        } else {
            vvar.cpp_values.resize(size);
            vvar.values = vvar.cpp_values.data();
            vdebug("Allocated C++ storage for vtrack '%s' (size=%u)\n",
                   vvar.name.c_str(), size);
        }
        for (unsigned i = 0; i < size; ++i) {
            vvar.values[i] = std::nan("");
        }
    }
}

uint64_t PMTrackExpressionVars::track_memory(int chromid, bool iterates) const
{
    uint64_t bytes = 0;
    auto add = [&](const std::string &path, GenomeTrack::Type type) {
        if (type != GenomeTrack::SPARSE && type != GenomeTrack::ARRAYS)
            return;
        uint64_t length = 0;
        if (auto index = GenomeTrack::get_track_index(path)) {
            if (auto entry = index->get_entry(chromid))
                length = entry->length;
        } else {
            struct stat st;
            if (!stat((path + "/" + g_pmdb->chrom_files(path).filename(chromid)).c_str(), &st))
                length = st.st_size;
        }
        // 20 bytes of a sparse track's file are an interval and its value, 36 in memory; an array
        // track has 24 bytes and 40, and its values
        const uint64_t held = length * 9 / 5;
        bytes += iterates ? 2 * held : held;
        iterates = false;
    };
    for (const TrackVar &var : m_track_vars)
        add(var.track_path, var.track_type);
    for (const VTrackVar &vvar : m_vtrack_vars)
        if (vvar.src_track)
            add(vvar.src_track_path, vvar.src_track_type);
    return bytes;
}

void PMTrackExpressionVars::set_vars(const GInterval &interval, unsigned idx)
{
    for (auto &var : m_track_vars) {
        if (var.track_type == GenomeTrack::SPARSE) {
            GenomeTrackSparse *sparse = static_cast<GenomeTrackSparse *>(var.track.get());

            if (var.cur_chromid != interval.chromid) {
                std::string chrom_file = g_pmdb->chrom_files(var.track_path).filename(interval.chromid);

                std::string full_path = var.track_path + "/" + chrom_file;
                // Indexed tracks have no per-chrom file (data is in track.dat via
                // track.idx); init_read reads through the index. Only gate on the
                // per-chrom file for the per-chromosome layout, else indexed
                // sparse tracks always read back NaN.
                const bool indexed =
                    access((var.track_path + "/track.idx").c_str(), F_OK) == 0;
                if (!indexed && access(full_path.c_str(), F_OK) != 0) {
                    var.cur_chromid = interval.chromid;
                    var.cur_chromid_valid = false;
                } else {
                    sparse->init_read(full_path.c_str(), interval.chromid);
                    var.cur_chromid = interval.chromid;
                    var.cur_chromid_valid = true;
                }
            }

            if (!var.cur_chromid_valid) {
                var.values[idx] = std::nan("");
                continue;
            }

            sparse->read_interval(interval);
            var.values[idx] = sparse->last_avg();
            continue;
        }

        if (var.track_type == GenomeTrack::ARRAYS) {
            GenomeTrackArray *array = static_cast<GenomeTrackArray *>(var.track.get());

            if (var.cur_chromid != interval.chromid) {
                std::string chrom_file = g_pmdb->chrom_files(var.track_path).filename(interval.chromid);
                std::string full_path = var.track_path + "/" + chrom_file;
                // Indexed tracks have no per-chrom file (data is in track.dat via
                // track.idx); init_read reads through the index. Only gate on the
                // per-chrom file for the per-chromosome layout.
                const bool indexed =
                    access((var.track_path + "/track.idx").c_str(), F_OK) == 0;
                if (!indexed && access(full_path.c_str(), F_OK) != 0) {
                    var.cur_chromid = interval.chromid;
                    var.cur_chromid_valid = false;
                } else {
                    array->init_read(full_path.c_str(), interval.chromid);
                    var.cur_chromid = interval.chromid;
                    var.cur_chromid_valid = true;
                }
            }

            if (!var.cur_chromid_valid) {
                var.values[idx] = std::nan("");
                continue;
            }

            array->read_interval(interval);
            var.values[idx] = array->last_avg();
            continue;
        }

        GenomeTrackFixedBin *fixed_bin = static_cast<GenomeTrackFixedBin *>(var.track.get());

        // Load chromosome if needed
        if (var.cur_chromid != interval.chromid)
            load_dense_chrom(var, interval.chromid);

        if (!var.cur_chromid_valid) {
            var.values[idx] = std::nan("");
            continue;
        }

        // Average the track over the WHOLE interval, matching R misha and the
        // sparse path above. The previous implementation point-sampled the
        // single native bin at the interval midpoint, which is only correct
        // when the iterator bin equals the native bin; for a coarsening
        // iterator (bin spans several native bins) it returned the midpoint
        // bin's value instead of the mean. read_interval() handles the cursor
        // and the common sequential single-bin case (its fast path) itself.
        fixed_bin->read_interval(interval);
        var.values[idx] = fixed_bin->last_avg();
    }

    // Evaluate virtual track variables
    const GenomeChromKey &chromkey = g_pmdb->chromkey();
    for (auto &vvar : m_vtrack_vars) {
        // a window shifted off the chromosome has no answer
        GInterval eval;
        if (!apply_shift(interval, vvar.sshift, vvar.eshift, chromkey, eval)) {
            vvar.values[idx] = std::nan("");
            continue;
        }

        // The pwm/potts sliding caches are keyed by position only; R clears them in
        // TrackExpressionVars::start_chrom, and frees the potts scorers' encoded stretch of the
        // previous chromosome.
        if (vvar.scorer && eval.chromid != vvar.scorer_chromid) {
            if (auto *pwm = dynamic_cast<PWMScorer *>(vvar.scorer.get()))
                pwm->invalidate_cache();
            else if (auto *potts = dynamic_cast<PottsScorer *>(vvar.scorer.get())) {
                potts->invalidate_cache();
                potts->release_chunk();
            }
            vvar.scorer_chromid = eval.chromid;
        }

        // Edits by iterator row: those of this interval's row
        if (vvar.scorer && vvar.seqfetch->has_row_edits() && vvar.seqfetch->set_row(m_edit_row, eval.chromid)) {
            if (auto *pwm = dynamic_cast<PWMScorer *>(vvar.scorer.get()))
                pwm->invalidate_cache();
            else if (auto *potts = dynamic_cast<PottsScorer *>(vvar.scorer.get()))
                potts->invalidate_cache();
        }

        // The piece this interval reads: the interval after its shifts plus the scorer's reach
        // (the unmasked parts of a filter lie inside it). Where an edit changes its length the
        // reads come from the piece's edited sequence, which the scores kept from other reads
        // do not describe.
        if (vvar.scorer && vvar.seqfetch->has_edits()) {
            const int64_t piece_end = std::min<int64_t>(eval.end + vvar.scorer->read_extension(),
                                                        (int64_t)chromkey.get_chrom_size(eval.chromid));
            if (vvar.seqfetch->set_piece(eval.chromid, eval.start, piece_end, chromkey)) {
                if (auto *pwm = dynamic_cast<PWMScorer *>(vvar.scorer.get()))
                    pwm->invalidate_cache();
                else if (auto *potts = dynamic_cast<PottsScorer *>(vvar.scorer.get()))
                    potts->invalidate_cache();
            }
        }

        if (vvar.filter)
            vvar.values[idx] = eval_filtered_vtrack(vvar, eval);
        else if (vvar.scorer)
            vvar.values[idx] = vvar.scorer->score_interval(eval, chromkey);
        else if (!vvar.src_track_name.empty())
            vvar.values[idx] = eval_value_based_vtrack(vvar, eval);
        else if (vvar.intervals_src)
            vvar.values[idx] = vvar.intervals_src->eval(eval);
        else
            vvar.values[idx] = std::nan("");
    }
}

void PMTrackExpressionVars::load_dense_chrom(TrackVar &var, int chromid)
{
    GenomeTrackFixedBin *fixed_bin = static_cast<GenomeTrackFixedBin *>(var.track.get());

    // Find the chromosome file in the track directory
    std::string chrom_file = g_pmdb->chrom_files(var.track_path).filename(chromid);

    if (chrom_file.empty()) {
        // Chromosome not found in track
        var.cur_chromid = chromid;
        var.cur_chromid_valid = false;
    } else {
        std::string full_path = var.track_path + "/" + chrom_file;
        fixed_bin->init_read(full_path.c_str(), chromid);
        var.cur_chromid = chromid;
        var.cur_chromid_valid = true;
        var.bin_size = fixed_bin->get_bin_size();
    }
    var.last_bin = -1;  // Reset sequential tracking on chrom change
}

bool PMTrackExpressionVars::dense_tracks_only() const
{
    if (m_track_vars.empty() && m_vtrack_vars.empty())
        return false;
    for (const auto &var : m_track_vars) {
        if (var.track_type != GenomeTrack::FIXED_BIN)
            return false;
    }
    for (const auto &vvar : m_vtrack_vars) {
        if (vvar.bulk_func == VTrackVar::BULK_NONE)
            return false;
    }
    return true;
}

// A virtual track and those that share its reader (its followers, see shared_primary_idx) at a time:
// the reader reads the run in one pass where it can (GenomeTrackFixedBin::read_intervals_sum_avg),
// and interval by interval as set_vars() does where it cannot.
void PMTrackExpressionVars::set_vtrack_vars_bulk(const GInterval *intervals, unsigned num_intervals, unsigned idx)
{
    const GenomeChromKey &chromkey = g_pmdb->chromkey();
    const int chromid = intervals[0].chromid;
    const int64_t chrom_size = (int64_t)chromkey.get_chrom_size(chromid);
    const double nan = std::numeric_limits<double>::quiet_NaN();

    for (size_t ivar = 0; ivar < m_vtrack_vars.size(); ++ivar) {
        VTrackVar &vvar = m_vtrack_vars[ivar];
        if (vvar.shared_primary_idx >= 0)
            continue;

        // where the group's sums and avgs go: the first variable of each kind
        double *sums = nullptr, *avgs = nullptr;
        for (size_t i = ivar; i < m_vtrack_vars.size(); ++i) {
            const VTrackVar &member = m_vtrack_vars[i];
            if (i != ivar && member.shared_primary_idx != (int)ivar)
                continue;
            double *&vals = member.bulk_func == VTrackVar::BULK_SUM ? sums : avgs;
            if (!vals)
                vals = member.values + idx;
        }

        GenomeTrackFixedBin *track = static_cast<GenomeTrackFixedBin *>(vvar.src_track.get());
        if (!load_src_chrom(vvar, chromid)) {
            for (double *vals : {sums, avgs}) {
                if (vals)
                    std::fill(vals, vals + num_intervals, nan);
            }
        } else if (!track->read_intervals_sum_avg(intervals, num_intervals, vvar.sshift, vvar.eshift, chrom_size, sums,
                                                  avgs)) {
            for (unsigned i = 0; i < num_intervals; ++i) {
                GInterval eval;
                const bool has_eval = apply_shift(intervals[i], vvar.sshift, vvar.eshift, chromkey, eval);
                if (has_eval)
                    track->read_interval(eval);
                if (sums)
                    sums[i] = has_eval ? track->last_sum() : nan;
                if (avgs)
                    avgs[i] = has_eval ? track->last_avg() : nan;
            }
        }

        for (size_t i = ivar; i < m_vtrack_vars.size(); ++i) {
            const VTrackVar &member = m_vtrack_vars[i];
            if (i != ivar && member.shared_primary_idx != (int)ivar)
                continue;
            const double *vals = member.bulk_func == VTrackVar::BULK_SUM ? sums : avgs;
            if (vals != member.values + idx)
                std::copy(vals, vals + num_intervals, member.values + idx);
        }
    }
}

// The value read_interval() gives an interval of a plain dense track whose bins are vals[0], ...,
// vals[n - 1]: the finite values summed in bin order in a double, divided by their number and rounded
// to float, or NaN when there is none
static inline double avg_of_bins(const float *vals, int64_t n)
{
    double sum = 0;
    uint64_t num_vs = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (std::isfinite(vals[i])) {
            sum += vals[i];
            ++num_vs;
        }
    }
    return num_vs ? (double)(float)(sum / num_vs) : (double)std::numeric_limits<float>::quiet_NaN();
}

// avg_of_bins of four tracks' bins, vals[k][0], ..., vals[k][n[k] - 1], into *avgs[k]: the four sums'
// adds interleaved in one loop, each sum still adding its own track's finite bins in bin order
static inline void avg_of_bins4(const float *const *vals, const int64_t *n, double *const *avgs)
{
    const float *v0 = vals[0], *v1 = vals[1], *v2 = vals[2], *v3 = vals[3];
    double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    uint64_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    const int64_t num = std::min(std::min(n[0], n[1]), std::min(n[2], n[3]));

    for (int64_t i = 0; i < num; ++i) {
        if (std::isfinite(v0[i])) {
            s0 += v0[i];
            ++c0;
        }
        if (std::isfinite(v1[i])) {
            s1 += v1[i];
            ++c1;
        }
        if (std::isfinite(v2[i])) {
            s2 += v2[i];
            ++c2;
        }
        if (std::isfinite(v3[i])) {
            s3 += v3[i];
            ++c3;
        }
    }

    const double sums[4] = {s0, s1, s2, s3};
    const uint64_t counts[4] = {c0, c1, c2, c3};
    for (int k = 0; k < 4; ++k) {
        double sum = sums[k];
        uint64_t num_vs = counts[k];
        for (int64_t i = num; i < n[k]; ++i) {
            if (std::isfinite(vals[k][i])) {
                sum += vals[k][i];
                ++num_vs;
            }
        }
        *avgs[k] = num_vs ? (double)(float)(sum / num_vs) : (double)std::numeric_limits<float>::quiet_NaN();
    }
}

void PMTrackExpressionVars::set_vars_bins(const GInterval *intervals, int64_t first_bin, unsigned num_bins,
                                          int64_t bin_size, unsigned idx)
{
    const GInterval &interval = intervals[num_bins - 1];

    for (auto &var : m_track_vars) {
        if (var.cur_chromid != interval.chromid)
            load_dense_chrom(var, interval.chromid);

        double *vals = var.values + idx;
        if (!var.cur_chromid_valid) {
            for (unsigned i = 0; i < num_bins; ++i)
                vals[i] = std::numeric_limits<double>::quiet_NaN();
            continue;
        }

        GenomeTrackFixedBin *track = static_cast<GenomeTrackFixedBin *>(var.track.get());
        const int64_t track_bin_size = var.bin_size;
        if (track_bin_size == bin_size) {
            // One bin an interval, in place when the track is mapped
            int64_t num_read = 0;
            const float *bin_vals = track->mapped_bins(first_bin, num_bins, num_read);
            if (!bin_vals) {
                num_read = track->read_bins_bulk(first_bin, num_bins, m_bin_vals);
                bin_vals = m_bin_vals.data();
            }

            // The value read_interval() gives for one bin, (float)(0. + v): NaN for a stored NaN or
            // inf, +0 for a stored -0, and NaN for a bin past the end of the data
            for (int64_t i = 0; i < num_read; ++i)
                vals[i] = std::isfinite(bin_vals[i]) ? 0. + bin_vals[i] : std::numeric_limits<double>::quiet_NaN();
            for (int64_t i = num_read; i < (int64_t)num_bins; ++i)
                vals[i] = std::numeric_limits<double>::quiet_NaN();
        } else {
            // The track's bins sbin, ..., ebin - 1 of each interval, as read_interval() finds them; in
            // place from one read of the run when the track is mapped
            const int64_t run_sbin = intervals[0].start / track_bin_size;
            const int64_t run_ebin = (int64_t)ceil(interval.end / (double)track_bin_size);
            int64_t num_read = 0;
            const float *bin_vals = track->mapped_bins(run_sbin, run_ebin - run_sbin, num_read);

            for (unsigned i = 0; i < num_bins; ++i) {
                const int64_t sbin = intervals[i].start / track_bin_size;
                const int64_t ebin = (int64_t)ceil(intervals[i].end / (double)track_bin_size);

                if (bin_vals) {
                    const int64_t n = std::min(ebin, run_sbin + num_read) - sbin;
                    vals[i] = n > 0 ? avg_of_bins(bin_vals + (sbin - run_sbin), n)
                                    : (double)std::numeric_limits<float>::quiet_NaN();
                } else {
                    const int64_t n = track->read_bins_bulk(sbin, ebin - sbin, m_bin_vals);
                    vals[i] = avg_of_bins(m_bin_vals.data(), n);
                }
            }
        }
    }

    if (!m_vtrack_vars.empty())
        set_vtrack_vars_bulk(intervals, num_bins, idx);
}

void PMTrackExpressionVars::set_vars_intervals(const GInterval *intervals, unsigned num_intervals)
{
    struct DenseTrack {
        GenomeTrackFixedBin *track;
        int64_t bin_size;
        double *vals;
    };
    std::vector<DenseTrack> tracks;
    uint64_t budget = ReadAhead::buffer_bytes();

    // a run of intervals of one chromosome at a time
    for (unsigned first = 0, last; first < num_intervals; first = last) {
        const int chromid = intervals[first].chromid;
        for (last = first + 1; last < num_intervals && intervals[last].chromid == chromid; ++last)
            ;

        tracks.clear();
        for (auto &var : m_track_vars) {
            if (var.cur_chromid != chromid)
                load_dense_chrom(var, chromid);
            if (var.cur_chromid_valid)
                tracks.push_back({static_cast<GenomeTrackFixedBin *>(var.track.get()), var.bin_size, var.values});
            else {
                for (unsigned i = first; i < last; ++i)
                    var.values[i] = std::nan("");
            }
        }
        read_ahead(intervals + first, last - first, budget);

        // Interval by interval, every track's bins of the interval: the tracks' reads of one interval
        // are independent of each other, which a track at a time over the run would not overlap. Mapped
        // tracks are averaged four at a time in one loop, so that their loads and add chains overlap too.
        for (unsigned i = first; i < last; ++i) {
            const float *held_vals[4];
            int64_t held_n[4];
            double *held_avgs[4];
            int num_held = 0;

            for (const DenseTrack &t : tracks) {
                // the bins read_interval() reads, and their average
                const int64_t sbin = intervals[i].start / t.bin_size;
                const int64_t ebin = (int64_t)ceil(intervals[i].end / (double)t.bin_size);
                int64_t num_read = 0;
                const float *bin_vals = t.track->mapped_bins(sbin, ebin - sbin, num_read);
                if (!bin_vals) {
                    num_read = t.track->read_bins_bulk(sbin, ebin - sbin, m_bin_vals);
                    t.vals[i] = avg_of_bins(m_bin_vals.data(), num_read);
                    continue;
                }

                held_vals[num_held] = bin_vals;
                held_n[num_held] = num_read;
                held_avgs[num_held] = t.vals + i;
                if (++num_held == 4) {
                    avg_of_bins4(held_vals, held_n, held_avgs);
                    num_held = 0;
                }
            }

            for (int k = 0; k < num_held; ++k)
                *held_avgs[k] = avg_of_bins(held_vals[k], held_n[k]);
        }

        if (!m_vtrack_vars.empty())
            set_vtrack_vars_bulk(intervals + first, last - first, first);
    }
}

void PMTrackExpressionVars::read_ahead(const GInterval *intervals, unsigned num_intervals, uint64_t &budget)
{
    if (!num_intervals || !budget || !ReadAhead::enabled())
        return;

    const int chromid = intervals[0].chromid;
    const int64_t chrom_size = (int64_t)g_pmdb->chromkey().get_chrom_size(chromid);
    for (auto &var : m_track_vars) {
        if (var.track_type != GenomeTrack::FIXED_BIN)
            continue;
        if (var.cur_chromid != chromid)
            load_dense_chrom(var, chromid);
        if (var.cur_chromid_valid)
            static_cast<GenomeTrackFixedBin *>(var.track.get())->read_ahead(intervals, num_intervals, 0, 0, chrom_size,
                                                                            budget);
    }
    for (auto &vvar : m_vtrack_vars) {
        // a follower reads through its primary's reader (shared_primary_idx)
        if (vvar.shared_primary_idx >= 0 || vvar.bulk_func == VTrackVar::BULK_NONE ||
            vvar.src_track_type != GenomeTrack::FIXED_BIN || !vvar.src_track)
            continue;
        if (load_src_chrom(vvar, chromid))
            static_cast<GenomeTrackFixedBin *>(vvar.src_track.get())->read_ahead(intervals, num_intervals, vvar.sshift,
                                                                                 vvar.eshift, chrom_size, budget);
    }
}

const PMTrackExpressionVars::TrackVar *PMTrackExpressionVars::var(const char *name) const
{
    auto it = m_var_map.find(name);
    if (it != m_var_map.end()) {
        return &m_track_vars[it->second];
    }
    return nullptr;
}

const double *PMTrackExpressionVars::values_of(const std::string &var_name) const
{
    for (const TrackVar &v : m_track_vars)
        if (v.var_name == var_name)
            return v.values;
    for (const VTrackVar &v : m_vtrack_vars)
        if (v.var_name == var_name)
            return v.values;
    return nullptr;
}

const PMTrackExpressionVars::VTrackVar *PMTrackExpressionVars::vtrack_var(const char *name) const
{
    auto it = m_vtrack_var_map.find(name);
    if (it != m_vtrack_var_map.end()) {
        return &m_vtrack_vars[it->second];
    }
    return nullptr;
}

void PMTrackExpressionVars::pad_tail_with_nan(unsigned start_idx, unsigned end_idx)
{
    for (auto &var : m_track_vars) {
        if (var.values) {
            for (unsigned i = start_idx; i < end_idx; ++i) {
                var.values[i] = std::nan("");
            }
        }
    }
    for (auto &vvar : m_vtrack_vars) {
        if (vvar.values) {
            for (unsigned i = start_idx; i < end_idx; ++i) {
                vvar.values[i] = std::nan("");
            }
        }
    }
}

// ---- apply_shift: clamp interval to chromosome bounds ----

bool PMTrackExpressionVars::apply_shift(const GInterval &in, int64_t sshift, int64_t eshift,
                                         const GenomeChromKey &chromkey, GInterval &out)
{
    out = in;
    int64_t start = in.start + sshift;
    int64_t end = in.end + eshift;
    if (start < 0) start = 0;
    int64_t chrom_size = (int64_t)chromkey.get_chrom_size(in.chromid);
    if (end > chrom_size) end = chrom_size;
    out.start = start;
    out.end = end;
    return out.start < out.end;
}

// ---- add_vtrack_var: register a vtrack and build its scorer ----

PMTrackExpressionVars::VTrackVar &PMTrackExpressionVars::add_vtrack_var(
    const std::string &vtrack_name, PyObject *spec)
{
    // Check if already exists
    auto it = m_vtrack_var_map.find(vtrack_name);
    if (it != m_vtrack_var_map.end()) {
        return m_vtrack_vars[it->second];
    }

    m_vtrack_vars.emplace_back();
    VTrackVar &vvar = m_vtrack_vars.back();
    vvar.name = vtrack_name;
    // Use a distinct prefix to avoid collisions with physical track variable names
    // (e.g., track "foo.bar" -> "foo_bar" but vtrack "foo_bar" -> "__pmvt_foo_bar")
    vvar.var_name = "__pmvt_";
    for (char c : vtrack_name) {
        vvar.var_name += (c == '.') ? '_' : c;
    }
    vvar.py_spec = spec;  // borrowed reference

    // Parse common fields
    vvar.sshift = vt_obj_to_int64(vt_dict_get(spec, "sshift"), 0);
    vvar.eshift = vt_obj_to_int64(vt_dict_get(spec, "eshift"), 0);

    std::string func = vt_obj_to_string(vt_dict_get(spec, "func"), "avg");
    std::transform(func.begin(), func.end(), func.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    vvar.func = func;

    // Parse param
    PyObject *params_obj = vt_dict_get(spec, "params");
    if (params_obj && PyList_Check(params_obj) && PyList_Size(params_obj) > 0) {
        params_obj = PyList_GetItem(params_obj, 0);
    }
    vvar.param = vt_obj_to_double(params_obj, std::numeric_limits<double>::quiet_NaN());
    // The mask: virtual tracks given the same object (one mask on many virtual tracks) share it
    PyObject *py_filter = vt_dict_get(spec, "filter");
    if (py_filter && py_filter != Py_None) {
        std::shared_ptr<const Genome1DFilter> &filter = m_filters[py_filter];
        if (!filter)
            filter = parse_filter(py_filter);
        vvar.filter = filter;
    }

    // Determine vtrack type from func and src
    PyObject *py_src = vt_dict_get(spec, "src");
    bool is_seq_func = (func.rfind("pwm", 0) == 0 || func.rfind("potts", 0) == 0 ||
                        func == "kmer.count" || func == "kmer.frac" ||
                        func == "masked.count" || func == "masked.frac");

    if (is_seq_func && (!py_src || py_src == Py_None)) {
        // Sequence-based vtrack
        build_vtrack_scorer(vvar, spec);
    } else if (py_src && py_src != Py_None && PyUnicode_Check(py_src)) {
        // Physical track source — value-based vtrack
        setup_value_based_vtrack(vvar, spec, func);

        // Vtrack-instance dedup (dense only): if another dense vtrack already
        // reads the same source track with the same sshift/eshift, share its
        // reader instead of reading the source again. The primary owns the
        // reader (union of all funcs registered); this follower extracts its own
        // last_<func>() after the primary's read (set_vars evaluates vvars in
        // registration order, so the primary runs first for each interval).
        // Plain "min"/"max" are excluded: with another func on the reader neither
        // that one's sliding window nor theirs (window_extremes) could be used.
        // Such vtracks stay standalone.
        if (vvar.src_track_type == GenomeTrack::FIXED_BIN && !vvar.filter &&
            vvar.func != "min" && vvar.func != "max") {
            std::string key = vvar.src_track_name + "\x1f" +
                              std::to_string(vvar.sshift) + "\x1f" +
                              std::to_string(vvar.eshift);
            auto git = m_value_vtrack_groups.find(key);
            if (git != m_value_vtrack_groups.end()) {
                size_t primary_idx = git->second;
                GenomeTrack1D *pt = dynamic_cast<GenomeTrack1D *>(
                    m_vtrack_vars[primary_idx].src_track.get());
                if (pt) {
                    register_value_funcs(pt, vvar.func, GenomeTrack::FIXED_BIN);
                    vvar.shared_primary_idx = (int)primary_idx;
                    vvar.src_track.reset();  // follower reads via the primary
                }
            } else {
                m_value_vtrack_groups[key] = m_vtrack_vars.size() - 1;
            }
        }
        if (vvar.src_track_type == GenomeTrack::FIXED_BIN && !vvar.filter) {
            if (func == "sum")
                vvar.bulk_func = VTrackVar::BULK_SUM;
            else if (func == "avg" || func == "mean")
                vvar.bulk_func = VTrackVar::BULK_AVG;
        }
    } else if (py_src && py_src != Py_None) {
        // A DataFrame source: R misha's Interv_var / Value_var. The distance functions do not look
        // at a filter, as R.
        vvar.intervals_src = std::make_unique<PMIntervalsVtrack>(spec, func);
        if (func.rfind("distance", 0) == 0)
            vvar.filter.reset();
    } else {
        TGLError("Virtual track '%s' has unsupported source type for C++ inline evaluation",
                 vtrack_name.c_str());
    }

    m_vtrack_var_map[vtrack_name] = m_vtrack_vars.size() - 1;
    return vvar;
}

// ---- build_vtrack_scorer: construct sequence scorer from spec ----

void PMTrackExpressionVars::build_vtrack_scorer(VTrackVar &vvar, PyObject *spec)
{
    const std::string &func = vvar.func;

    // The sequence reader: one for the virtual tracks that read the genome as it is, so that their
    // reads of an iterator interval, which start at the same base, come from one read of the file;
    // a virtual track with edits has its own, which holds them
    vvar.seqfetch = std::make_shared<GenomeSeqFetch>();
    vvar.seqfetch->set_seqdir(g_pmdb->groot() + "/seq");
    pm_set_spec_edits(spec, g_pmdb->chromkey(), *vvar.seqfetch, &m_shared_row_edits);
    if (!vvar.seqfetch->has_edits()) {
        if (!m_plain_seqfetch)
            m_plain_seqfetch = vvar.seqfetch;
        vvar.seqfetch = m_plain_seqfetch;
    }

    if (func.rfind("pwm", 0) == 0) {
        PyObject *py_pssm = vt_dict_get(spec, "pssm");
        double prior = vt_obj_to_double(vt_dict_get(spec, "prior"), 0.01);
        bool bidirect = vt_str_to_bool(vt_dict_get(spec, "bidirect"), true);
        bool extend = vt_str_to_bool(vt_dict_get(spec, "extend"), true);
        int strand_mode = (int)vt_obj_to_int64(vt_dict_get(spec, "strand"), 0);
        double score_thresh = vt_obj_to_double(vt_dict_get(spec, "score_thresh"), 0.0);
        if (PyObject *alt = vt_dict_get(spec, "score.thresh")) {
            score_thresh = vt_obj_to_double(alt, score_thresh);
        }

        DnaPSSM pssm;
        if (!vt_parse_pssm(py_pssm, pssm, prior)) {
            TGLError("pwm vtrack '%s' requires a numeric pssm matrix (shape Lx4)", vvar.name.c_str());
        }
        pssm.set_bidirect(bidirect);
        char strand = bidirect ? 0 : (char)strand_mode;

        // PWM edit distance functions
        bool is_edit_dist = (func == "pwm.edit_distance" || func == "pwm.edit_distance.pos" ||
                             func == "pwm.max.edit_distance" || func == "pwm.n_mutations");
        bool is_lse_edit_dist = (func == "pwm.edit_distance.lse" || func == "pwm.edit_distance.lse.pos");

        if (is_edit_dist) {
            int max_edits = (int)vt_obj_to_int64(vt_dict_get(spec, "max_edits"), -1);
            int max_indels = (int)vt_obj_to_int64(vt_dict_get(spec, "max_indels"), 0);
            float score_min_f = std::numeric_limits<float>::quiet_NaN();
            float score_max_f = std::numeric_limits<float>::quiet_NaN();
            bool found_smin = false, found_smax = false;
            double smin_d = vt_obj_to_double(vt_dict_get(spec, "score_min"), 0.0, &found_smin);
            double smax_d = vt_obj_to_double(vt_dict_get(spec, "score_max"), 0.0, &found_smax);
            if (found_smin) score_min_f = (float)smin_d;
            if (found_smax) score_max_f = (float)smax_d;

            // Parse direction parameter
            std::string dir_str = vt_obj_to_string(vt_dict_get(spec, "direction"), "above");
            PWMEditDistanceScorer::Direction direction = PWMEditDistanceScorer::Direction::ABOVE;
            if (dir_str == "below") {
                direction = PWMEditDistanceScorer::Direction::BELOW;
            } else if (dir_str != "above") {
                TGLError("direction parameter must be \"above\" or \"below\"");
            }

            PWMEditDistanceScorer::Mode mode = PWMEditDistanceScorer::Mode::MIN_EDITS;
            if (func == "pwm.edit_distance.pos") mode = PWMEditDistanceScorer::Mode::MIN_EDITS_POSITION;
            else if (func == "pwm.max.edit_distance") mode = PWMEditDistanceScorer::Mode::PWM_MAX_EDITS;
            else if (func == "pwm.n_mutations") mode = PWMEditDistanceScorer::Mode::N_MUTATIONS;

            vvar.scorer = std::make_unique<PWMEditDistanceScorer>(
                pssm, vvar.seqfetch.get(), (float)score_thresh,
                max_edits, extend, strand, mode,
                score_min_f, max_indels, score_max_f, direction);
        } else if (is_lse_edit_dist) {
            int max_edits = (int)vt_obj_to_int64(vt_dict_get(spec, "max_edits"), -1);
            float score_min_f = std::numeric_limits<float>::quiet_NaN();
            float score_max_f = std::numeric_limits<float>::quiet_NaN();
            bool found_smin = false, found_smax = false;
            double smin_d = vt_obj_to_double(vt_dict_get(spec, "score_min"), 0.0, &found_smin);
            double smax_d = vt_obj_to_double(vt_dict_get(spec, "score_max"), 0.0, &found_smax);
            if (found_smin) score_min_f = (float)smin_d;
            if (found_smax) score_max_f = (float)smax_d;

            // Parse direction parameter
            std::string lse_dir_str = vt_obj_to_string(vt_dict_get(spec, "direction"), "above");
            PWMLseEditDistanceScorer::Direction lse_direction = PWMLseEditDistanceScorer::Direction::ABOVE;
            if (lse_dir_str == "below") {
                lse_direction = PWMLseEditDistanceScorer::Direction::BELOW;
            } else if (lse_dir_str != "above") {
                TGLError("direction parameter must be \"above\" or \"below\"");
            }

            PWMLseEditDistanceScorer::Mode mode = PWMLseEditDistanceScorer::Mode::LSE_EDIT_DISTANCE;
            if (func == "pwm.edit_distance.lse.pos") mode = PWMLseEditDistanceScorer::Mode::LSE_EDIT_DISTANCE_POS;

            vvar.scorer = std::make_unique<PWMLseEditDistanceScorer>(
                pssm, vvar.seqfetch.get(), (float)score_thresh,
                max_edits, extend, strand, mode,
                score_min_f, score_max_f, lse_direction);
        } else {
            // Standard PWM scoring: pwm, pwm.max, pwm.max.pos, pwm.count
            std::vector<float> spat_factor;
            int spat_bin = (int)vt_obj_to_int64(vt_dict_get(spec, "spat_bin"), 1);
            if (PyObject *spat = vt_dict_get(spec, "spat_factor")) {
                PMPY arr(PyArray_FROM_OTF(spat, NPY_DOUBLE, NPY_ARRAY_ALIGNED | NPY_ARRAY_FORCECAST), true);
                if (arr && PyArray_NDIM((PyArrayObject *)*arr) == 1) {
                    npy_intp n = PyArray_DIM((PyArrayObject *)*arr, 0);
                    spat_factor.resize(n);
                    for (npy_intp i = 0; i < n; ++i) {
                        spat_factor[i] = (float)(*(double *)PyArray_GETPTR1((PyArrayObject *)*arr, i));
                    }
                }
            }

            // R's PWMParams::parse(): spat_min / spat_max (already 0-based anchor
            // starts, see _convert_spat_range) apply whenever either is given,
            // with or without spat_factor; a missing end stays open.
            bool has_smin = false, has_smax = false;
            int64_t spat_min = vt_obj_to_int64(vt_dict_get(spec, "spat_min"), 0, &has_smin);
            int64_t spat_max = vt_obj_to_int64(vt_dict_get(spec, "spat_max"), DnaPSSM::NO_RANGE_CAP, &has_smax);
            if (has_smin || has_smax) {
                pssm.set_range((int)spat_min, (int)spat_max);
            }

            PWMScorer::ScoringMode pwm_mode = PWMScorer::TOTAL_LIKELIHOOD;
            if (func == "pwm.max") pwm_mode = PWMScorer::MAX_LIKELIHOOD;
            else if (func == "pwm.max.pos") pwm_mode = PWMScorer::MAX_LIKELIHOOD_POS;
            else if (func == "pwm.count") pwm_mode = PWMScorer::MOTIF_COUNT;

            vvar.scorer = std::make_unique<PWMScorer>(
                pssm, vvar.seqfetch.get(), extend, pwm_mode, strand,
                spat_factor, spat_bin, (float)score_thresh);
        }
    } else if (func.rfind("potts", 0) == 0) {
        // The spec dict is what _potts_params() built, parsed by the same
        // PMPottsParams::parse() pm_gseq_potts() uses, so a potts vtrack and
        // gseq_potts() cannot disagree about what a model means.
        const PMPottsParams pp = PMPottsParams::parse(
            spec, std::string("virtual track function '") + func + "'");

        PottsScorer::ScoringMode potts_mode = PottsScorer::TOTAL_LIKELIHOOD;
        if (func == "potts.max") potts_mode = PottsScorer::MAX_LIKELIHOOD;
        else if (func == "potts.max.pos") potts_mode = PottsScorer::MAX_LIKELIHOOD_POS;
        else if (func == "potts.count") potts_mode = PottsScorer::MOTIF_COUNT;
        else if (func != "potts")
            TGLError("Unsupported potts virtual track function '%s' for vtrack '%s'",
                     func.c_str(), vvar.name.c_str());

        // strand_mode goes through unclamped, as it does in misha: under
        // bidirect both strands are read at every anchor, so all `strand` can
        // still change is the orientation the target is FETCHED in - and
        // _potts_params() already clamps it to 1 there, for the tie-break
        // reason recorded next to that clamp.
        vvar.scorer = std::make_unique<PottsScorer>(
            pp.model, vvar.seqfetch.get(), pp.extend_flag, potts_mode,
            pp.bidirect, pp.strand_mode, pp.score_thresh, pp.max_edits);
    } else if (func == "kmer.count" || func == "kmer.frac") {
        std::string kmer = vt_obj_to_string(vt_dict_get(spec, "kmer"), "");
        if (kmer.empty()) {
            PyObject *params = vt_dict_get(spec, "params");
            kmer = vt_obj_to_string(params, "");
        }
        if (kmer.empty()) {
            TGLError("kmer vtrack '%s' requires 'kmer' parameter", vvar.name.c_str());
        }
        bool extend = vt_str_to_bool(vt_dict_get(spec, "extend"), true);
        char strand = (char)vt_obj_to_int64(vt_dict_get(spec, "strand"), 0);
        KmerCounter::CountMode mode = (func == "kmer.frac") ? KmerCounter::FRACTION : KmerCounter::SUM;

        vvar.scorer = std::make_unique<KmerCounter>(
            kmer, vvar.seqfetch.get(), mode, extend, strand);
    } else if (func == "masked.count" || func == "masked.frac") {
        MaskedBpCounter::CountMode mode = (func == "masked.frac") ? MaskedBpCounter::FRACTION : MaskedBpCounter::COUNT;

        vvar.scorer = std::make_unique<MaskedBpCounter>(
            vvar.seqfetch.get(), mode);
    } else {
        TGLError("Unsupported sequence-based vtrack function '%s' for vtrack '%s'",
                 func.c_str(), vvar.name.c_str());
    }
}

// ---- setup_value_based_vtrack: prepare for track-source value aggregation ----

void PMTrackExpressionVars::setup_value_based_vtrack(VTrackVar &vvar, PyObject *spec,
                                                      const std::string &func)
{
    PyObject *py_src = vt_dict_get(spec, "src");
    vvar.src_track_name = vt_obj_to_string(py_src, "");
    if (vvar.src_track_name.empty()) {
        TGLError("Value-based vtrack '%s' requires a track name as source", vvar.name.c_str());
    }

    if (!g_pmdb->track_exists(vvar.src_track_name)) {
        TGLError("%s", with_unlisted_hint("Source track '" + vvar.src_track_name + "' for vtrack '" + vvar.name +
                                          "' does not exist", {vvar.src_track_name}).c_str());
    }

    vvar.src_track_path = g_pmdb->track_path(vvar.src_track_name);
    vvar.src_track_type = g_pmdb->track_type(vvar.src_track_path);

    if (vvar.src_track_type == GenomeTrack::FIXED_BIN) {
        vvar.src_track = std::make_unique<GenomeTrackFixedBin>();
    } else if (vvar.src_track_type == GenomeTrack::SPARSE) {
        vvar.src_track = std::make_unique<GenomeTrackSparse>();
    } else if (vvar.src_track_type == GenomeTrack::ARRAYS) {
        auto array = std::make_unique<GenomeTrackArray>();
        configure_array_slice(*array, spec);
        vvar.src_track = std::move(array);
    } else {
        TGLError("Track type not supported for value-based vtrack '%s': source track '%s'",
                 vvar.name.c_str(), vvar.src_track_name.c_str());
    }

    // Register special functions on 1D tracks
    GenomeTrack1D *track1d = dynamic_cast<GenomeTrack1D *>(vvar.src_track.get());
    if (track1d && vvar.filter)
        register_filtered_funcs(track1d, func, vvar.src_track_type);
    else if (track1d)
        register_value_funcs(track1d, func, vvar.src_track_type);

    vvar.src_cur_chromid = -1;
    vvar.src_cur_chromid_valid = false;
}

// ---- register_value_funcs: register the reducer(s) a func needs on a 1D reader ----
// Shared by setup_value_based_vtrack and the vtrack-instance dedup (which unions
// a follower's func onto the primary's reader). avg/sum/min/max are computed
// unconditionally by read_interval; only the "extras" below are gated by the mask.
void PMTrackExpressionVars::register_value_funcs(GenomeTrack1D *t, const std::string &func,
                                                 GenomeTrack::Type type)
{
    if (func == "stddev" || func == "std") t->register_function(GenomeTrack1D::STDDEV);
    if (func == "quantile")
        t->register_quantile(g_pymisha->max_window_sample(), PyMisha::QUANTILE_EDGE_DATA_SIZE, PyMisha::QUANTILE_EDGE_DATA_SIZE);
    if (func == "exists") t->register_function(GenomeTrack1D::EXISTS);
    if (func == "size") t->register_function(GenomeTrack1D::SIZE);
    if (func == "sample") t->register_function(GenomeTrack1D::SAMPLE);
    if (func == "sample.pos.abs" || func == "sample.pos.relative") t->register_function(GenomeTrack1D::SAMPLE_POS);
    if (func == "first") t->register_function(GenomeTrack1D::FIRST);
    if (func == "first.pos.abs" || func == "first.pos.relative") t->register_function(GenomeTrack1D::FIRST_POS);
    if (func == "last") t->register_function(GenomeTrack1D::LAST);
    if (func == "last.pos.abs" || func == "last.pos.relative") t->register_function(GenomeTrack1D::LAST_POS);
    if (func == "max.pos.abs" || func == "max.pos.relative") t->register_function(GenomeTrack1D::MAX_POS);
    if (func == "min.pos.abs" || func == "min.pos.relative") t->register_function(GenomeTrack1D::MIN_POS);
    if (func == "weighted.sum") t->register_function(GenomeTrack1D::WEIGHTED_SUM);
    // Register the primary reducer on dense tracks so read_interval takes the
    // incremental sliding-window fast path (overlapping sshift/eshift windows).
    // Dense-only: the sliding machinery lives in GenomeTrackFixedBin.
    if (type == GenomeTrack::FIXED_BIN) {
        if (func == "avg" || func == "mean") t->register_function(GenomeTrack1D::AVG);
        if (func == "sum") t->register_function(GenomeTrack1D::SUM);
        if (func == "nearest") t->register_function(GenomeTrack1D::NEAREST);
        if (func == "lse") t->register_function(GenomeTrack1D::LSE);
        if (func == "min") t->register_function(GenomeTrack1D::MIN);
        if (func == "max") t->register_function(GenomeTrack1D::MAX);
    }
    // A sparse or array track computes lse in calc_vals, in float as R misha
    if ((type == GenomeTrack::ARRAYS || type == GenomeTrack::SPARSE) && func == "lse")
        t->register_function(GenomeTrack1D::LSE);
}

// ---- extract_dense_last: read an already-computed last_<func>() from a dense reader ----
double PMTrackExpressionVars::extract_dense_last(GenomeTrack1D *t, const std::string &func,
                                                 int64_t eval_start, double param)
{
    if (func == "avg" || func == "mean") return t->last_avg();
    if (func == "sum") return t->last_sum();
    if (func == "weighted.sum") return t->last_weighted_sum();
    if (func == "lse") return t->last_lse();
    if (func == "min") return t->last_min();
    if (func == "max") return t->last_max();
    if (func == "stddev" || func == "std") return t->last_stddev();
    if (func == "quantile") return t->last_quantile(param);
    if (func == "exists") return t->last_exists();
    if (func == "size") return t->last_size();
    if (func == "first") return t->last_first();
    if (func == "last") return t->last_last();
    if (func == "sample") return t->last_sample();
    if (func == "nearest") return t->last_nearest();
    if (func == "first.pos.abs") return t->last_first_pos();
    if (func == "first.pos.relative") {
        double pos = t->last_first_pos();
        return std::isnan(pos) ? pos : pos - eval_start;
    }
    if (func == "last.pos.abs") return t->last_last_pos();
    if (func == "last.pos.relative") {
        double pos = t->last_last_pos();
        return std::isnan(pos) ? pos : pos - eval_start;
    }
    if (func == "max.pos.abs") return t->last_max_pos();
    if (func == "max.pos.relative") {
        double pos = t->last_max_pos();
        return std::isnan(pos) ? pos : pos - eval_start;
    }
    if (func == "min.pos.abs") return t->last_min_pos();
    if (func == "min.pos.relative") {
        double pos = t->last_min_pos();
        return std::isnan(pos) ? pos : pos - eval_start;
    }
    if (func == "sample.pos.abs") return t->last_sample_pos();
    if (func == "sample.pos.relative") {
        double pos = t->last_sample_pos();
        return std::isnan(pos) ? pos : pos - eval_start;
    }
    return std::numeric_limits<double>::quiet_NaN();
}

// ---- configure_array_slice: apply gvtrack.array.slice config to an array track ----

void PMTrackExpressionVars::configure_array_slice(GenomeTrackArray &track, PyObject *spec)
{
    // 0-based column indices; empty -> reduce over every column (R parity).
    std::vector<uint32_t> slice;
    PyObject *py_slice = vt_dict_get(spec, "slice");
    if (py_slice && py_slice != Py_None && PySequence_Check(py_slice)) {
        Py_ssize_t n = PySequence_Size(py_slice);
        for (Py_ssize_t i = 0; i < n; ++i) {
            PMPY item(PySequence_GetItem(py_slice, i), true);
            if (!item) { PyErr_Clear(); continue; }
            int64_t col = vt_obj_to_int64(item, -1);
            if (col >= 0)
                slice.push_back((uint32_t)col);
        }
    }

    // Slice reduction function (column reduction within a bin), default avg.
    std::string sfunc = vt_obj_to_string(vt_dict_get(spec, "slice_func"), "avg");
    GenomeTrackArray::SliceFunctions func = GenomeTrackArray::S_AVG;
    for (int i = 0; i < GenomeTrackArray::NUM_S_FUNCS; ++i) {
        if (sfunc == GenomeTrackArray::SLICE_FUNCTION_NAMES[i]) {
            func = (GenomeTrackArray::SliceFunctions)i;
            break;
        }
    }

    if (func == GenomeTrackArray::S_QUANTILE) {
        double pct = vt_obj_to_double(vt_dict_get(spec, "slice_percentile"), 0.5);
        track.set_slice_quantile(pct, g_pymisha->max_window_sample(), PyMisha::QUANTILE_EDGE_DATA_SIZE,
                                 PyMisha::QUANTILE_EDGE_DATA_SIZE, slice);
    } else {
        track.set_slice_function(func, slice);
    }
}

// ---- eval_value_based_vtrack: compute value for a single shifted interval ----

double PMTrackExpressionVars::eval_value_based_vtrack(VTrackVar &vvar, const GInterval &eval)
{
    // Dedup follower: the primary (same dense source + shift) already loaded the
    // chromosome and ran read_interval for this exact interval earlier in the
    // set_vars loop, so just extract our own last_<func>() from its reader.
    if (vvar.shared_primary_idx >= 0) {
        // The primary read nothing where its source has no data for the chromosome: its reader
        // still holds the values of the last interval it did read
        if (!m_vtrack_vars[vvar.shared_primary_idx].src_cur_chromid_valid)
            return vvar.func == "exists" || vvar.func == "size" ? 0.0 : std::numeric_limits<double>::quiet_NaN();
        GenomeTrack1D *pt = dynamic_cast<GenomeTrack1D *>(
            m_vtrack_vars[vvar.shared_primary_idx].src_track.get());
        if (pt)
            return extract_dense_last(pt, vvar.func, eval.start, vvar.param);
        return std::numeric_limits<double>::quiet_NaN();
    }

    const std::string &func = vvar.func;

    if (!load_src_chrom(vvar, eval.chromid)) {
        if (func == "exists" || func == "size") return 0.0;
        return std::numeric_limits<double>::quiet_NaN();
    }

    // For sparse tracks with fast-reduce functions, use the direct scan approach
    GenomeTrackSparse *sparse = (vvar.src_track_type == GenomeTrack::SPARSE)
        ? static_cast<GenomeTrackSparse *>(vvar.src_track.get()) : nullptr;

    bool sparse_fast_reduce = sparse &&
        (func == "avg" || func == "mean" || func == "sum" ||
         func == "min" || func == "max" || func == "size" || func == "exists");

    if (sparse_fast_reduce && vvar.sp_intervals_ptr) {
        const auto &sp_intervals = *vvar.sp_intervals_ptr;
        const auto &sp_vals = *vvar.sp_vals_ptr;
        if (sp_intervals.empty()) {
            if (func == "size" || func == "exists") return 0.0;
            return std::numeric_limits<double>::quiet_NaN();
        }

        // Hybrid sequential/binary scan
        if (!vvar.sp_scan_ready || eval.start < vvar.sp_last_start) {
            size_t lo = 0, hi = sp_intervals.size();
            while (lo < hi) {
                size_t mid = lo + (hi - lo) / 2;
                if (sp_intervals[mid].end <= eval.start) lo = mid + 1;
                else hi = mid;
            }
            vvar.sp_scan_idx = lo;
            vvar.sp_scan_ready = true;
        } else {
            while (vvar.sp_scan_idx < sp_intervals.size() &&
                   sp_intervals[vvar.sp_scan_idx].end <= eval.start) {
                ++vvar.sp_scan_idx;
            }
        }
        vvar.sp_last_start = eval.start;

        // Collect matching values
        double result_sum = 0.0;
        double result_min = std::numeric_limits<double>::max();
        double result_max = -std::numeric_limits<double>::max();
        size_t count = 0;

        for (size_t j = vvar.sp_scan_idx; j < sp_intervals.size(); ++j) {
            if (sp_intervals[j].start >= eval.end) break;
            if (sp_intervals[j].end > eval.start) {
                float v = sp_vals[j];
                if (!std::isnan(v)) {
                    result_sum += v;
                    if (v < result_min) result_min = v;
                    if (v > result_max) result_max = v;
                    ++count;
                }
            }
        }

        if (count == 0) {
            if (func == "size" || func == "exists") return 0.0;
            return std::numeric_limits<double>::quiet_NaN();
        }

        if (func == "avg" || func == "mean") return (float)(result_sum / count);   // as in R
        if (func == "sum") return (float)result_sum;
        if (func == "min") return result_min;
        if (func == "max") return result_max;
        if (func == "size") return (double)count;
        if (func == "exists") return 1.0;
        return std::numeric_limits<double>::quiet_NaN();
    }

    // General path: use GenomeTrack1D read_interval
    GenomeTrack1D *track1d = dynamic_cast<GenomeTrack1D *>(vvar.src_track.get());
    if (!track1d) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    track1d->read_interval(eval);

    if (func == "avg" || func == "mean") return track1d->last_avg();
    if (func == "sum") return track1d->last_sum();
    if (func == "weighted.sum") return track1d->last_weighted_sum();
    // Dense LSE uses the sliding reducer (registered above); a sparse or array track
    // computes it in calc_vals
    if (func == "lse") return track1d->last_lse();
    if (func == "min") return track1d->last_min();
    if (func == "max") return track1d->last_max();
    if (func == "stddev" || func == "std") return track1d->last_stddev();
    if (func == "quantile") return track1d->last_quantile(vvar.param);
    if (func == "exists") return track1d->last_exists();
    if (func == "size") return track1d->last_size();
    if (func == "first") return track1d->last_first();
    if (func == "last") return track1d->last_last();
    if (func == "sample") return track1d->last_sample();
    if (func == "nearest") return track1d->last_nearest();

    // Position-based funcs
    if (func == "first.pos.abs") return track1d->last_first_pos();
    if (func == "first.pos.relative") {
        double pos = track1d->last_first_pos();
        return std::isnan(pos) ? pos : pos - eval.start;
    }
    if (func == "last.pos.abs") return track1d->last_last_pos();
    if (func == "last.pos.relative") {
        double pos = track1d->last_last_pos();
        return std::isnan(pos) ? pos : pos - eval.start;
    }
    if (func == "max.pos.abs") return track1d->last_max_pos();
    if (func == "max.pos.relative") {
        double pos = track1d->last_max_pos();
        return std::isnan(pos) ? pos : pos - eval.start;
    }
    if (func == "min.pos.abs") return track1d->last_min_pos();
    if (func == "min.pos.relative") {
        double pos = track1d->last_min_pos();
        return std::isnan(pos) ? pos : pos - eval.start;
    }
    if (func == "sample.pos.abs") return track1d->last_sample_pos();
    if (func == "sample.pos.relative") {
        double pos = track1d->last_sample_pos();
        return std::isnan(pos) ? pos : pos - eval.start;
    }

    return std::numeric_limits<double>::quiet_NaN();
}

bool PMTrackExpressionVars::load_src_chrom(VTrackVar &vvar, int chromid)
{
    if (vvar.src_cur_chromid == chromid)
        return vvar.src_cur_chromid_valid;

    std::string chrom_file = g_pmdb->chrom_files(vvar.src_track_path).filename(chromid);
    std::string full_path = vvar.src_track_path + "/" + chrom_file;
    // Indexed tracks have no per-chrom file; init_read reads through
    // track.idx. Gating on the per-chrom file made value-based vtracks over
    // indexed source tracks always return NaN.
    const bool indexed =
        access((vvar.src_track_path + "/track.idx").c_str(), F_OK) == 0;
    vvar.src_cur_chromid = chromid;
    vvar.src_cur_chromid_valid = indexed || access(full_path.c_str(), F_OK) == 0;
    if (!vvar.src_cur_chromid_valid)
        return false;

    if (vvar.src_track_type == GenomeTrack::FIXED_BIN) {
        auto *fb = static_cast<GenomeTrackFixedBin *>(vvar.src_track.get());
        fb->init_read(full_path.c_str(), chromid);
    } else if (vvar.src_track_type == GenomeTrack::SPARSE) {
        auto *sp = static_cast<GenomeTrackSparse *>(vvar.src_track.get());
        sp->init_read(full_path.c_str(), chromid);
        vvar.sp_intervals_ptr = &sp->get_intervals();
        vvar.sp_vals_ptr = &sp->get_vals();
        vvar.sp_scan_idx = 0;
        vvar.sp_last_start = std::numeric_limits<int64_t>::min();
        vvar.sp_scan_ready = false;
    } else if (vvar.src_track_type == GenomeTrack::ARRAYS) {
        auto *ar = static_cast<GenomeTrackArray *>(vvar.src_track.get());
        ar->init_read(full_path.c_str(), chromid);
    }
    return true;
}

// ---- filtered vtracks (gvtrack_filter): the function over the parts of the interval that the
// mask leaves, as R misha's TrackVarProcessor, ValueVarProcessor, IntervVarProcessor and
// SequenceVarProcessor compute it ----

void PMTrackExpressionVars::register_filtered_funcs(GenomeTrack1D *t, const std::string &func,
                                                    GenomeTrack::Type type)
{
    register_value_funcs(t, func, type);
    // the parts are merged through their value counts
    if (func != "weighted.sum")
        t->register_function(GenomeTrack1D::SIZE);
    // Each part is read afresh, its bins summed in order, not slid from the part before; lse is
    // slid, as R misha computes it
    if (type == GenomeTrack::FIXED_BIN && func != "lse")
        static_cast<GenomeTrackFixedBin *>(t)->disable_sliding();
}

double PMTrackExpressionVars::eval_filtered_vtrack(VTrackVar &vvar, const GInterval &interval)
{
    vvar.filter->subtract(interval, vvar.parts);
    if (vvar.parts.empty())
        return std::numeric_limits<double>::quiet_NaN();  // masked entirely
    if (vvar.scorer)
        return eval_filtered_seq(vvar, interval);
    if (!vvar.src_track_name.empty())
        return eval_filtered_track(vvar, interval);
    if (vvar.intervals_src)
        return vvar.intervals_src->eval_filtered(interval, vvar.parts, *vvar.filter);
    return std::numeric_limits<double>::quiet_NaN();
}

double PMTrackExpressionVars::eval_filtered_track(VTrackVar &vvar, const GInterval &interval)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::string &func = vvar.func;
    if (!load_src_chrom(vvar, interval.chromid))
        return func == "exists" || func == "size" ? 0 : nan;

    GenomeTrack1D &track = *static_cast<GenomeTrack1D *>(vvar.src_track.get());
    if (func != "avg" && func != "mean" && func != "nearest")
        return value_var_filtered(track, func, vvar.parts, interval.start, vvar.param);

    // The mean of the unmasked values, each value once: the parts' means weighted by their value
    // counts ("nearest" too, when the parts hold a value)
    double n = 0, sum = 0;
    for (const auto &part : track.parts_reading_items_once(vvar.parts)) {
        track.read_interval(part);
        const double part_n = track.last_size();
        if (!(part_n > 0))
            continue;
        sum += (double)track.last_avg() * part_n;
        n += part_n;
    }
    if (n > 0)
        return sum / n;
    if (func != "nearest")
        return nan;

    // no value in the parts: the value of the sparse or array track whose unmasked stretch is nearest
    // to them (a dense track looks inside the interval only, as without a filter)
    if (vvar.src_track_type == GenomeTrack::SPARSE) {
        auto &sparse = static_cast<GenomeTrackSparse &>(track);
        const std::vector<float> &vals = sparse.get_vals();
        return nearest_unmasked_value(sparse.get_intervals(), 0, vals.size(), [&](size_t i) { return vals[i]; },
                                      *vvar.filter, vvar.parts);
    }
    if (vvar.src_track_type == GenomeTrack::ARRAYS) {
        auto &array = static_cast<GenomeTrackArray &>(track);
        const std::vector<GInterval> &items = array.get_intervals();
        return nearest_unmasked_value(items, 0, items.size(), [&](size_t i) { return array.get_sliced_val(i); },
                                      *vvar.filter, vvar.parts);
    }
    return nan;
}

double PMTrackExpressionVars::eval_filtered_seq(VTrackVar &vvar, const GInterval &interval)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const GenomeChromKey &chromkey = g_pmdb->chromkey();
    const std::string &func = vvar.func;
    const std::vector<GInterval> &parts = vvar.parts;
    GenomeSeqScorer &scorer = *vvar.scorer;

    // Each part is scored on its own: a match never spans a masked base
    if (func == "kmer.count" || func == "kmer.frac" || func == "masked.count" || func == "masked.frac") {
        if (parts.size() == 1)
            return scorer.score_interval(parts[0], chromkey);
        // the counts added; the fractions pooled over the parts' possible positions (kmer.frac, 0 if
        // none) or bp (masked.frac)
        double total = 0, weight = 0;
        bool any = false;
        for (const auto &part : parts) {
            const double s = scorer.score_interval(part, chromkey);
            if (func == "kmer.frac") {
                const double n = (double)static_cast<KmerCounter &>(scorer).possible_positions(part, chromkey);
                total += s * n;
                weight += n;
            } else if (!std::isnan(s)) {
                total += func == "masked.frac" ? s * part.range() : s;
                weight += part.range();
                any = true;
            }
        }
        if (func == "kmer.frac")
            return weight > 0 ? total / weight : 0;
        if (!any)
            return nan;
        return func == "masked.frac" ? total / weight : total;
    }

    const bool edit_distance = func.rfind("pwm.edit_distance", 0) == 0 || func == "pwm.max.edit_distance" ||
                               func == "pwm.n_mutations";
    if (edit_distance) {
        // R misha's aggregate_edit_distance_parts: the fewest edits over the parts; for the .pos
        // functions the position in the part with the fewest edits, moved to the interval's
        // coordinates (its sign kept: negative is the reverse strand); for pwm.max.edit_distance the
        // edits of the part with the best PWM score; the most mutations for pwm.n_mutations
        auto *ed = dynamic_cast<PWMEditDistanceScorer *>(&scorer);
        auto *lse_ed = dynamic_cast<PWMLseEditDistanceScorer *>(&scorer);
        const bool pos = func == "pwm.edit_distance.pos" || func == "pwm.edit_distance.lse.pos";
        double best = nan, best_key = nan;
        bool found = false;
        for (const auto &part : parts) {
            const double s = scorer.score_interval(part, chromkey);
            if (pos) {
                const double edits = ed ? ed->get_last_min_edits() : lse_ed->get_last_min_edits();
                if (std::isnan(edits) || !(std::isnan(best_key) || edits < best_key))
                    continue;
                best_key = edits;
                const double offset = (double)(part.start - interval.start);
                best = s > 0 ? s + offset : s < 0 ? s - offset : s;
            } else if (func == "pwm.max.edit_distance") {
                const double logp = ed->get_last_pwm_max_logp();
                if (!found || logp > best_key) {
                    best_key = logp;
                    best = s;
                    found = true;
                }
            } else if (func == "pwm.n_mutations") {
                if (std::isnan(best) || (!std::isnan(s) && s > best))
                    best = s;
            } else if (std::isnan(best) || (!std::isnan(s) && s < best))
                best = s;
        }
        return best;
    }

    // pwm and potts: log-sum-exp over the parts (seeded from the first scorable part, -inf adding
    // nothing), the maximum, the sum, or the position from the part with the highest max score, moved
    // to the interval's coordinates and its sign kept; NaN when no part was scorable
    auto *pwm = dynamic_cast<PWMScorer *>(&scorer);
    auto *potts = dynamic_cast<PottsScorer *>(&scorer);
    const bool max_pos = func == "pwm.max.pos" || func == "potts.max.pos";
    const bool is_max = func == "pwm.max" || func == "potts.max";
    const bool count = func == "pwm.count" || func == "potts.count";
    double lse = -std::numeric_limits<double>::infinity();
    double best = -std::numeric_limits<double>::infinity();
    double total = 0, best_pos = nan, best_max = -std::numeric_limits<double>::infinity();
    bool any = false;
    for (const auto &part : parts) {
        const double s = scorer.score_interval(part, chromkey);
        if (std::isnan(s))
            continue;
        if (max_pos) {
            const double part_max = pwm ? pwm->get_last_max_score() : potts->get_last_max_score();
            if (!any || part_max > best_max) {
                best_max = part_max;
                const double offset = (double)(part.start - interval.start);
                best_pos = s > 0 ? s + offset : s < 0 ? s - offset : s;
            }
        } else if (is_max) {
            if (!any || s > best)
                best = s;
        } else if (count)
            total += s;
        else if (!any || !std::isfinite(lse))
            lse = s;
        else if (std::isfinite(s))
            log_sum_log(lse, s);
        any = true;
    }
    if (!any)
        return nan;
    return max_pos ? best_pos : is_max ? best : count ? total : lse;
}

std::vector<std::pair<int64_t, int64_t>> PMTrackExpressionVars::seq_read_offsets() const
{
    std::vector<std::pair<int64_t, int64_t>> offs;
    for (const auto &vvar : m_vtrack_vars) {
        if (!vvar.scorer)
            continue;
        offs.emplace_back(vvar.sshift, vvar.eshift + vvar.scorer->read_extension());
    }
    return offs;
}
