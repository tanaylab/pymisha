/*
 * PMGsynth.cpp
 *
 * Python C API wrappers for genome synthesis functions:
 *   pm_gsynth_train       - Train stratified Markov model (variable order k)
 *   pm_gsynth_sample      - Sample synthetic genome from trained model
 *   pm_gsynth_replace_kmer - Iterative k-mer replacement
 */

#include "pymisha.h"
#include "PMDb.h"
#include "GenomeSeqFetch.h"
#include "GenomeChromKey.h"
#include "GInterval.h"
#include "StratifiedMarkovModel.h"
#include "MaskUtils.h"
#include "BufferedFile.h"
#include "pmutils.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <tuple>
#include <vector>
#include <string>

#include <stdlib.h>
// Defined in PMStubs.cpp
extern void convert_py_intervals(PyObject *py_intervals,
                                 std::vector<GInterval> &intervals);

// The code of a base (A, C, G, T in either case: 0 to 3), -1 for any other byte, as
// StratifiedMarkovModel::encode_base
static const struct BaseCode {
    int8_t code[256];
    BaseCode() {
        memset(code, -1, sizeof(code));
        code['A'] = code['a'] = 0;
        code['C'] = code['c'] = 1;
        code['G'] = code['g'] = 2;
        code['T'] = code['t'] = 3;
    }
} s_base_code;

// The draws of pm::pm_rnd_func() (drand48), computed here: the state of drand48 is taken at the
// first draw and put back at the end, so that the next draw of drand48 continues the stream.
// drand48 is X = (0x5DEECE66D * X + 0xB) mod 2^48, returned as X / 2^48 (POSIX).
class Drand48 {
public:
    Drand48() = default;

    ~Drand48() {
        if (m_loaded) {
            unsigned short state[3] = {(unsigned short)m_x, (unsigned short)(m_x >> 16), (unsigned short)(m_x >> 32)};
            seed48(state);
        }
    }

    double next() {
        if (!m_loaded)
            load();
        m_x = (m_x * 0x5DEECE66DULL + 0xBULL) & 0xFFFFFFFFFFFFULL;
        return (double)m_x * (1. / 281474976710656.);
    }

private:
    uint64_t m_x{0};
    bool     m_loaded{false};

    void load() {
        if (!pm::g_rng_loaded)
            pm::rng_load();
        // seed48 returns the state it replaces
        unsigned short zero[3] = {0, 0, 0};
        const unsigned short *state = seed48(zero);
        m_x = (uint64_t)state[2] << 32 | (uint64_t)state[1] << 16 | (uint64_t)state[0];
        m_loaded = true;
    }

    Drand48(const Drand48 &) = delete;
    Drand48 &operator=(const Drand48 &) = delete;
};

// The CDF of a context as the floats that a draw, rounded to float, is compared with. One draw in 2^25
// rounds to 1, which no entry is above, and gave T even if its probability is 0. The entry of the last
// base with a probability above 0 is put above every draw, so that such a draw gives this base, as in
// R misha; no other draw changes. A step within the rounding error of a sum of probabilities is none.
static void cdf_floats(const double *cdf, float *out)
{
    for (int b = 0; b < NUM_BASES; ++b)
        out[b] = static_cast<float>(cdf[b]);
    int last = NUM_BASES - 1;
    while (last > 0 && cdf[last] - cdf[last - 1] <= 4 * std::numeric_limits<double>::epsilon())
        --last;
    out[last] = 2.f;
}

// Appends a sequence to a list as a str, one character per byte (Latin-1), as gseq_extract
static void collect_seq(PyObject *list, const std::vector<char> &seq)
{
    PMPY py_str(PyUnicode_DecodeLatin1(seq.data(), seq.size(), NULL), true);
    if (!py_str || PyList_Append(list, py_str) < 0)
        verror("Failed to create sequence string");
}

// ============================================================================
// FASTA helper + .fai support
// ============================================================================

struct FaiEntry {
    std::string name;
    long long   length;
    long long   offset;
    int         linebases;
    int         linewidth;
};

// Write a single FASTA record and record a FaiEntry describing it.
// header_byte_offset is the byte position of the start of the header line
// (taken from fasta_ofs.tellp() BEFORE writing the header). offset stored in
// `out` is the position of the first sequence base, matching samtools faidx.
static void write_fasta_record(std::ofstream &ofs,
                               const std::string &name,
                               const std::vector<char> &seq,
                               int line_width,
                               long long header_byte_offset,
                               FaiEntry *out) {
    ofs << ">" << name << "\n";
    for (size_t i = 0; i < seq.size(); i += line_width) {
        size_t len = std::min(static_cast<size_t>(line_width), seq.size() - i);
        ofs.write(&seq[i], len);
        ofs << "\n";
    }
    if (out) {
        out->name   = name;
        out->length = static_cast<long long>(seq.size());
        out->offset = header_byte_offset + 1 +
                      static_cast<long long>(name.size()) + 1;
        out->linebases = (out->length > 0)
                            ? std::min<int>(line_width, static_cast<int>(out->length))
                            : 0;
        out->linewidth = (out->length > 0) ? out->linebases + 1 : 0;
    }
}

// Raises the error of a failed write of path; err is its errno, 0 if unknown
static void write_failed(const char *path, int err)
{
    verror("Failed to write %s: %s", path, err ? strerror(err) : "an earlier write failed");
}

// Closes the FASTA output, whose last buffer is written only now
static void close_fasta(std::ofstream &ofs, const char *path)
{
    errno = 0;
    ofs.close();
    if (!ofs)
        write_failed(path, errno);
}

// Write a collected vector of FaiEntry to fai_path (samtools format).
static void write_fai(const char *fai_path, const std::vector<FaiEntry> &entries) {
    FILE *ffai = std::fopen(fai_path, "w");
    if (!ffai)
        verror("Failed to open .fai file for writing: %s", fai_path);
    for (const auto &e : entries) {
        std::fprintf(ffai, "%s\t%lld\t%lld\t%d\t%d\n",
                     e.name.c_str(), e.length, e.offset,
                     e.linebases, e.linewidth);
    }
    int err = std::ferror(ffai) ? errno : 0;
    if (std::fclose(ffai) && !err)
        err = errno;
    if (err)
        write_failed(fai_path, err);
}

// ============================================================================
// pm_gsynth_train
// ============================================================================

/*
 * Train a stratified Markov model from genome sequence data.
 *
 * Python args:
 *   intervals      - DataFrame (internal list format) of genomic intervals
 *   bin_indices    - numpy int32 array, flat bin index per iterator position
 *   iter_starts    - numpy int64 array, start position of each iterator interval
 *   iter_ends      - numpy int64 array, end position of each iterator interval; a base
 *                    between two iterator intervals is in no bin
 *   iter_chroms    - numpy int32 array, chromid of each iterator interval
 *   breaks         - Python list of float, bin boundaries (num_bins+1 elements)
 *   bin_map        - numpy int32 array or None, bin mapping for merging sparse bins
 *   mask           - DataFrame or None, intervals to exclude
 *   pseudocount    - float, pseudocount for CDF normalization
 *   k              - int, Markov order (1..10, default 5)
 *
 * Returns:
 *   dict with keys: 'counts' (list of 2D numpy arrays), 'cdf' (list of 2D numpy),
 *   'per_bin_kmers' (numpy int64), 'total_kmers' (int), 'total_masked' (int),
 *   'total_n' (int), 'k' (int), 'num_kmers' (int)
 */
PyObject *pm_gsynth_train(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        PyObject *py_intervals = NULL;
        PyObject *py_bin_indices = NULL;
        PyObject *py_iter_starts = NULL;
        PyObject *py_iter_ends = NULL;
        PyObject *py_iter_chroms = NULL;
        PyObject *py_breaks = NULL;
        PyObject *py_bin_map = NULL;
        PyObject *py_mask = NULL;
        double pseudocount = 1.0;
        int k = 5;
        const char *prior_mode_arg = "uniform";
        PyObject *py_prior_matrix = NULL;

        if (!PyArg_ParseTuple(args, "OOOOOOOOdisO",
                              &py_intervals, &py_bin_indices,
                              &py_iter_starts, &py_iter_ends, &py_iter_chroms,
                              &py_breaks, &py_bin_map, &py_mask,
                              &pseudocount, &k,
                              &prior_mode_arg, &py_prior_matrix)) {
            verror("Invalid arguments to pm_gsynth_train");
        }
        std::string prior_mode = prior_mode_arg ? prior_mode_arg : "uniform";

        // Validate k
        if (k < 1 || k > StratifiedMarkovModel::MAX_K) {
            verror("Markov order k must be in [1, %d], got %d",
                   StratifiedMarkovModel::MAX_K, k);
        }

        int num_kmers = 1 << (2 * k);  // 4^k

        // --- Parse breaks ---
        if (!PyList_Check(py_breaks)) {
            verror("breaks must be a list");
        }
        Py_ssize_t num_breaks = PyList_Size(py_breaks);
        int num_bins = (int)(num_breaks - 1);
        if (num_bins <= 0) {
            verror("breaks must have at least 2 elements");
        }
        std::vector<double> breaks_vec(num_breaks);
        for (Py_ssize_t i = 0; i < num_breaks; ++i) {
            PyObject *item = PyList_GetItem(py_breaks, i);
            breaks_vec[i] = PyFloat_AsDouble(item);
            if (PyErr_Occurred()) {
                PyErr_Clear();
                verror("breaks must be numeric");
            }
        }

        // --- Parse bin indices ---
        PMPY arr_bins(PyArray_FROM_OTF(py_bin_indices, NPY_INT32,
                                        NPY_ARRAY_IN_ARRAY), true);
        if (!arr_bins) {
            PyErr_Clear();
            verror("bin_indices must be convertible to int32 array");
        }
        int num_iter_positions = (int)PyArray_SIZE((PyArrayObject *)(PyObject *)arr_bins);
        int32_t *bin_indices = (int32_t *)PyArray_DATA((PyArrayObject *)(PyObject *)arr_bins);

        // --- Parse iter_starts ---
        PMPY arr_starts(PyArray_FROM_OTF(py_iter_starts, NPY_INT64,
                                          NPY_ARRAY_IN_ARRAY), true);
        if (!arr_starts) {
            PyErr_Clear();
            verror("iter_starts must be convertible to int64 array");
        }
        int64_t *iter_starts = (int64_t *)PyArray_DATA((PyArrayObject *)(PyObject *)arr_starts);

        // --- Parse iter_ends ---
        PMPY arr_ends(PyArray_FROM_OTF(py_iter_ends, NPY_INT64,
                                        NPY_ARRAY_IN_ARRAY), true);
        if (!arr_ends) {
            PyErr_Clear();
            verror("iter_ends must be convertible to int64 array");
        }
        int64_t *iter_ends = (int64_t *)PyArray_DATA((PyArrayObject *)(PyObject *)arr_ends);

        // --- Parse iter_chroms ---
        PMPY arr_chroms(PyArray_FROM_OTF(py_iter_chroms, NPY_INT32,
                                          NPY_ARRAY_IN_ARRAY), true);
        if (!arr_chroms) {
            PyErr_Clear();
            verror("iter_chroms must be convertible to int32 array");
        }
        int32_t *iter_chroms = (int32_t *)PyArray_DATA((PyArrayObject *)(PyObject *)arr_chroms);
        if (PyArray_SIZE((PyArrayObject *)(PyObject *)arr_starts) != num_iter_positions ||
            PyArray_SIZE((PyArrayObject *)(PyObject *)arr_ends) != num_iter_positions ||
            PyArray_SIZE((PyArrayObject *)(PyObject *)arr_chroms) != num_iter_positions) {
            verror("iterator starts, ends and chromosomes must match the bin indices in length");
        }

        // --- Parse bin_map (optional) ---
        std::vector<int> bin_map_vec;
        bool has_bin_map = (py_bin_map && py_bin_map != Py_None);
        if (has_bin_map) {
            PMPY arr_bm(PyArray_FROM_OTF(py_bin_map, NPY_INT32,
                                          NPY_ARRAY_IN_ARRAY), true);
            if (!arr_bm) {
                PyErr_Clear();
                verror("bin_map must be convertible to int32 array");
            }
            Py_ssize_t bm_len = PyArray_SIZE((PyArrayObject *)(PyObject *)arr_bm);
            int32_t *bm_data = (int32_t *)PyArray_DATA((PyArrayObject *)(PyObject *)arr_bm);
            bin_map_vec.assign(bm_data, bm_data + bm_len);
        }

        // --- Parse mask intervals ---
        const GenomeChromKey &chromkey = g_pmdb->chromkey();
        int num_chroms = (int)chromkey.get_num_chroms();

        std::vector<std::vector<GInterval>> mask_per_chrom(num_chroms);
        if (py_mask && py_mask != Py_None) {
            std::vector<GInterval> mask_intervals;
            convert_py_intervals(py_mask, mask_intervals);
            // Sort and distribute by chromosome
            std::sort(mask_intervals.begin(), mask_intervals.end(),
                      [](const GInterval &a, const GInterval &b) {
                          return a.chromid < b.chromid ||
                                 (a.chromid == b.chromid && a.start < b.start);
                      });
            for (const auto &iv : mask_intervals) {
                if (iv.chromid >= 0 && iv.chromid < num_chroms) {
                    mask_per_chrom[iv.chromid].push_back(iv);
                }
            }
        }

        // --- Initialize model ---
        StratifiedMarkovModel model;
        model.init(num_bins, breaks_vec, k);

        // --- Set up sequence fetcher ---
        GenomeSeqFetch seqfetch;
        seqfetch.set_seqdir(g_pmdb->groot() + "/seq");

        // --- Per-chromosome bin lookup: (start, end, bin index) of the iterator intervals ---
        std::vector<std::vector<std::tuple<int64_t, int64_t, int>>> chrom_bins(num_chroms);
        for (int i = 0; i < num_iter_positions; ++i) {
            int chromid = iter_chroms[i];
            if (chromid >= 0 && chromid < num_chroms) {
                chrom_bins[chromid].push_back(
                    std::make_tuple(iter_starts[i], iter_ends[i], (int)bin_indices[i]));
            }
        }
        for (int c = 0; c < num_chroms; ++c) {
            std::sort(chrom_bins[c].begin(), chrom_bins[c].end());
        }

        // --- Parse sample intervals ---
        std::vector<std::vector<GInterval>> intervals_per_chrom(num_chroms);
        {
            std::vector<GInterval> all_intervals;
            convert_py_intervals(py_intervals, all_intervals);
            for (auto &iv : all_intervals) {
                if (iv.chromid >= 0 && iv.chromid < num_chroms) {
                    intervals_per_chrom[iv.chromid].push_back(iv);
                }
            }
        }

        // --- Train model ---
        // Window size is k+1: k bases for context + 1 for next base
        int window_size = k + 1;
        uint64_t total_masked = 0;
        uint64_t total_n = 0;
        std::vector<char> seq_buf;

        for (int chromid = 0; chromid < num_chroms; ++chromid) {
            const auto &intervals = intervals_per_chrom[chromid];
            if (intervals.empty()) continue;

            int64_t chrom_size = chromkey.get_chrom_size(chromid);
            if (chrom_size <= 0) continue;

            const auto &mask_ivs = mask_per_chrom[chromid];
            const auto &bins = chrom_bins[chromid];

            for (const auto &iv : intervals) {
                int64_t interval_start = std::max<int64_t>(0, iv.start);
                int64_t interval_end = std::min<int64_t>(chrom_size, iv.end);
                if (interval_end <= interval_start) continue;

                // Read sequence for this interval
                GInterval read_iv(chromid, interval_start, interval_end, 0);
                seqfetch.read_interval(read_iv, chromkey, seq_buf);

                size_t mask_cursor = 0;
                // Advance mask cursor past intervals before us
                while (mask_cursor < mask_ivs.size() &&
                       mask_ivs[mask_cursor].end <= interval_start) {
                    ++mask_cursor;
                }

                size_t bin_cursor = 0;
                while (bin_cursor + 1 < bins.size() &&
                       interval_start >= std::get<0>(bins[bin_cursor + 1])) {
                    ++bin_cursor;
                }

                // Process each position in the interval: the (k+1)-mer that starts there and its
                // reverse complement, as codes kept up base by base
                const int64_t len = std::min<int64_t>(interval_end - interval_start, (int64_t)seq_buf.size());
                const bool has_mask = !mask_ivs.empty();
                const uint32_t kmer_mask = (uint32_t)((1u << (2 * window_size)) - 1);
                const int rc_shift = 2 * k;
                uint32_t kmer = 0, rc_kmer = 0;
                int run = 0;    // the A, C, G or T in a row up to this base, window_size at most
                for (int64_t i = 0; i < len; ++i) {
                    const int base = s_base_code.code[(unsigned char)seq_buf[i]];
                    if (base < 0) {
                        run = 0;
                    } else {
                        kmer = ((kmer << 2) | (uint32_t)base) & kmer_mask;
                        rc_kmer = (rc_kmer >> 2) | ((uint32_t)(3 - base) << rc_shift);
                        if (run < window_size)
                            ++run;
                    }
                    if (i < k)
                        continue;
                    const int64_t pos = interval_start + i - k;

                    // Skip (k+1)-mers that overlap the mask, as gseq_kmer_dist does. When pos
                    // itself is not masked, the cursor is at the first mask interval that
                    // starts after it, and no later one starts earlier.
                    if (has_mask && (is_position_masked(pos, mask_ivs, mask_cursor) ||
                        (mask_cursor < mask_ivs.size() && mask_ivs[mask_cursor].start < pos + window_size))) {
                        total_masked++;
                        continue;
                    }

                    // An N in the (k+1)-mer window
                    if (run < window_size) {
                        total_n++;
                        continue;
                    }

                    // Determine bin for this position
                    while (bin_cursor + 1 < bins.size() &&
                           pos >= std::get<0>(bins[bin_cursor + 1])) {
                        ++bin_cursor;
                    }

                    int bin_idx = -1;
                    if (!bins.empty() &&
                        pos >= std::get<0>(bins[bin_cursor]) &&
                        pos < std::get<1>(bins[bin_cursor])) {
                        bin_idx = std::get<2>(bins[bin_cursor]);
                    }

                    if (bin_idx < 0 || bin_idx >= num_bins) continue;

                    // Count the forward strand and the reverse complement: the context is the
                    // first k bases of the (k+1)-mer, the next base its last
                    model.increment_both_strands(bin_idx, (int)(kmer >> 2), (int)(kmer & 3),
                                                 (int)(rc_kmer >> 2), (int)(rc_kmer & 3));
                }
            }

            check_interrupt();
        }

        // --- Apply bin mapping ---
        if (has_bin_map && !bin_map_vec.empty()) {
            model.apply_bin_mapping(bin_map_vec);
        }

        // --- Resolve Dirichlet prior pi(b) -----------------------------------
        // 'marginal' uses post-merge counts so it must run after apply_bin_mapping.
        int marginal_fallbacks = 0;
        if (prior_mode == "uniform") {
            model.set_prior_uniform();
        } else if (prior_mode == "marginal") {
            marginal_fallbacks = model.set_prior_from_marginal();
        } else if (prior_mode == "global") {
            model.set_prior_from_global_marginal();
        } else if (prior_mode == "explicit") {
            if (!py_prior_matrix || py_prior_matrix == Py_None) {
                verror("prior_mode='explicit' requires a non-None prior_matrix");
            }
            PMPY arr_prior(PyArray_FROM_OTF(py_prior_matrix, NPY_DOUBLE,
                                             NPY_ARRAY_IN_ARRAY), true);
            if (!arr_prior) {
                PyErr_Clear();
                verror("prior_matrix must be a numeric 2D array");
            }
            PyArrayObject *mat = (PyArrayObject *)(PyObject *)arr_prior;
            if (PyArray_NDIM(mat) != 2 ||
                PyArray_DIM(mat, 0) != num_bins ||
                PyArray_DIM(mat, 1) != NUM_BASES) {
                verror("prior_matrix must be %d x %d (got %d x %d)",
                       num_bins, NUM_BASES,
                       (int)PyArray_DIM(mat, 0), (int)PyArray_DIM(mat, 1));
            }
            double *mat_data = (double *)PyArray_DATA(mat);
            std::vector<std::array<double, NUM_BASES>> pi_rows(num_bins);
            // numpy is row-major by default for new arrays, so [b][a] = mat[b*4 + a]
            for (int b = 0; b < num_bins; ++b) {
                for (int a = 0; a < NUM_BASES; ++a) {
                    pi_rows[b][a] = mat_data[b * NUM_BASES + a];
                }
            }
            model.set_prior_explicit(pi_rows);
        } else {
            verror("Unknown prior_mode: %s", prior_mode.c_str());
        }

        // --- Normalize and build CDF (uses prior set above) ---
        model.normalize_and_build_cdf(pseudocount);

        // --- Build result dict ---
        PMPY result(PyDict_New(), true);
        if (!result) verror("Failed to create result dict");

        // counts: list of 2D numpy arrays (num_bins x [num_kmers, 4])
        PMPY py_counts_list(PyList_New(num_bins), true);
        PMPY py_cdf_list(PyList_New(num_bins), true);

        for (int b = 0; b < num_bins; ++b) {
            // Counts array: num_kmers x 4 (uint64)
            npy_intp count_dims[2] = {num_kmers, NUM_BASES};
            PMPY py_count_mat(PyArray_SimpleNew(2, count_dims, NPY_UINT64), true);
            uint64_t *count_data = (uint64_t *)PyArray_DATA(
                (PyArrayObject *)(PyObject *)py_count_mat);
            for (int ctx = 0; ctx < num_kmers; ++ctx) {
                for (int base = 0; base < NUM_BASES; ++base) {
                    count_data[ctx * NUM_BASES + base] = model.get_count(b, ctx, base);
                }
            }
            py_count_mat.to_be_stolen();
            PyList_SET_ITEM((PyObject *)py_counts_list, b, (PyObject *)py_count_mat);

            // CDF array: num_kmers x 4 (float64)
            npy_intp cdf_dims[2] = {num_kmers, NUM_BASES};
            PMPY py_cdf_mat(PyArray_SimpleNew(2, cdf_dims, NPY_DOUBLE), true);
            double *cdf_data = (double *)PyArray_DATA(
                (PyArrayObject *)(PyObject *)py_cdf_mat);
            for (int ctx = 0; ctx < num_kmers; ++ctx) {
                for (int base = 0; base < NUM_BASES; ++base) {
                    cdf_data[ctx * NUM_BASES + base] = model.get_cdf(b, ctx, base);
                }
            }
            py_cdf_mat.to_be_stolen();
            PyList_SET_ITEM((PyObject *)py_cdf_list, b, (PyObject *)py_cdf_mat);
        }

        // per_bin_kmers: numpy int64 array
        npy_intp pbk_dims[1] = {num_bins};
        PMPY py_pbk(PyArray_SimpleNew(1, pbk_dims, NPY_UINT64), true);
        uint64_t *pbk_data = (uint64_t *)PyArray_DATA(
            (PyArrayObject *)(PyObject *)py_pbk);
        for (int b = 0; b < num_bins; ++b) {
            pbk_data[b] = model.get_bin_kmers(b);
        }

        // total_kmers
        PMPY py_total(PyLong_FromUnsignedLongLong(model.get_total_kmers()), true);
        PMPY py_masked(PyLong_FromUnsignedLongLong(total_masked), true);
        PMPY py_n(PyLong_FromUnsignedLongLong(total_n), true);
        PMPY py_k(PyLong_FromLong(k), true);
        PMPY py_num_kmers(PyLong_FromLong(num_kmers), true);

        // Resolved per-bin prior matrix (n_bins x 4, row-major for numpy).
        npy_intp prior_dims[2] = {num_bins, NUM_BASES};
        PMPY py_prior(PyArray_SimpleNew(2, prior_dims, NPY_DOUBLE), true);
        {
            const auto& prior_vec = model.get_prior();
            double *prior_data = (double *)PyArray_DATA(
                (PyArrayObject *)(PyObject *)py_prior);
            for (int b = 0; b < num_bins; ++b) {
                for (int a = 0; a < NUM_BASES; ++a) {
                    prior_data[b * NUM_BASES + a] = prior_vec[b][a];
                }
            }
        }
        PMPY py_marginal_fallbacks(PyLong_FromLong(marginal_fallbacks), true);

        // PyDict_SetItemString adds its own reference; the PMPY holders drop theirs.
        PyDict_SetItemString(result, "counts", py_counts_list);
        PyDict_SetItemString(result, "cdf", py_cdf_list);
        PyDict_SetItemString(result, "per_bin_kmers", py_pbk);
        PyDict_SetItemString(result, "total_kmers", py_total);
        PyDict_SetItemString(result, "total_masked", py_masked);
        PyDict_SetItemString(result, "total_n", py_n);
        PyDict_SetItemString(result, "k", py_k);
        PyDict_SetItemString(result, "num_kmers", py_num_kmers);
        PyDict_SetItemString(result, "prior", py_prior);
        PyDict_SetItemString(result, "marginal_fallbacks",
                             py_marginal_fallbacks);

        result.to_be_stolen();
        return (PyObject *)result;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    } catch (const std::exception &e) {
        PyMisha::handle_error(e.what());
        return NULL;
    }
}

// ============================================================================
// pm_gsynth_sample
// ============================================================================

/*
 * Sample one or more synthetic genome sequences from a trained model.
 *
 * Python args:
 *   cdf_list       - list of 2D numpy arrays (one per bin), each num_kmers x 4
 *   breaks         - list of float, bin boundaries
 *   bin_indices    - numpy int32 array, flat bin index per iterator position
 *   iter_starts    - numpy int64 array, start of each iter position
 *   iter_ends      - numpy int64 array, end of each iter position
 *   iter_ivids     - numpy int32 array, the row of `intervals` (0-based) each
 *                    iter position belongs to (gextract's intervalID - 1). A
 *                    position takes its bin from the iter positions of the
 *                    interval being sampled only, so that overlapping
 *                    intervals do not see each other's.
 *   intervals      - DataFrame, intervals to synthesize
 *   mask_copy      - DataFrame or None, intervals where original seq is copied
 *   output_path    - str, output file path (ignored if format="vector")
 *   fai_path       - str, path of the .fai index of a FASTA output (ignored otherwise)
 *   output_format  - int: 0=seq, 1=fasta, 2=vector
 *   n_samples      - int, number of samples per interval
 *   seed           - int or None, random seed
 *   k              - int, Markov order (1..10, default 5)
 *   preserve_n     - bool, keep the N (or n) of the reference
 *   fallback_cdf   - None or 4 floats, the CDF of A, C, G, T for the bases
 *                    that have no valid context or bin (the first k bases of
 *                    an interval, bases after an N); None = uniform
 *
 * Returns: list of strings (format=2) or None (format=0,1)
 */
PyObject *pm_gsynth_sample(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        PyObject *py_cdf_list = NULL;
        PyObject *py_breaks = NULL;
        PyObject *py_bin_indices = NULL;
        PyObject *py_iter_starts = NULL;
        PyObject *py_iter_ends = NULL;
        PyObject *py_iter_ivids = NULL;
        PyObject *py_intervals = NULL;
        PyObject *py_mask_copy = NULL;
        const char *output_path = "";
        const char *fai_path = "";
        int output_format = 2;
        int n_samples = 1;
        PyObject *py_seed = NULL;
        int k = 5;
        int preserve_n_arg = 1;
        PyObject *py_fallback_cdf = NULL;

        if (!PyArg_ParseTuple(args, "OOOOOOOOssiiOipO",
                              &py_cdf_list, &py_breaks,
                              &py_bin_indices, &py_iter_starts, &py_iter_ends, &py_iter_ivids,
                              &py_intervals, &py_mask_copy,
                              &output_path, &fai_path, &output_format, &n_samples,
                              &py_seed, &k, &preserve_n_arg, &py_fallback_cdf)) {
            verror("Invalid arguments to pm_gsynth_sample");
        }
        bool preserve_n = (preserve_n_arg != 0);

        // Validate k
        if (k < 1 || k > StratifiedMarkovModel::MAX_K) {
            verror("Markov order k must be in [1, %d], got %d",
                   StratifiedMarkovModel::MAX_K, k);
        }

        // Bases with no valid context or bin are drawn from this CDF (uniform if none)
        bool has_fallback = py_fallback_cdf && py_fallback_cdf != Py_None;
        float fallback_cdf[NUM_BASES];
        if (has_fallback) {
            PMPY arr_fb(PyArray_FROM_OTF(py_fallback_cdf, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY), true);
            if (!arr_fb || PyArray_SIZE((PyArrayObject *)(PyObject *)arr_fb) != NUM_BASES) {
                PyErr_Clear();
                verror("fallback_cdf must be a numeric vector of length %d", NUM_BASES);
            }
            const double *fb = (const double *)PyArray_DATA((PyArrayObject *)(PyObject *)arr_fb);
            cdf_floats(fb, fallback_cdf);
        }
        Drand48 rng;
        auto draw_fallback_base = [&]() -> int {
            if (!has_fallback)
                return static_cast<int>(rng.next() * NUM_BASES);
            float r = static_cast<float>(rng.next());
            for (int b = 0; b < NUM_BASES - 1; ++b) {
                if (r < fallback_cdf[b])
                    return b;
            }
            return NUM_BASES - 1;
        };

        int num_kmers = 1 << (2 * k);  // 4^k

        // Set random seed if provided
        if (py_seed && py_seed != Py_None) {
            long seed = PyLong_AsLong(py_seed);
            if (PyErr_Occurred()) {
                PyErr_Clear();
                verror("seed must be an integer of at most 64 bits");
            }
            pm::rng_seed(seed);
        }

        // --- Parse breaks ---
        if (!PyList_Check(py_breaks)) {
            verror("breaks must be a list");
        }
        Py_ssize_t num_breaks = PyList_Size(py_breaks);
        int num_bins = (int)(num_breaks - 1);
        if (num_bins <= 0) {
            verror("breaks must have at least 2 elements");
        }

        // --- Build CDF data from Python list ---
        // Use flat vector layout: cdf_data[bin][kmer_idx * NUM_BASES + base_idx]
        std::vector<std::vector<float>> cdf_data(num_bins);
        if (!PyList_Check(py_cdf_list) || PyList_Size(py_cdf_list) != num_bins) {
            verror("cdf_list must be a list with %d elements", num_bins);
        }
        for (int b = 0; b < num_bins; ++b) {
            PyObject *py_mat = PyList_GetItem(py_cdf_list, b);
            PMPY arr(PyArray_FROM_OTF(py_mat, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY), true);
            if (!arr) {
                PyErr_Clear();
                verror("CDF matrix %d is not a valid numeric array", b);
            }
            PyArrayObject *mat = (PyArrayObject *)(PyObject *)arr;
            if (PyArray_NDIM(mat) != 2 ||
                PyArray_DIM(mat, 0) != num_kmers ||
                PyArray_DIM(mat, 1) != NUM_BASES) {
                verror("CDF matrix %d must be %d x %d", b, num_kmers, NUM_BASES);
            }
            double *data = (double *)PyArray_DATA(mat);
            cdf_data[b].resize(num_kmers * NUM_BASES);
            for (int i = 0; i < num_kmers * NUM_BASES; i += NUM_BASES)
                cdf_floats(data + i, cdf_data[b].data() + i);
        }

        // --- Parse bin indices ---
        PMPY arr_bins(PyArray_FROM_OTF(py_bin_indices, NPY_INT32,
                                        NPY_ARRAY_IN_ARRAY), true);
        if (!arr_bins) {
            PyErr_Clear();
            verror("bin_indices must be convertible to int32 array");
        }
        int num_iter_positions = (int)PyArray_SIZE((PyArrayObject *)(PyObject *)arr_bins);
        int32_t *bin_indices = (int32_t *)PyArray_DATA((PyArrayObject *)(PyObject *)arr_bins);

        // --- Parse iter_starts ---
        PMPY arr_starts(PyArray_FROM_OTF(py_iter_starts, NPY_INT64,
                                          NPY_ARRAY_IN_ARRAY), true);
        if (!arr_starts) {
            PyErr_Clear();
            verror("iter_starts must be convertible to int64 array");
        }
        int64_t *iter_starts = (int64_t *)PyArray_DATA((PyArrayObject *)(PyObject *)arr_starts);

        // --- Parse iter_ends and iter_ivids ---
        PMPY arr_ends(PyArray_FROM_OTF(py_iter_ends, NPY_INT64,
                                        NPY_ARRAY_IN_ARRAY), true);
        PMPY arr_ivids(PyArray_FROM_OTF(py_iter_ivids, NPY_INT32,
                                         NPY_ARRAY_IN_ARRAY), true);
        if (!arr_ends || !arr_ivids) {
            PyErr_Clear();
            verror("iter_ends and iter_ivids must be convertible to int64 and int32 arrays");
        }
        if (PyArray_SIZE((PyArrayObject *)(PyObject *)arr_starts) != num_iter_positions ||
            PyArray_SIZE((PyArrayObject *)(PyObject *)arr_ends) != num_iter_positions ||
            PyArray_SIZE((PyArrayObject *)(PyObject *)arr_ivids) != num_iter_positions) {
            verror("iterator starts, ends and interval ids must match the bin indices in length");
        }
        int64_t *iter_ends = (int64_t *)PyArray_DATA((PyArrayObject *)(PyObject *)arr_ends);
        int32_t *iter_ivids = (int32_t *)PyArray_DATA((PyArrayObject *)(PyObject *)arr_ivids);

        // --- Parse intervals ---
        const GenomeChromKey &chromkey = g_pmdb->chromkey();
        int num_chroms = (int)chromkey.get_num_chroms();

        std::vector<std::vector<GInterval>> sample_per_chrom(num_chroms);
        {
            std::vector<GInterval> all_intervals;
            convert_py_intervals(py_intervals, all_intervals);
            // udata: the row of the interval, which iter_ivids refer to
            for (size_t i = 0; i < all_intervals.size(); ++i)
                all_intervals[i].udata = (void *)(intptr_t)i;
            for (auto &iv : all_intervals) {
                if (iv.chromid >= 0 && iv.chromid < num_chroms) {
                    sample_per_chrom[iv.chromid].push_back(iv);
                }
            }
            // the intervals of a chromosome in order of start, as R sorts them
            for (auto &ivs : sample_per_chrom)
                std::stable_sort(ivs.begin(), ivs.end(),
                                 [](const GInterval &x, const GInterval &y) { return x.start < y.start; });
        }

        // --- Parse mask_copy intervals ---
        std::vector<std::vector<GInterval>> mask_copy_per_chrom(num_chroms);
        if (py_mask_copy && py_mask_copy != Py_None) {
            std::vector<GInterval> mask_intervals;
            convert_py_intervals(py_mask_copy, mask_intervals);
            std::sort(mask_intervals.begin(), mask_intervals.end(),
                      [](const GInterval &a, const GInterval &b) {
                          return a.chromid < b.chromid ||
                                 (a.chromid == b.chromid && a.start < b.start);
                      });
            for (const auto &iv : mask_intervals) {
                if (iv.chromid >= 0 && iv.chromid < num_chroms) {
                    mask_copy_per_chrom[iv.chromid].push_back(iv);
                }
            }
        }

        if (n_samples < 1) n_samples = 1;

        // --- Bin lookup per interval: (start, end, bin index) of the iter
        // positions of each row of `intervals`, sorted by start ---
        typedef std::tuple<int64_t, int64_t, int> IterBin;
        int max_ivid = -1;
        for (int i = 0; i < num_iter_positions; ++i)
            max_ivid = std::max(max_ivid, (int)iter_ivids[i]);
        std::vector<std::vector<IterBin>> interval_bins(max_ivid + 1);
        for (int i = 0; i < num_iter_positions; ++i) {
            if (iter_ivids[i] >= 0)
                interval_bins[iter_ivids[i]].push_back(
                    std::make_tuple(iter_starts[i], iter_ends[i], (int)bin_indices[i]));
        }
        for (auto &ib : interval_bins)
            std::sort(ib.begin(), ib.end());
        const std::vector<IterBin> no_bins;

        // --- Set up sequence fetcher (for mask_copy) ---
        GenomeSeqFetch seqfetch;
        seqfetch.set_seqdir(g_pmdb->groot() + "/seq");

        // --- Open output ---
        std::ofstream fasta_ofs;
        BufferedFile seq_bfile;
        if (output_format == 1) {
            fasta_ofs.open(output_path);
            if (!fasta_ofs) verror("Failed to open output file: %s", output_path);
        } else if (output_format == 0) {
            seq_bfile.open(output_path, "wb");
            if (seq_bfile.error()) verror("Failed to open output file: %s", output_path);
        }

        PMPY collected_seqs(PyList_New(0), true);
        if (!collected_seqs) verror("Failed to create result list");
        std::vector<FaiEntry> fai_entries;

        // --- Sample per chromosome ---
        for (int chromid = 0; chromid < num_chroms; ++chromid) {
            const auto &sample_ivs = sample_per_chrom[chromid];
            if (sample_ivs.empty()) continue;

            int64_t chrom_size = chromkey.get_chrom_size(chromid);
            if (chrom_size <= 0) continue;

            const std::string &chrom_name = chromkey.id2chrom(chromid);
            const auto &mask_copy_ivs = mask_copy_per_chrom[chromid];

            for (size_t iv_idx = 0; iv_idx < sample_ivs.size(); ++iv_idx) {
                const GInterval &iv = sample_ivs[iv_idx];
                intptr_t ivid = (intptr_t)iv.udata;
                const std::vector<IterBin> &bins =
                    ivid >= 0 && ivid < (intptr_t)interval_bins.size() ? interval_bins[ivid] : no_bins;
                int64_t interval_start = std::max<int64_t>(0, iv.start);
                int64_t interval_end = std::min<int64_t>(chrom_size, iv.end);
                if (interval_end <= interval_start) continue;

                int64_t interval_len = interval_end - interval_start;

                // Load original sequence whenever we need to consult it:
                // for mask_copy regions, or for preserve_n's per-position
                // N check.
                std::vector<char> original_seq;
                if (!mask_copy_ivs.empty() || preserve_n) {
                    GInterval read_iv(chromid, interval_start, interval_end, 0);
                    seqfetch.read_interval(read_iv, chromkey, original_seq);
                }

                for (int sample_idx = 0; sample_idx < n_samples; ++sample_idx) {
                    // Bin queries use pos - k (the leftmost base of the
                    // (k+1)-mer context), matching the convention used by
                    // training. The first sampled position is
                    // interval_start + k, so the first query is at
                    // interval_start.
                    size_t bin_cursor = 0;
                    int64_t first_query = interval_start;
                    if (!bins.empty()) {
                        while (bin_cursor + 1 < bins.size() &&
                               first_query >= std::get<0>(bins[bin_cursor + 1])) {
                            ++bin_cursor;
                        }
                    }

                    std::vector<char> synth_seq(interval_len);

                    // The last k bases written, as a code kept up base by base: the context of
                    // the next one when all of them are A, C, G or T
                    const uint32_t context_mask = (uint32_t)(num_kmers - 1);
                    uint32_t context = 0;
                    int run = 0;    // the A, C, G or T in a row up to the last base written, k at most
                    auto put = [&](int64_t at, char c) {
                        synth_seq[at] = c;
                        const int base = s_base_code.code[(unsigned char)c];
                        if (base < 0) {
                            run = 0;
                        } else {
                            context = ((context << 2) | (uint32_t)base) & context_mask;
                            if (run < k)
                                ++run;
                        }
                    };
                    const bool has_mask = !mask_copy_ivs.empty();
                    const int64_t original_len = (int64_t)original_seq.size();

                    size_t mask_cursor = 0;
                    while (mask_cursor < mask_copy_ivs.size() &&
                           mask_copy_ivs[mask_cursor].end <= interval_start) {
                        ++mask_cursor;
                    }

                    // Initialize first k bases
                    int64_t init_len = std::min<int64_t>(k, interval_len);
                    for (int64_t i = 0; i < init_len; ++i) {
                        int64_t pos = interval_start + i;
                        if (has_mask && is_position_masked(pos, mask_copy_ivs, mask_cursor) &&
                            i < original_len) {
                            put(i, original_seq[i]);
                            continue;
                        }
                        // preserve_n: keep N (or n) from the reference rather
                        // than fabricating an ACGT base at a gap position.
                        if (preserve_n && i < original_len) {
                            char orig = original_seq[i];
                            if (orig == 'N' || orig == 'n') {
                                put(i, orig);
                                continue;
                            }
                        }
                        put(i, StratifiedMarkovModel::decode_base(draw_fallback_base()));
                    }

                    // Sample remaining using Markov chain
                    for (int64_t pos = interval_start + init_len; pos < interval_end; ++pos) {
                        int64_t rel_pos = pos - interval_start;

                        // Check mask_copy
                        if (has_mask && is_position_masked(pos, mask_copy_ivs, mask_cursor)) {
                            if (rel_pos < original_len) {
                                put(rel_pos, original_seq[rel_pos]);
                            } else {
                                put(rel_pos, StratifiedMarkovModel::decode_base(draw_fallback_base()));
                            }
                            continue;
                        }

                        // preserve_n: keep N (or n) from the reference rather
                        // than fabricating an ACGT base at a gap position.
                        if (preserve_n && rel_pos < original_len) {
                            char orig = original_seq[rel_pos];
                            if (orig == 'N' || orig == 'n') {
                                put(rel_pos, orig);
                                continue;
                            }
                        }

                        // Find bin for this position. Use pos - k (the
                        // context-leftmost base) to match training, which
                        // attributes each (k+1)-mer event to bin_at(pos - k).
                        int64_t bin_query_pos = pos - k;
                        int bin_idx = -1;
                        if (!bins.empty()) {
                            while (bin_cursor + 1 < bins.size() &&
                                   bin_query_pos >= std::get<0>(bins[bin_cursor + 1])) {
                                ++bin_cursor;
                            }
                            if (bin_query_pos >= std::get<0>(bins[bin_cursor]) &&
                                bin_query_pos < std::get<1>(bins[bin_cursor])) {
                                bin_idx = std::get<2>(bins[bin_cursor]);
                            }
                        }

                        int next_base;
                        if (run < k || bin_idx < 0 || bin_idx >= num_bins) {
                            next_base = draw_fallback_base();
                        } else {
                            // the first base whose CDF value is above the draw, or the last base
                            float r = static_cast<float>(rng.next());
                            const float *cdf = cdf_data[bin_idx].data() + (size_t)context * NUM_BASES;
                            next_base = __builtin_ctz((unsigned)(r < cdf[0]) | (unsigned)(r < cdf[1]) << 1 |
                                                      (unsigned)(r < cdf[2]) << 2 | 8u);
                        }

                        // put() of a base of known code
                        synth_seq[rel_pos] = "ACGT"[next_base];
                        context = ((context << 2) | (uint32_t)next_base) & context_mask;
                        if (run < k)
                            ++run;
                    }

                    // Write output
                    if (output_format == 2) {
                        collect_seq(collected_seqs, synth_seq);
                    } else if (output_format == 1) {
                        std::string header = chrom_name;
                        if (!(interval_start == 0 && interval_end == chrom_size)) {
                            header = chrom_name + ":" +
                                     std::to_string(interval_start) + "-" +
                                     std::to_string(interval_end);
                        }
                        if (n_samples > 1) {
                            header += "_sample" + std::to_string(sample_idx + 1);
                        }
                        long long header_offset = static_cast<long long>(fasta_ofs.tellp());
                        FaiEntry entry;
                        errno = 0;
                        write_fasta_record(fasta_ofs, header, synth_seq, 60,
                                           header_offset, &entry);
                        if (!fasta_ofs)
                            write_failed(output_path, errno);
                        fai_entries.push_back(entry);
                    } else {
                        seq_bfile.write(&synth_seq[0], synth_seq.size());
                    }
                }
            }
            check_interrupt();
        }

        // Close files
        if (output_format == 1) {
            close_fasta(fasta_ofs, output_path);
            // the samtools-compatible .fai index of the FASTA
            write_fai(fai_path, fai_entries);
        } else if (output_format == 0) {
            seq_bfile.close();
        }

        // Return result
        if (output_format == 2) {
            collected_seqs.to_be_stolen();
            return (PyObject *)collected_seqs;
        }

        Py_RETURN_NONE;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    } catch (const std::exception &e) {
        PyMisha::handle_error(e.what());
        return NULL;
    }
}

// ============================================================================
// pm_gsynth_replace_kmer
// ============================================================================

/*
 * Iteratively replace a k-mer in genome sequences.
 *
 * Python args:
 *   target         - str, target k-mer
 *   replacement    - str, replacement sequence
 *   intervals      - DataFrame, intervals to process
 *   output_path    - str, output file path
 *   output_format  - int: 0=seq, 1=fasta, 2=vector
 *
 * Returns: list of strings (format=2) or None
 */
PyObject *pm_gsynth_replace_kmer(PyObject *self, PyObject *args)
{
    try {
        PyMisha pymisha(true);

        const char *target_str = NULL;
        const char *replacement_str = NULL;
        PyObject *py_intervals = NULL;
        const char *output_path = "";
        int output_format = 2;

        if (!PyArg_ParseTuple(args, "ssOsi",
                              &target_str, &replacement_str,
                              &py_intervals, &output_path, &output_format)) {
            verror("Invalid arguments to pm_gsynth_replace_kmer");
        }

        std::string target(target_str);
        std::string replacement(replacement_str);

        if (target.empty() || replacement.empty()) {
            verror("target and replacement cannot be empty");
        }
        if (target.length() != replacement.length()) {
            verror("target and replacement must have the same length");
        }

        // Convert to uppercase
        for (auto &c : target) c = toupper(c);
        for (auto &c : replacement) c = toupper(c);

        // --- Parse intervals ---
        const GenomeChromKey &chromkey = g_pmdb->chromkey();
        int num_chroms = (int)chromkey.get_num_chroms();

        std::vector<std::vector<GInterval>> intervals_per_chrom(num_chroms);
        {
            std::vector<GInterval> all_intervals;
            convert_py_intervals(py_intervals, all_intervals);
            for (auto &iv : all_intervals) {
                if (iv.chromid >= 0 && iv.chromid < num_chroms) {
                    intervals_per_chrom[iv.chromid].push_back(iv);
                }
            }
            // the intervals of a chromosome in order of start, as R sorts them
            for (auto &ivs : intervals_per_chrom)
                std::stable_sort(ivs.begin(), ivs.end(),
                                 [](const GInterval &x, const GInterval &y) { return x.start < y.start; });
        }

        // --- Set up sequence fetcher ---
        GenomeSeqFetch seqfetch;
        seqfetch.set_seqdir(g_pmdb->groot() + "/seq");

        // --- Open output ---
        std::ofstream fasta_ofs;
        BufferedFile seq_bfile;
        if (output_format == 1) {
            fasta_ofs.open(output_path);
            if (!fasta_ofs) verror("Failed to open output file: %s", output_path);
        } else if (output_format == 0) {
            seq_bfile.open(output_path, "wb");
            if (seq_bfile.error()) verror("Failed to open output file: %s", output_path);
        }

        PMPY collected_seqs(PyList_New(0), true);
        if (!collected_seqs) verror("Failed to create result list");
        size_t kmer_len = target.length();
        char upper[256];
        for (int c = 0; c < 256; ++c)
            upper[c] = (char)toupper(c);

        // --- Process intervals ---
        for (int chromid = 0; chromid < num_chroms; ++chromid) {
            const auto &intervals = intervals_per_chrom[chromid];
            if (intervals.empty()) continue;

            int64_t chrom_size = chromkey.get_chrom_size(chromid);
            if (chrom_size <= 0) continue;
            const std::string &chrom_name = chromkey.id2chrom(chromid);

            for (const auto &iv : intervals) {
                int64_t interval_start = std::max<int64_t>(0, iv.start);
                int64_t interval_end = std::min<int64_t>(chrom_size, iv.end);
                if (interval_end <= interval_start) continue;

                // Read original sequence
                std::vector<char> seq;
                GInterval read_iv(chromid, interval_start, interval_end, 0);
                seqfetch.read_interval(read_iv, chromkey, seq);

                // Matched in upper case; out keeps the case of the bases that are not replaced
                std::vector<char> out(seq);
                for (auto &c : seq) c = upper[(unsigned char)c];

                // Iteratively replace: passes from left to right, each replacing every match as
                // it comes to it, until a pass finds none. Replacing a k-mer by itself changes
                // nothing (and would match forever), so it is a no-op.
                if (target != replacement && seq.size() >= kmer_len) {
                    const char *t = target.data(), *r = replacement.data();
                    const size_t last = seq.size() - kmer_len;
                    // where the pass replaced, in order
                    std::vector<size_t> hits, next_hits;

                    // The first pass looks at every position
                    for (size_t i = 0; i <= last; ++i) {
                        const char *p = (const char *)memchr(&seq[i], t[0], last - i + 1);
                        if (!p)
                            break;
                        i = p - &seq[0];
                        if (!memcmp(p, t, kmer_len)) {
                            memcpy(&seq[i], r, kmer_len);
                            memcpy(&out[i], r, kmer_len);
                            hits.push_back(i);
                        }
                    }

                    // A later pass can match only where the sequence changed after the pass
                    // before looked: at the kmer_len - 1 positions before a replacement of that
                    // pass, and, as in every pass, at those after a replacement of its own
                    while (!hits.empty()) {
                        next_hits.clear();
                        size_t h = 0;         // the first replacement of the pass before at or after i
                        size_t i = 0;         // the positions before it are done
                        size_t own_end = 0;   // the positions before it follow a replacement of this pass
                        while (true) {
                            if (i >= own_end) {
                                while (h < hits.size() && hits[h] <= i)
                                    ++h;
                                if (h == hits.size())
                                    break;
                                i = std::max(i, hits[h] >= kmer_len - 1 ? hits[h] - (kmer_len - 1) : (size_t)0);
                            }
                            if (i > last)
                                break;
                            if (!memcmp(&seq[i], t, kmer_len)) {
                                memcpy(&seq[i], r, kmer_len);
                                memcpy(&out[i], r, kmer_len);
                                next_hits.push_back(i);
                                own_end = i + kmer_len;
                            }
                            ++i;
                        }
                        hits.swap(next_hits);
                    }
                }

                // Write output
                if (output_format == 2) {
                    collect_seq(collected_seqs, out);
                } else if (output_format == 1) {
                    std::string header = chrom_name;
                    if (intervals.size() > 1) {
                        header += "_" + std::to_string(interval_start) + "_" +
                                  std::to_string(interval_end);
                    }
                    errno = 0;
                    write_fasta_record(fasta_ofs, header, out, 60, 0, nullptr);
                    if (!fasta_ofs)
                        write_failed(output_path, errno);
                } else {
                    seq_bfile.write(&out[0], out.size());
                }
            }
            check_interrupt();
        }

        // Close files
        if (output_format == 1) close_fasta(fasta_ofs, output_path);
        else if (output_format == 0) seq_bfile.close();

        // Return result
        if (output_format == 2) {
            collected_seqs.to_be_stolen();
            return (PyObject *)collected_seqs;
        }

        Py_RETURN_NONE;

    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return NULL;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return NULL;
    } catch (const std::exception &e) {
        PyMisha::handle_error(e.what());
        return NULL;
    }
}
