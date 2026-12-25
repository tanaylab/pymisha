// pm_pwm_score_strings: Score raw Python strings using the PWMScorer engine.
// This avoids the genome database dependency and works on arbitrary sequences.

#include "pymisha.h"
#include "PWMScorer.h"
#include "DnaPSSM.h"
#include "GenomeUtils.h"
#include "util.h"
#include <algorithm>
#include <functional>
#include <vector>
#include <string>
#include <cstring>
#include <cmath>
#include <limits>

namespace {

// Parse PSSM from numpy array — same logic as PMVTrack.cpp parse_pssm
bool parse_pssm_strings(PyObject *obj, DnaPSSM &pssm, double prior) {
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

} // anonymous namespace


/*
 * pm_pwm_score_strings(seqs, pssm, prior, mode, bidirect, strand,
 *                      score_thresh, extend, spat_factor, spat_bin)
 *
 * seqs:         list of str (DNA sequences)
 * pssm:         numpy 2D array (Lx4 or 4xL)
 * prior:        float (default 0.01)
 * mode:         str — "lse", "max", "pos", or "count"
 * bidirect:     bool (default True)
 * strand:       int (default 0) — 0=both, 1=forward, -1=reverse
 * score_thresh: float (default 0.0)
 * extend:       bool (default False)
 * spat_factor:  numpy 1D array or None
 * spat_bin:     int (default 1)
 *
 * Returns: 1D numpy array of float64 scores
 */
PyObject *pm_pwm_score_strings(PyObject *self, PyObject *args)
{
    PyObject *py_seqs = nullptr;
    PyObject *py_pssm = nullptr;
    double prior = 0.01;
    const char *mode_str = "lse";
    int bidirect = 1;
    int strand_mode = 0;
    double score_thresh = 0.0;
    int extend = 0;
    PyObject *py_spat_factor = nullptr;
    int spat_bin = 1;

    if (!PyArg_ParseTuple(args, "OO|dsiidiOi",
                          &py_seqs, &py_pssm,
                          &prior, &mode_str, &bidirect, &strand_mode,
                          &score_thresh, &extend, &py_spat_factor, &spat_bin)) {
        return nullptr;
    }

    try {
        // Parse sequences
        if (!PyList_Check(py_seqs)) {
            PyErr_SetString(PyExc_TypeError, "seqs must be a list of strings");
            return nullptr;
        }
        Py_ssize_t n_seqs = PyList_Size(py_seqs);

        // Parse PSSM
        DnaPSSM pssm;
        if (!parse_pssm_strings(py_pssm, pssm, prior)) {
            PyErr_SetString(PyExc_ValueError, "pssm must be a numeric array with shape Lx4 or 4xL");
            return nullptr;
        }

        // Set bidirectional mode
        pssm.set_bidirect(bidirect != 0);
        char strand = (bidirect != 0) ? 0 : (char)strand_mode;

        if (strcmp(mode_str, "scores") == 0) {
            // One float32 array per string: the score of each window, the float terms in the
            // order the pwm virtual track adds them at iterator = 1. bidirect: calc_like and
            // calc_like_rc, joined by log_sum_log; strand = -1 alone: calc_like over the
            // reverse-complemented string (calc_like_rc adds the same terms in the opposite
            // order, which can differ in the last bit).
            const int w = pssm.size();
            const bool reverse_only = !bidirect && strand_mode == -1;
            PMPY list(PyList_New(n_seqs), true);
            if (!list) return nullptr;
            for (Py_ssize_t i = 0; i < n_seqs; ++i) {
                PyObject *py_seq = PyList_GetItem(py_seqs, i);
                if (!py_seq || !PyUnicode_Check(py_seq)) {
                    PyErr_SetString(PyExc_TypeError, "seqs must be a list of strings");
                    return nullptr;
                }
                Py_ssize_t len = 0;
                const char *p = py_seq_bytes(py_seq, &len);
                if (!p) return nullptr;
                const std::string seq(p, (size_t)len);
                const std::string rc = reverse_only ? seq2reverse_complementary(seq) : std::string();
                const npy_intp nw = len >= w ? (npy_intp)(len - w + 1) : 0;
                PMPY arr(PyArray_SimpleNew(1, &nw, NPY_FLOAT), true);
                if (!arr) {
                    PyErr_SetString(PyExc_MemoryError, "Failed to allocate result array");
                    return nullptr;
                }
                float *o = (float *)PyArray_DATA((PyArrayObject *)*arr);
                for (npy_intp j = 0; j < nw; ++j) {
                    if ((j & 0xFFFFF) == 0)
                        check_interrupt();
                    std::string::const_iterator pos = seq.begin() + j;
                    float val;
                    if (bidirect) {
                        float tr;
                        pssm.calc_like(pos, val);
                        pssm.calc_like_rc(pos, tr);
                        log_sum_log(val, tr);
                    } else if (reverse_only) {
                        std::string::const_iterator rpos = rc.begin() + (len - j - w);
                        pssm.calc_like(rpos, val);
                    } else {
                        pssm.calc_like(pos, val);
                    }
                    o[j] = val;
                }
                arr.to_be_stolen();
                PyList_SetItem(*list, i, *arr);
            }
            return_py(list);
        }

        // Map scoring mode
        PWMScorer::ScoringMode pwm_mode = PWMScorer::TOTAL_LIKELIHOOD;
        if (strcmp(mode_str, "lse") == 0) {
            pwm_mode = PWMScorer::TOTAL_LIKELIHOOD;
        } else if (strcmp(mode_str, "max") == 0) {
            pwm_mode = PWMScorer::MAX_LIKELIHOOD;
        } else if (strcmp(mode_str, "pos") == 0) {
            pwm_mode = PWMScorer::MAX_LIKELIHOOD_POS;
        } else if (strcmp(mode_str, "count") == 0) {
            pwm_mode = PWMScorer::MOTIF_COUNT;
        } else {
            PyErr_Format(PyExc_ValueError, "Unknown mode '%s'. Must be 'lse', 'max', 'pos', or 'count'", mode_str);
            return nullptr;
        }

        // Parse spatial factor if provided
        std::vector<float> spat_factor;
        if (py_spat_factor && py_spat_factor != Py_None) {
            PMPY arr(PyArray_FROM_OTF(py_spat_factor, NPY_DOUBLE, NPY_ARRAY_ALIGNED | NPY_ARRAY_FORCECAST), true);
            if (arr && PyArray_NDIM((PyArrayObject *)*arr) == 1) {
                npy_intp n = PyArray_DIM((PyArrayObject *)*arr, 0);
                spat_factor.resize(n);
                for (npy_intp i = 0; i < n; ++i) {
                    double v = *(double *)PyArray_GETPTR1((PyArrayObject *)*arr, i);
                    spat_factor[i] = (float)v;
                }
            }
        }

        // Create scorer (no genome database needed)
        PWMScorer scorer(pssm, pwm_mode, strand, spat_factor, spat_bin,
                         (float)score_thresh, extend != 0);

        // Allocate output array
        npy_intp dims[1] = {(npy_intp)n_seqs};
        PMPY py_result(PyArray_SimpleNew(1, dims, NPY_DOUBLE), true);
        if (!py_result) {
            PyErr_SetString(PyExc_MemoryError, "Failed to allocate result array");
            return nullptr;
        }
        double *out = (double *)PyArray_DATA((PyArrayObject *)*py_result);

        // Score each sequence
        for (Py_ssize_t i = 0; i < n_seqs; ++i) {
            PyObject *py_seq = PyList_GetItem(py_seqs, i);
            if (!py_seq || !PyUnicode_Check(py_seq)) {
                out[i] = std::numeric_limits<double>::quiet_NaN();
                continue;
            }

            Py_ssize_t seq_len = 0;
            const char *seq = py_seq_bytes(py_seq, &seq_len);
            if (!seq)
                return nullptr;
            if (seq_len <= 0) {
                out[i] = std::numeric_limits<double>::quiet_NaN();
                continue;
            }

            out[i] = (double)scorer.score_string(seq, (int)seq_len);
        }

        return_py(py_result);

    } catch (const TGLException &e) {
        PyErr_SetString(PyExc_RuntimeError, e.msg());
        return nullptr;
    } catch (const std::exception &e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
}


// ---------------------------------------------------------------------------
// Window scores in double (gseq_pwm without a region of interest)
// ---------------------------------------------------------------------------

namespace {

// The sum of n doubles in the order numpy's add.reduce adds them (pairwise summation), so that
// a window's score is the number numpy gives for the same terms.
double numpy_sum(const double *a, npy_intp n)
{
    if (n < 8) {
        double res = 0.;
        for (npy_intp i = 0; i < n; ++i)
            res += a[i];
        return res;
    }
    if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; ++j)
            r[j] = a[j];
        npy_intp i;
        for (i = 8; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; ++j)
                r[j] += a[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i)
            res += a[i];
        return res;
    }
    npy_intp n2 = n / 2;
    n2 -= n2 % 8;
    return numpy_sum(a, n2) + numpy_sum(a + n2, n - n2);
}

// numpy's logaddexp
inline double numpy_logaddexp(double x, double y)
{
    if (x == y)
        return x + 0.693147180559945309417232121458176568;
    const double tmp = x - y;
    if (tmp > 0)
        return x + log1p(exp(-tmp));
    if (tmp <= 0)
        return y + log1p(exp(tmp));
    return tmp;     // NaN
}

// Python's (a_score, a_pos, a_strand) < (b_score, b_pos, b_strand) for the keys
// (-score, position, -strand) of two candidate windows
inline bool pos_key_before(double sa, npy_intp ia, int da, double sb, npy_intp ib, int db)
{
    if (!(-sa == -sb))
        return -sa < -sb;
    if (ia != ib)
        return ia < ib;
    return -da < -db;
}

// numpy's argmax: the first NaN when there is one, or the first of the largest values
inline npy_intp numpy_argmax(const double *v, npy_intp n)
{
    npy_intp best = 0;
    for (npy_intp i = 0; i < n; ++i) {
        if (v[i] != v[i])
            return i;
        if (v[i] > v[best])
            best = i;
    }
    return best;
}

} // anonymous namespace

/*
 * pm_pwm_windows(seqs, idx, log_pssm, avg_log, unknown_log, bad, scan_fwd, scan_rev,
 *                spat_log, spat_bin, mode, score_thresh, out)
 *
 * The scores, in double, of every window of each sequence, reduced by mode. A window's score
 * on a strand is the sum of its bases' log-probabilities, added in numpy's order; a window with
 * a base that is not A, C, G or T adds its terms one by one from the left, taking for such a base
 * the column's avg_log (unknown_log None) or unknown_log; a window with a byte marked in bad
 * scores -inf. With both strands the two scores of a window are joined by logaddexp.
 *
 * seqs:        list of str, one byte a character
 * idx:         int64 array of the sequences to score, or None for all
 * log_pssm:    (w, 4) float64
 * avg_log:     (w,) float64
 * unknown_log: float or None
 * bad:         256 bytes (indexed by the upper-cased byte) or None
 * spat_log:    float64 array of log spatial factors or None, spat_bin the bin size
 * mode:        "lse": fills out, a (len(idx), L - w + 1) float64 array, with the window scores
 *              of sequences of one length L, and returns None;
 *              "max", "count": returns a float64 array, NaN for a sequence shorter than w;
 *              "pos": returns (float64 array of 1-based positions, int64 array of strands)
 */
PyObject *pm_pwm_windows(PyObject *self, PyObject *args)
{
    PyObject *py_seqs, *py_idx, *py_log_pssm, *py_avg_log, *py_unknown, *py_bad, *py_spat, *py_out;
    int scan_fwd, scan_rev, spat_bin;
    const char *mode_str;
    double score_thresh;

    if (!PyArg_ParseTuple(args, "OOOOOOiiOisdO", &py_seqs, &py_idx, &py_log_pssm, &py_avg_log, &py_unknown, &py_bad,
                          &scan_fwd, &scan_rev, &py_spat, &spat_bin, &mode_str, &score_thresh, &py_out))
        return nullptr;

    try {
        if (!PyList_Check(py_seqs)) {
            PyErr_SetString(PyExc_TypeError, "seqs must be a list of strings");
            return nullptr;
        }
        const std::string mode(mode_str);
        const bool lse = mode == "lse", is_max = mode == "max", is_count = mode == "count", is_pos = mode == "pos";
        if (!lse && !is_max && !is_count && !is_pos) {
            PyErr_SetString(PyExc_ValueError, "Unknown mode");
            return nullptr;
        }

        PMPY lp_arr(PyArray_FROM_OTF(py_log_pssm, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY), true);
        PMPY avg_arr(PyArray_FROM_OTF(py_avg_log, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY), true);
        if (!lp_arr || !avg_arr)
            return nullptr;
        if (PyArray_NDIM((PyArrayObject *)*lp_arr) != 2 || PyArray_DIM((PyArrayObject *)*lp_arr, 1) != 4 ||
            PyArray_SIZE((PyArrayObject *)*avg_arr) != PyArray_DIM((PyArrayObject *)*lp_arr, 0)) {
            PyErr_SetString(PyExc_ValueError, "log_pssm must be (w, 4) and avg_log (w,)");
            return nullptr;
        }
        const npy_intp w = PyArray_DIM((PyArrayObject *)*lp_arr, 0);
        const double *lp = (const double *)PyArray_DATA((PyArrayObject *)*lp_arr);
        const double *avg = (const double *)PyArray_DATA((PyArrayObject *)*avg_arr);
        // the reverse strand's term of column j for the base of code c
        std::vector<double> rlp((size_t)w * 4);
        for (npy_intp j = 0; j < w; ++j)
            for (int c = 0; c < 4; ++c)
                rlp[j * 4 + c] = lp[(w - 1 - j) * 4 + (3 - c)];

        const bool unknown_avg = py_unknown == Py_None;
        const double unknown_log = unknown_avg ? 0. : PyFloat_AsDouble(py_unknown);
        if (PyErr_Occurred())
            return nullptr;

        unsigned char bad[256] = {0};
        if (py_bad != Py_None) {
            char *b;
            Py_ssize_t blen;
            if (PyBytes_AsStringAndSize(py_bad, &b, &blen) < 0)
                return nullptr;
            if (blen != 256) {
                PyErr_SetString(PyExc_ValueError, "bad must hold 256 bytes");
                return nullptr;
            }
            memcpy(bad, b, 256);
        }

        PMPY spat_arr;
        const double *spat = nullptr;
        npy_intp n_spat = 0;
        if (py_spat != Py_None) {
            spat_arr.assign(PyArray_FROM_OTF(py_spat, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY), true);
            if (!spat_arr)
                return nullptr;
            n_spat = PyArray_SIZE((PyArrayObject *)*spat_arr);
            spat = n_spat ? (const double *)PyArray_DATA((PyArrayObject *)*spat_arr) : nullptr;
            if (spat && spat_bin < 1) {
                PyErr_SetString(PyExc_ValueError, "spat_bin must be positive");
                return nullptr;
            }
        }

        const Py_ssize_t n_seqs = PyList_GET_SIZE(py_seqs);
        PMPY idx_arr;
        const int64_t *idx = nullptr;
        npy_intp n = n_seqs;
        if (py_idx != Py_None) {
            idx_arr.assign(PyArray_FROM_OTF(py_idx, NPY_INT64, NPY_ARRAY_IN_ARRAY), true);
            if (!idx_arr)
                return nullptr;
            idx = (const int64_t *)PyArray_DATA((PyArrayObject *)*idx_arr);
            n = PyArray_SIZE((PyArrayObject *)*idx_arr);
        }

        double *out = nullptr;
        npy_intp out_cols = 0;
        PMPY res, res_strand;
        int64_t *strands = nullptr;
        if (lse) {
            if (!PyArray_Check(py_out) || PyArray_TYPE((PyArrayObject *)py_out) != NPY_DOUBLE ||
                PyArray_NDIM((PyArrayObject *)py_out) != 2 || !PyArray_IS_C_CONTIGUOUS((PyArrayObject *)py_out) ||
                !PyArray_ISWRITEABLE((PyArrayObject *)py_out) || PyArray_DIM((PyArrayObject *)py_out, 0) != n) {
                PyErr_SetString(PyExc_ValueError, "out must be a writeable C-contiguous float64 array of a row a sequence");
                return nullptr;
            }
            out = (double *)PyArray_DATA((PyArrayObject *)py_out);
            out_cols = PyArray_DIM((PyArrayObject *)py_out, 1);
        } else {
            res.assign(PyArray_SimpleNew(1, &n, NPY_DOUBLE), true);
            if (!res)
                return nullptr;
            out = (double *)PyArray_DATA((PyArrayObject *)*res);
            if (is_pos) {
                res_strand.assign(PyArray_ZEROS(1, &n, NPY_INT64, 0), true);
                if (!res_strand)
                    return nullptr;
                strands = (int64_t *)PyArray_DATA((PyArrayObject *)*res_strand);
            }
        }

        int8_t code[256];
        memset(code, -1, sizeof(code));
        code['A'] = 0;
        code['C'] = 1;
        code['G'] = 2;
        code['T'] = 3;

        const double ninf = -std::numeric_limits<double>::infinity();
        const double nan = std::numeric_limits<double>::quiet_NaN();
        std::vector<int8_t> codes;
        std::vector<double> fwd, rev, terms((size_t)w + 1);
        // per base: the bases in a row up to it that are A, C, G or T, and that are not marked bad
        std::vector<npy_intp> known_run, good_run;

        for (npy_intp row = 0; row < n; ++row) {
            if ((row & 0x3FF) == 0)
                check_interrupt();
            const int64_t at = idx ? idx[row] : row;
            if (at < 0 || at >= n_seqs) {
                PyErr_SetString(PyExc_IndexError, "sequence index out of range");
                return nullptr;
            }
            PyObject *py_seq = PyList_GET_ITEM(py_seqs, at);
            if (!PyUnicode_Check(py_seq)) {
                PyErr_SetString(PyExc_TypeError, "seqs must be a list of strings");
                return nullptr;
            }
            Py_ssize_t len = 0;
            const unsigned char *seq = (const unsigned char *)py_seq_bytes(py_seq, &len);
            if (!seq)
                return nullptr;

            if (len < w) {
                if (lse) {
                    PyErr_SetString(PyExc_ValueError, "a sequence is shorter than the motif");
                    return nullptr;
                }
                out[row] = nan;
                continue;
            }
            const npy_intp nw = len - w + 1;
            if (lse && nw != out_cols) {
                PyErr_SetString(PyExc_ValueError, "the sequences of a call must have the length of out");
                return nullptr;
            }

            codes.resize(len);
            known_run.resize(len);
            good_run.resize(len);
            {
                npy_intp known = 0, good = 0;
                for (Py_ssize_t i = 0; i < len; ++i) {
                    unsigned char b = seq[i];
                    if (b >= 'a' && b <= 'z')
                        b -= 32;
                    codes[i] = code[b];
                    known = codes[i] >= 0 ? known + 1 : 0;
                    good = bad[b] ? 0 : good + 1;
                    known_run[i] = known;
                    good_run[i] = good;
                }
            }

            double *u = lse ? out + row * out_cols : nullptr;
            if (!lse || (scan_fwd && scan_rev)) {
                fwd.resize(nw);
                rev.resize(nw);
            }
            double *f = scan_fwd ? (scan_rev || !lse ? fwd.data() : u) : nullptr;
            double *r = scan_rev ? (scan_fwd || !lse ? rev.data() : u) : nullptr;

            for (npy_intp i = 0; i < nw; ++i) {
                const int8_t *c = &codes[i];
                const npy_intp last = i + w - 1;
                double sf = ninf, sr = ninf;
                // a motif of no columns: every window scores 0
                if (!w || good_run[last] >= w) {
                    if (!w || known_run[last] >= w) {
                        if (f) {
                            for (npy_intp j = 0; j < w; ++j)
                                terms[j] = lp[j * 4 + c[j]];
                            sf = 0. + numpy_sum(terms.data(), w);
                        }
                        if (r) {
                            for (npy_intp j = 0; j < w; ++j)
                                terms[j] = rlp[j * 4 + c[j]];
                            sr = 0. + numpy_sum(terms.data(), w);
                        }
                    } else {
                        if (f) {
                            sf = 0.;
                            for (npy_intp j = 0; j < w; ++j)
                                sf += c[j] < 0 ? (unknown_avg ? avg[j] : unknown_log) : lp[j * 4 + c[j]];
                        }
                        if (r) {
                            sr = 0.;
                            for (npy_intp j = 0; j < w; ++j)
                                sr += c[j] < 0 ? (unknown_avg ? avg[w - 1 - j] : unknown_log) : rlp[j * 4 + c[j]];
                        }
                    }
                }
                if (spat) {
                    const double sl = spat[std::min(i / spat_bin, n_spat - 1)];
                    if (f && std::isfinite(sf))
                        sf += sl;
                    if (r && std::isfinite(sr))
                        sr += sl;
                }
                if (f)
                    f[i] = sf;
                if (r)
                    r[i] = sr;
            }

            if (is_pos) {
                // the higher score, then the earlier start, then the forward strand
                bool found = false;
                double best_s = 0;
                npy_intp best_i = 0;
                int best_d = 0;
                for (int d = 1; d >= -1; d -= 2) {
                    const double *v = d == 1 ? f : r;
                    if (!v)
                        continue;
                    bool any_finite = false;
                    for (npy_intp i = 0; i < nw && !any_finite; ++i)
                        any_finite = std::isfinite(v[i]);
                    if (!any_finite)
                        continue;
                    const npy_intp i = numpy_argmax(v, nw);
                    if (!found || pos_key_before(v[i], i, d, best_s, best_i, best_d)) {
                        found = true;
                        best_s = v[i];
                        best_i = i;
                        best_d = d;
                    }
                }
                out[row] = found ? (double)(best_i + 1) : nan;
                strands[row] = found ? best_d : 0;
                continue;
            }

            // the two readings of a window, joined
            const double *v = f ? f : r;
            if (f && r) {
                double *dst = lse ? u : fwd.data();
                for (npy_intp i = 0; i < nw; ++i)
                    dst[i] = numpy_logaddexp(f[i], r[i]);
                v = dst;
            }
            if (lse)
                continue;
            if (!v) {
                out[row] = is_count ? 0. : nan;
            } else if (is_max) {
                double best = nan;
                for (npy_intp i = 0; i < nw; ++i)
                    if (v[i] == v[i] && !(best >= v[i]))
                        best = v[i];
                out[row] = best;
            } else {
                npy_intp count = 0;
                for (npy_intp i = 0; i < nw; ++i)
                    count += v[i] >= score_thresh;
                out[row] = (double)count;
            }
        }

        if (lse)
            Py_RETURN_NONE;
        if (is_pos)
            return Py_BuildValue("(OO)", (PyObject *)*res, (PyObject *)*res_strand);
        res.to_be_stolen();
        return (PyObject *)*res;

    } catch (const TGLException &e) {
        // an interrupt has set KeyboardInterrupt already
        if (!PyErr_Occurred())
            PyErr_SetString(PyExc_RuntimeError, e.msg());
        return nullptr;
    } catch (const std::exception &e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
}


/*
 * pm_pwm_score_roi(seqs, log_pssm, avg_log, neutral, neutral_policy, log_quarter, gaps,
 *                  scan_fwd, scan_rev, mode, score_thresh, starts, ends, extend,
 *                  spat_log, spat_bin, spat_min, spat_max)
 *
 * gseq_pwm with a region of interest, extension, gap characters or the "na" policy: each
 * sequence scored a window at a time, in double. A window's score adds its terms from the left
 * starting at 0; the log-sum-exp over the scores of a sequence adds them from the largest down,
 * each with log1p(exp()).
 *
 * seqs:            list of str, one byte a character
 * neutral, gaps:   256 bytes each (indexed by the upper-cased byte); gaps None when gap
 *                  characters are not skipped
 * neutral_policy:  0 the column mean, 1 log_quarter, 2 the sequence is NaN
 * starts, ends:    int64 arrays (1-based, inclusive) or None
 * extend:          the bases a window may run past the region
 * spat_log:        float64 array or None; spat_min, spat_max: 1-based or -1
 *
 * Returns (float64 array of results, int64 array of strands, for mode "pos").
 */
PyObject *pm_pwm_score_roi(PyObject *self, PyObject *args)
{
    PyObject *py_seqs, *py_log_pssm, *py_avg_log, *py_neutral, *py_gaps, *py_starts, *py_ends, *py_spat;
    int neutral_policy, scan_fwd, scan_rev;
    long long extend, spat_bin, spat_min, spat_max;
    double log_quarter, score_thresh;
    const char *mode_str;

    if (!PyArg_ParseTuple(args, "OOOOidOiisdOOLOLLL", &py_seqs, &py_log_pssm, &py_avg_log, &py_neutral, &neutral_policy,
                          &log_quarter, &py_gaps, &scan_fwd, &scan_rev, &mode_str, &score_thresh, &py_starts, &py_ends,
                          &extend, &py_spat, &spat_bin, &spat_min, &spat_max))
        return nullptr;

    try {
        if (!PyList_Check(py_seqs)) {
            PyErr_SetString(PyExc_TypeError, "seqs must be a list of strings");
            return nullptr;
        }
        const std::string mode(mode_str);
        const bool lse = mode == "lse", is_max = mode == "max", is_count = mode == "count", is_pos = mode == "pos";
        if (!lse && !is_max && !is_count && !is_pos) {
            PyErr_SetString(PyExc_ValueError, "Unknown mode");
            return nullptr;
        }

        PMPY lp_arr(PyArray_FROM_OTF(py_log_pssm, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY), true);
        PMPY avg_arr(PyArray_FROM_OTF(py_avg_log, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY), true);
        if (!lp_arr || !avg_arr)
            return nullptr;
        if (PyArray_NDIM((PyArrayObject *)*lp_arr) != 2 || PyArray_DIM((PyArrayObject *)*lp_arr, 1) != 4 ||
            PyArray_SIZE((PyArrayObject *)*avg_arr) != PyArray_DIM((PyArrayObject *)*lp_arr, 0)) {
            PyErr_SetString(PyExc_ValueError, "log_pssm must be (w, 4) and avg_log (w,)");
            return nullptr;
        }
        const int64_t w = PyArray_DIM((PyArrayObject *)*lp_arr, 0);
        const double *lp = (const double *)PyArray_DATA((PyArrayObject *)*lp_arr);
        const double *avg = (const double *)PyArray_DATA((PyArrayObject *)*avg_arr);

        const Py_ssize_t n = PyList_GET_SIZE(py_seqs);
        char *neutral, *gaps = nullptr;
        Py_ssize_t blen;
        if (PyBytes_AsStringAndSize(py_neutral, &neutral, &blen) < 0)
            return nullptr;
        if (blen != 256 || (py_gaps != Py_None && (PyBytes_AsStringAndSize(py_gaps, &gaps, &blen) < 0 || blen != 256))) {
            if (!PyErr_Occurred())
                PyErr_SetString(PyExc_ValueError, "neutral and gaps must hold 256 bytes");
            return nullptr;
        }

        PMPY starts_arr, ends_arr, spat_arr;
        const int64_t *starts = nullptr, *ends = nullptr;
        for (int k = 0; k < 2; ++k) {
            PyObject *obj = k ? py_ends : py_starts;
            if (obj == Py_None)
                continue;
            PMPY &holder = k ? ends_arr : starts_arr;
            holder.assign(PyArray_FROM_OTF(obj, NPY_INT64, NPY_ARRAY_IN_ARRAY), true);
            if (!holder)
                return nullptr;
            if (PyArray_SIZE((PyArrayObject *)*holder) != n) {
                PyErr_SetString(PyExc_ValueError, "starts and ends must have an entry a sequence");
                return nullptr;
            }
            (k ? ends : starts) = (const int64_t *)PyArray_DATA((PyArrayObject *)*holder);
        }
        const double *spat = nullptr;
        int64_t n_spat = 0;
        if (py_spat != Py_None) {
            spat_arr.assign(PyArray_FROM_OTF(py_spat, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY), true);
            if (!spat_arr)
                return nullptr;
            n_spat = PyArray_SIZE((PyArrayObject *)*spat_arr);
            spat = n_spat ? (const double *)PyArray_DATA((PyArrayObject *)*spat_arr) : nullptr;
            if (spat && spat_bin < 1) {
                PyErr_SetString(PyExc_ValueError, "spat_bin must be positive");
                return nullptr;
            }
        }

        npy_intp dims = n;
        PMPY res(PyArray_SimpleNew(1, &dims, NPY_DOUBLE), true);
        PMPY res_strand(PyArray_ZEROS(1, &dims, NPY_INT64, 0), true);
        if (!res || !res_strand)
            return nullptr;
        double *out = (double *)PyArray_DATA((PyArrayObject *)*res);
        int64_t *out_strand = (int64_t *)PyArray_DATA((PyArrayObject *)*res_strand);

        int8_t code[256];
        memset(code, -1, sizeof(code));
        code['A'] = 0;
        code['C'] = 1;
        code['G'] = 2;
        code['T'] = 3;

        const double ninf = -std::numeric_limits<double>::infinity();
        const double nan = std::numeric_limits<double>::quiet_NaN();
        std::vector<unsigned char> up, comp;
        std::vector<int64_t> phys;
        std::vector<double> all;

        // the score of the window at win on a strand: NaN ends the sequence ("na" policy), wherever in
        // the window the neutral character is
        auto score_window = [&](const unsigned char *win, bool reverse) -> double {
            double score = 0.;
            bool unscorable = false;
            for (int64_t j = 0; j < w; ++j) {
                const unsigned char b = win[j];
                const int64_t col = reverse ? w - 1 - j : j;
                if (neutral[b]) {
                    if (neutral_policy == 0)
                        score += avg[col];
                    else if (neutral_policy == 1)
                        score += log_quarter;
                    else
                        return nan;
                } else {
                    const int c = code[b];
                    if (c < 0) {
                        if (neutral_policy != 2)
                            return ninf;
                        unscorable = true;
                    } else
                        score += lp[col * 4 + (reverse ? 3 - c : c)];
                }
            }
            return unscorable ? ninf : score;
        };

        for (Py_ssize_t i = 0; i < n; ++i) {
            if ((i & 0xFF) == 0)
                check_interrupt();
            PyObject *py_seq = PyList_GET_ITEM(py_seqs, i);
            if (!PyUnicode_Check(py_seq)) {
                PyErr_SetString(PyExc_TypeError, "seqs must be a list of strings");
                return nullptr;
            }
            Py_ssize_t len = 0;
            const unsigned char *raw = (const unsigned char *)py_seq_bytes(py_seq, &len);
            if (!raw)
                return nullptr;
            const int64_t L = len;
            out[i] = nan;

            const int64_t roi_start = std::max<int64_t>(1, starts ? starts[i] : 1);
            const int64_t roi_end = std::min<int64_t>(L, ends ? ends[i] : L);
            if (roi_start > roi_end || w > L)
                continue;

            up.resize(L);
            for (int64_t j = 0; j < L; ++j)
                up[j] = raw[j] >= 'a' && raw[j] <= 'z' ? raw[j] - 32 : raw[j];

            // the last base a window may cover: extend bases (not gaps) past the region
            int64_t end_lim = roi_end - 1;
            if (gaps) {
                for (int64_t left = extend; left > 0 && end_lim < L - 1;)
                    if (!gaps[up[++end_lim]])
                        --left;
            } else
                end_lim = std::min(L - 1, end_lim + (int64_t)extend);
            int64_t start_min = roi_start - 1, start_max = end_lim - w + 1, bin_origin = roi_start;
            if (spat_min >= 0) {
                start_min = std::max<int64_t>(start_min, roi_start + spat_min - 2);
                bin_origin = roi_start + spat_min - 1;
            }
            if (spat_max >= 0)
                start_max = std::min<int64_t>(start_max, roi_start + spat_max - 1 - w);
            if (start_max < start_min)
                continue;

            // with gaps: the sequence without them, and where each of its bases is
            const unsigned char *bases = up.data();
            int64_t first = start_min, last = start_max;      // window starts, in bases
            if (gaps) {
                comp.clear();
                phys.clear();
                for (int64_t j = 0; j < L; ++j) {
                    if (!gaps[up[j]]) {
                        comp.push_back(up[j]);
                        phys.push_back(j);
                    }
                }
                bases = comp.data();
                first = 0;
                last = (int64_t)comp.size() - w;
            }

            all.clear();
            double best = ninf;
            int64_t best_pos = -1, count = 0;
            int best_strand = 0;
            bool has_valid = false, na_seq = false;

            for (int64_t at = first; at <= last && !na_seq; ++at) {
                int64_t pos = at;
                if (gaps) {
                    pos = phys[at];
                    if (pos < start_min)
                        continue;
                    if (pos > start_max)
                        break;
                    if (phys[at + w - 1] > start_max + w - 1)
                        continue;
                }
                double spat_log = 0.;
                if (spat) {
                    const int64_t offset = pos + 1 - bin_origin;
                    int64_t sb = offset >= 0 ? offset / spat_bin : -((-offset + spat_bin - 1) / spat_bin);
                    sb = sb < 0 ? 0 : sb >= n_spat ? n_spat - 1 : sb;
                    spat_log = spat[sb];
                }

                double sc[2];
                int dir[2], m = 0;
                for (int rev = 0; rev < 2; ++rev) {
                    if (rev ? !scan_rev : !scan_fwd)
                        continue;
                    double v = score_window(bases + at, rev);
                    if (v != v) {
                        na_seq = true;
                        break;
                    }
                    if (spat && v > ninf)
                        v += spat_log;
                    sc[m] = v;
                    dir[m++] = rev ? -1 : 1;
                }
                if (na_seq || !m)
                    continue;
                has_valid = true;

                if (lse) {
                    for (int k = 0; k < m; ++k)
                        all.push_back(sc[k]);
                } else if (is_pos) {
                    for (int k = 0; k < m; ++k) {
                        if (sc[k] > best) {
                            best = sc[k];
                            best_pos = pos + 1;
                            best_strand = dir[k];
                        }
                    }
                } else {
                    const double u = m == 1 ? sc[0] : numpy_logaddexp(sc[0], sc[1]);
                    if (is_max) {
                        if (u > best)
                            best = u;
                    } else if (u >= score_thresh)
                        ++count;
                }
            }

            if (na_seq || !has_valid)
                continue;
            if (lse) {
                all.erase(std::remove_if(all.begin(), all.end(), [](double v) { return !std::isfinite(v); }), all.end());
                if (all.empty())
                    out[i] = ninf;
                else {
                    std::sort(all.begin(), all.end(), std::greater<double>());
                    double v = all[0];
                    for (size_t k = 1; k < all.size(); ++k)
                        v = v > all[k] ? v + log1p(exp(all[k] - v)) : all[k] + log1p(exp(v - all[k]));
                    out[i] = v;
                }
            } else if (is_max)
                out[i] = best;
            else if (is_pos) {
                if (best_pos >= 0) {
                    out[i] = (double)best_pos;
                    out_strand[i] = best_strand;
                }
            } else
                out[i] = (double)count;
        }

        return Py_BuildValue("(OO)", (PyObject *)*res, (PyObject *)*res_strand);

    } catch (const TGLException &e) {
        // an interrupt has set KeyboardInterrupt already
        if (!PyErr_Occurred())
            PyErr_SetString(PyExc_RuntimeError, e.msg());
        return nullptr;
    } catch (const std::exception &e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
}


// ---------------------------------------------------------------------------
// Hit positions (gseq_pwm_hits, gintervals_pwm_hits)
// ---------------------------------------------------------------------------

#include "PwmFastScan.h"
#include "PMDb.h"
#include "GenomeSeqFetch.h"
#include <cstdlib>

void convert_py_intervals(PyObject *py_intervals, std::vector<GInterval> &intervals);

namespace {

// A window-skipping scanner over the float weights the PSSM adds, or none
// under MISHA_DISABLE_PWM_SKIP=1 (for differential testing).
void pwm_logp_table(const DnaPSSM &pssm, std::vector<float> &logp)
{
    const int w = pssm.size();
    logp.assign((size_t)w * 4, 0.f);
    for (int c = 0; c < w; ++c)
        for (int b = 0; b < 4; ++b)
            logp[(size_t)c * 4 + b] = pssm[c].get_log_prob_from_code(b);
}

bool pwm_skip_disabled()
{
    const char *env = std::getenv("MISHA_DISABLE_PWM_SKIP");
    return env && std::string(env) == "1";
}

PyObject *hits_dict(const std::vector<std::pair<const char *, std::vector<int64_t>>> &icols,
                    const std::vector<int> &strands, const std::vector<double> &scores)
{
    PMPY dict(PyDict_New(), true);
    const npy_intp n = (npy_intp)strands.size();
    for (const auto &col : icols) {
        PMPY arr(PyArray_SimpleNew(1, (npy_intp *)&n, NPY_INT64), true);
        if (!arr) verror("Failed to allocate result array");
        if (n) std::memcpy(PyArray_DATA((PyArrayObject *)*arr), col.second.data(), n * sizeof(int64_t));
        PyDict_SetItemString(dict, col.first, arr);
    }
    PMPY rstrand(PyArray_SimpleNew(1, (npy_intp *)&n, NPY_INT32), true);
    PMPY rscore(PyArray_SimpleNew(1, (npy_intp *)&n, NPY_DOUBLE), true);
    if (!rstrand || !rscore) verror("Failed to allocate result array");
    if (n) {
        std::memcpy(PyArray_DATA((PyArrayObject *)*rstrand), strands.data(), n * sizeof(int));
        std::memcpy(PyArray_DATA((PyArrayObject *)*rscore), scores.data(), n * sizeof(double));
    }
    PyDict_SetItemString(dict, "strand", rstrand);
    PyDict_SetItemString(dict, "score", rscore);
    dict.to_be_stolen();
    return (PyObject *)dict;
}

} // anonymous namespace

/*
 * pm_pwm_seq_hits(seqs, pssm, prior, bidirect, strand, score_thresh, lo, hi)
 *
 * seqs:   list of str
 * lo, hi: lists of int, per sequence: the 0-based first and last window start
 *         (hi < lo for none)
 *
 * The windows R misha's gseq.pwm(mode = "count") counts (pwm_fast_scan::seq_hits()).
 * Returns a dict of numpy arrays: seq_idx (0-based), start (0-based), strand, score.
 */
PyObject *pm_pwm_seq_hits(PyObject *self, PyObject *args)
{
    PyObject *py_seqs = nullptr, *py_pssm = nullptr, *py_lo = nullptr, *py_hi = nullptr;
    double prior = 0.01, score_thresh = 0.0;
    int bidirect = 1, strand = 1;

    if (!PyArg_ParseTuple(args, "OOdiidOO", &py_seqs, &py_pssm, &prior, &bidirect, &strand,
                          &score_thresh, &py_lo, &py_hi))
        return nullptr;

    try {
        if (!PyList_Check(py_seqs) || !PyList_Check(py_lo) || !PyList_Check(py_hi) ||
            PyList_Size(py_lo) != PyList_Size(py_seqs) || PyList_Size(py_hi) != PyList_Size(py_seqs)) {
            PyErr_SetString(PyExc_TypeError, "seqs, lo and hi must be lists of the same length");
            return nullptr;
        }
        DnaPSSM pssm;
        if (!parse_pssm_strings(py_pssm, pssm, prior)) {
            PyErr_SetString(PyExc_ValueError, "pssm must be a numeric array with shape Lx4 or 4xL");
            return nullptr;
        }
        const int w = pssm.size();
        std::vector<float> logp;
        pwm_logp_table(pssm, logp);
        pwm_fast_scan::BoundScanner bound;
        if (!pwm_skip_disabled())
            bound.init(logp.data(), w);

        std::vector<int64_t> idx, starts;
        std::vector<int> strands;
        std::vector<double> scores;
        std::vector<pwm_fast_scan::SeqHit> hits;
        const Py_ssize_t n_seqs = PyList_Size(py_seqs);
        for (Py_ssize_t i = 0; i < n_seqs; ++i) {
            PyObject *py_seq = PyList_GetItem(py_seqs, i);
            if (!py_seq || !PyUnicode_Check(py_seq))
                continue;
            Py_ssize_t len = 0;
            const char *seq = py_seq_bytes(py_seq, &len);
            if (!seq)
                return nullptr;
            const long long lo = PyLong_AsLongLong(PyList_GetItem(py_lo, i));
            const long long hi = PyLong_AsLongLong(PyList_GetItem(py_hi, i));
            if (PyErr_Occurred())
                return nullptr;
            hits.clear();
            pwm_fast_scan::seq_hits(&bound, logp.data(), w, seq, (size_t)len, lo, hi,
                                    bidirect != 0, strand, score_thresh, hits);
            for (const pwm_fast_scan::SeqHit &h : hits) {
                idx.push_back(i);
                starts.push_back(h.start);
                strands.push_back(h.strand);
                scores.push_back(h.score);
            }
        }
        return hits_dict({{"seq_idx", idx}, {"start", starts}}, strands, scores);
    } catch (const TGLException &e) {
        PyErr_SetString(PyExc_RuntimeError, e.msg());
        return nullptr;
    } catch (const std::exception &e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
}

/*
 * pm_gintervals_pwm_hits(intervals, pssm, prior, bidirect, strand, score_thresh, extend)
 *
 * intervals: as _df2pymisha gives them
 *
 * The windows a pwm.count virtual track with the same parameters counts over
 * each interval (PWMScorer::collect_hits()). Returns a dict of numpy arrays:
 * interval_idx (0-based row), start, end (genomic), strand, score.
 */
PyObject *pm_gintervals_pwm_hits(PyObject *self, PyObject *args)
{
    PyObject *py_intervals = nullptr, *py_pssm = nullptr;
    double prior = 0.01, score_thresh = 0.0;
    int bidirect = 1, strand = 1, extend = 1;

    if (!PyArg_ParseTuple(args, "OOdiidi", &py_intervals, &py_pssm, &prior, &bidirect, &strand,
                          &score_thresh, &extend))
        return nullptr;

    try {
        PyMisha pymisha(true);

        DnaPSSM pssm;
        if (!parse_pssm_strings(py_pssm, pssm, prior))
            verror("pssm must be a numeric array with shape Lx4 or 4xL");
        // as the pwm virtual tracks build their scorer (PMTrackExpressionVars)
        pssm.set_bidirect(bidirect != 0);
        const char scorer_strand = bidirect ? 0 : (char)strand;

        std::vector<GInterval> intervals;
        convert_py_intervals(py_intervals, intervals);

        GenomeSeqFetch seqfetch;
        seqfetch.set_seqdir(g_pmdb->groot() + "/seq");
        const GenomeChromKey &chromkey = g_pmdb->chromkey();

        PWMScorer scorer(pssm, &seqfetch, extend != 0, PWMScorer::MOTIF_COUNT, scorer_strand,
                         std::vector<float>(), 1, (float)score_thresh);

        // in genomic order, so the sequence is read sequentially
        std::vector<size_t> order(intervals.size());
        for (size_t i = 0; i < order.size(); ++i)
            order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            const GInterval &x = intervals[a], &y = intervals[b];
            return x.chromid != y.chromid ? x.chromid < y.chromid : x.start < y.start;
        });

        g_pymisha->set_record_bytes("gintervals_pwm_hits", 182, "hits");     // measured at 8M to 24M
        std::vector<int64_t> ids, starts, ends;
        std::vector<int> strands;
        std::vector<double> scores;
        std::vector<PWMScorer::Hit> hits;
        for (size_t k : order) {
            check_interrupt();
            GInterval interval = intervals[k];
            interval.strand = 0;   // a strand column is ignored, as by the virtual tracks
            hits.clear();
            scorer.collect_hits(interval, chromkey, hits);
            for (const PWMScorer::Hit &h : hits) {
                ids.push_back((int64_t)k);
                starts.push_back(h.start);
                ends.push_back(h.end);
                strands.push_back(h.strand);
                scores.push_back(h.score);
            }
            g_pymisha->verify_memory(ids.size());
        }
        return hits_dict({{"interval_idx", ids}, {"start", starts}, {"end", ends}}, strands, scores);
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return nullptr;
    } catch (const std::bad_alloc &e) {
        PyMisha::handle_error("Out of memory");
        return nullptr;
    }
}
