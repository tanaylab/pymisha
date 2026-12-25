/*
 * PMTrackExpressionScanner.h
 *
 * Track expression scanner for pymisha with batched NumPy evaluation
 */

#ifndef PMTRACKEXPRESSIONSCANNER_H_
#define PMTRACKEXPRESSIONSCANNER_H_

#include <vector>
#include <string>
#include <memory>
#include <cmath>
#include <unordered_map>

#include "pymisha.h"
#include "PMTrackExpressionIterator.h"
#include "PMTrackExpressionVars.h"
#include "GInterval.h"

class PMTrackExprScanner {
public:
    enum ValType { REAL_T, LOGICAL_T };

    PMTrackExprScanner();
    ~PMTrackExprScanner();

    // Begin scanning with given expressions and intervals: prepare() and start()
    // py_vtracks: optional Python dict mapping vtrack_name -> spec dict
    bool begin(const std::vector<std::string> &exprs, ValType valtype,
               const std::vector<GInterval> &intervals, int64_t iterator_policy,
               PyObject *py_vtracks = nullptr);

    // Parses the expressions, compiles those that Python evaluates and allocates the buffers:
    // everything that calls into Python but evaluating an expression. A multitasking parent calls
    // it before it forks, and each kid then calls start() on its part of the scope.
    void prepare(const std::vector<std::string> &exprs, ValType valtype, int64_t iterator_policy,
                 PyObject *py_vtracks = nullptr);

    // Starts the scan over intervals (after prepare()). In a kid (kid_can_scan()) it does not call
    // into Python.
    bool start(const std::vector<GInterval> &intervals);

    // Whether a forked kid can run the scan, which it does without calling into Python: the
    // expressions are names of tracks and virtual tracks, or ones it evaluates in C++ (CppExpr in
    // PMTrackExpressionScanner.cpp)
    bool kid_can_scan() const { return m_kid_can_scan; }

    // Why not (when !kid_can_scan()), for the user: the expression Python evaluates
    const std::string &python_scan_reason() const { return m_python_scan_reason; }

    // The bin size of a fixed-bin iterator, 0 for any other (after prepare())
    int64_t fixed_bin_size() const { return m_fixed_bin_size; }

    // The rows in the caller's scope (0-based) of the intervals that start() is given next, when
    // they are a part of it (a kid's share); nullptr when they are the scope. A sequence vtrack
    // with edits by iterator row reads the edits of the scope row of each interval.
    void set_scope_rows(const std::vector<uint64_t> *rows) { m_scope_rows = rows; }

    // Whether an expression sees the variables of the user's calling frame (gcor's do not, as in
    // R misha). Call before prepare().
    void set_caller_names(bool on) { m_caller_names = on; }

    // Whether a name of an expression that the scan does not define (not a track, a virtual track
    // or a variable the expression sees) refuses it, as it does by default. Off only for a scan
    // that is prepared and never evaluated (pm_implicit_iterator), whose expressions the caller
    // evaluates with the variables it chooses. The rest of the validation is done in any case.
    // Call before prepare().
    void set_check_names(bool on) { m_check_names = on; }

    // Advance to next value. Inside an evaluated batch a step only moves the index on (inline, as
    // misha 5.17.0); at its end next_batch() evaluates the next one, and checks for an interrupt
    // (check_interrupt()): a loop over the values of a scan need not check it per value.
    bool next() {
        if (!m_isend && m_eval_buf_idx + 1 < m_eval_buf_size) {
            ++m_eval_buf_idx;
            return true;
        }
        return next_batch();
    }

    // Check if scanning is complete
    bool isend() const { return m_isend; }

    // Get the result of last evaluation as double
    double vdouble(int expr_idx = 0) const {
        return m_eval_doubles[expr_idx][m_eval_buf_idx];
    }

    // Get the result of last evaluation as boolean (LOGICAL_T, gscreen's, whose expression must
    // produce booleans: anything else is an error, as in R misha)
    bool vbool(int expr_idx = 0) const {
        return m_eval_bools[expr_idx][m_eval_buf_idx];
    }

    // The evaluated rows from the current one to the end of the batch, for a caller that copies
    // them a batch at a time: batch_size() rows, each expression's values (as vdouble() gives
    // them), the intervals and their interval ids (as last_interval_id() gives them). skip_batch()
    // steps past them as batch_size() calls of next() would.
    unsigned batch_size() const { return m_eval_buf_size - m_eval_buf_idx; }
    const double *batch_doubles(int expr_idx) const { return m_eval_doubles[expr_idx] + m_eval_buf_idx; }
    const GInterval *batch_intervals() const { return &m_expr_itr_intervals[m_eval_buf_idx]; }
    const uint64_t *batch_interval_ids() const { return &m_expr_itr_interval_ids[m_eval_buf_idx]; }
    bool skip_batch() {
        m_eval_buf_idx = m_eval_buf_size - 1;
        return next_batch();
    }

    // Get current interval
    const GInterval &last_interval() const {
        return m_expr_itr_intervals[m_eval_buf_idx];
    }

    // Get original interval ID (1-based) for current position
    uint64_t last_interval_id() const {
        return m_expr_itr_interval_ids[m_eval_buf_idx];
    }

    // Get iterator
    PMTrackExpressionIterator *get_iterator() const { return m_itr.get(); }

    // Get track expressions
    const std::vector<std::string> &get_track_exprs() const { return m_track_exprs; }

    // Get expression variables
    const PMTrackExpressionVars &get_expr_vars() const { return m_expr_vars; }

    // The iterator an implicit policy (0) creates, after check(): its bin size (> 0), 0 for the
    // intervals of track_path (Sparse or Array), or -1 for the scope intervals
    int64_t implicit_iterator(std::string &track_path);

    // Enable/disable progress reporting as text on stderr (a callback reports regardless)
    void report_progress(bool do_report) { m_do_report_progress = do_report; }
    void set_progress_callback(PyObject *cb);

private:
    std::vector<std::string> m_track_exprs;
    PMTrackExpressionVars m_expr_vars;
    const std::vector<uint64_t> *m_scope_rows{nullptr};
    std::unique_ptr<PMTrackExpressionIterator> m_itr;
    ValType m_valtype;

    // Local dictionary for Python evaluation
    PMPY m_py_ldict;
    // Global dictionary for Python evaluation: the names an expression has besides its tracks
    PMPY m_py_gdict;

    // Compiled expressions
    std::vector<PMPY> m_py_compiled_exprs;

    // Evaluation buffers (NumPy arrays)
    std::vector<PMPY> m_py_eval_bufs;
    std::vector<double *> m_eval_doubles;
    std::vector<bool *> m_eval_bools;

    // Pre-allocated persistent output arrays for eval results (avoids per-batch allocation)
    std::vector<PMPY> m_py_eval_out_double;   // persistent NPY_DOUBLE arrays
    std::vector<PMPY> m_py_eval_out_bool;     // persistent NPY_BOOL arrays

    // whether eval_next() fills the buffers with fill_bins_bulk() (see can_fill_bins_bulk())
    bool m_bulk_bins{false};
    // fill_bins_bulk(): the scope pieces of the buffer being filled, read ahead a chromosome at a time
    std::vector<GInterval> m_ahead;
    // whether eval_next() sets a batch's values after its intervals (see can_fill_intervals_bulk())
    bool m_bulk_intervals{false};

    // Iterator intervals buffer
    std::vector<GInterval> m_expr_itr_intervals;
    std::vector<uint64_t> m_expr_itr_interval_ids;  // 1-based original interval indices

    // CHROM, START, END arrays for Python
    PMPY m_py_chrom_array;
    PMPY m_py_start_array;
    PMPY m_py_end_array;
    PyObject **m_chrom_array;
    int64_t *m_start_array;
    int64_t *m_end_array;

    // Buffer management
    unsigned m_eval_buf_idx;
    unsigned m_eval_buf_limit;
    unsigned m_eval_buf_size;

    // Progress reporting
    bool m_do_report_progress;
    int m_last_progress_reported;
    size_t m_num_evals;
    int m_report_step;
    uint64_t m_last_report_clock;
    PMPY m_progress_cb;

    // State
    bool m_isend;
    bool m_use_python;

    // Per-chromosome CHROM string cache to avoid per-row PyUnicode_FromString
    std::unordered_map<int, PyObject*> m_chrom_str_cache;
    PyObject *m_empty_chrom_str{nullptr};

    // Lazy population flags: only fill CHROM/START/END when expressions reference them
    bool m_need_chrom{false};
    bool m_need_start{false};
    bool m_need_end{false};

    // Constants
    static const int INIT_REPORT_STEP;
    static const int REPORT_INTERVAL;
    static const int MIN_REPORT_INTERVAL;

    int64_t m_iterator_policy{0};
    int64_t m_fixed_bin_size{0};

    // The expressions as compiled for Python, and what is evaluated in C++ instead (see prepare())
    struct CppExpr;
    std::vector<std::string> m_exprs4compile;
    std::vector<std::unique_ptr<CppExpr>> m_cpp_exprs;
    std::vector<std::vector<double>> m_cpp_out;
    std::vector<std::vector<char>> m_cpp_out_bool;
    bool m_kid_can_scan{true};
    bool m_python_evals{false};     // whether Python evaluates an expression (one not of CppExpr's form)
    bool m_caller_names{true};
    bool m_check_names{true};
    std::string m_python_scan_reason;

    // Internal methods
    void check(const std::vector<std::string> &exprs, ValType valtype, PyObject *py_vtracks = nullptr);
    void compile_expr(const std::string &expr, const std::string &expr_eval, PMPY &code) const;
    void define_py_vars(unsigned eval_buf_limit);
    void prepopulate_chrom_cache(const std::vector<GInterval> &intervals);
    bool next_batch();
    bool eval_next();
    void fill_slot(unsigned idx, bool set_vars = true);
    void set_coord_arrays(unsigned idx, const GInterval &interval);
    bool can_fill_bins_bulk() const;
    bool can_fill_intervals_bulk() const;
    void fill_bins_bulk();
    void report_progress_impl();
    bool reports_text() const;
    void call_progress_callback(int progress, bool final);

    // Create expression iterator based on policy
    std::unique_ptr<PMTrackExpressionIterator> create_expr_iterator(
        const std::vector<GInterval> &intervals, int64_t iterator_policy);
};

#endif /* PMTRACKEXPRESSIONSCANNER_H_ */
