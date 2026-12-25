/*
 * PMTrackExpressionVars.h
 *
 * Manages track variables in expressions for pymisha
 * Creates and populates NumPy arrays for track values during iteration
 */

#ifndef PMTRACKEXPRESSIONVARS_H_
#define PMTRACKEXPRESSIONVARS_H_

#include <string>
#include <vector>
#include <unordered_map>
#include <memory>

#include "pymisha.h"
#include "PMDb.h"
#include "GInterval.h"
#include "GenomeTrack.h"
#include "GenomeTrackFixedBin.h"
#include "GenomeTrackSparse.h"
#include "GenomeTrackArray.h"
#include "GenomeSeqScorer.h"
#include "PMIntervalsVtrack.h"
#include "Filter.h"
#include "PMSeqEdited.h"

class PMTrackExpressionVars {
public:
    struct TrackVar {
        std::string name;           // Track name (e.g., "test.fixedbin")
        std::string var_name;       // Python variable name (e.g., "test_fixedbin")
        std::string track_path;     // Full path to track directory
        PMPY py_var;                // NumPy array for values
        std::vector<double> cpp_values; // Storage for values when Python is not used
        double *values;             // Raw pointer to array data
        std::unique_ptr<GenomeTrack> track;  // Track reader
        GenomeTrack::Type track_type;        // Track type
        int64_t bin_size;           // Bin size (for fixed bin tracks)
        int64_t last_bin{-1};       // Last bin read (for sequential seek skip)
        int cur_chromid;            // Currently loaded chromosome
        bool cur_chromid_valid;     // Whether current chromosome data is valid
    };

    // Virtual track variable — evaluated inline during scanning
    struct VTrackVar {
        std::string name;           // original vtrack name
        std::string var_name;       // Python-safe variable name

        // Value buffer (same pattern as TrackVar)
        PMPY py_var;                // Python array ref
        std::vector<double> cpp_values;
        double *values{nullptr};    // pointer into array data

        // Borrowed reference to the Python spec dict (kept alive by caller)
        PyObject *py_spec{nullptr};

        // Iterator shift modifiers
        int64_t sshift{0};
        int64_t eshift{0};

        // Scorer (for sequence-based vtracks) — polymorphic
        std::unique_ptr<GenomeSeqScorer> scorer;

        // The sequence reader: its own for a vtrack with edits, m_plain_seqfetch for the others
        std::shared_ptr<GenomeSeqFetch> seqfetch;
        int scorer_chromid{-1};     // chrom of the last scored interval

        // For value-based vtracks with a physical track source
        std::string src_track_name;
        std::string src_track_path;
        GenomeTrack::Type src_track_type{GenomeTrack::NUM_TYPES};
        std::unique_ptr<GenomeTrack> src_track;
        std::string func;
        double param{0.0};  // function-specific parameter (quantile, distance)
        int src_cur_chromid{-1};
        bool src_cur_chromid_valid{false};

        // Vtrack-instance dedup: when several dense (FIXED_BIN) vtracks share the
        // same source track + sshift/eshift, only the first ("primary") owns a
        // reader (with the union of all their funcs registered) and does the
        // read_interval; "followers" set this to the primary's index and just
        // extract their own last_<func>() from the primary's reader.
        // -1 = primary or standalone. Relies on set_vars evaluating vvars in
        // registration order (primary before its followers) per interval.
        int shared_primary_idx{-1};

        // A sum or avg of a dense source with no filter: read a run of intervals at a time by
        // set_vtrack_vars_bulk()
        enum BulkFunc { BULK_NONE, BULK_SUM, BULK_AVG };
        BulkFunc bulk_func{BULK_NONE};

        // Sparse fast-reduce state
        const std::vector<GInterval> *sp_intervals_ptr{nullptr};
        const std::vector<float> *sp_vals_ptr{nullptr};
        size_t sp_scan_idx{0};
        int64_t sp_last_start{0};
        bool sp_scan_ready{false};

        // A DataFrame source (interval or value-based functions), read once
        std::unique_ptr<PMIntervalsVtrack> intervals_src;

        // The mask of gvtrack_filter (nullptr: none), and the unmasked parts of the interval
        // being evaluated
        std::shared_ptr<const Genome1DFilter> filter;
        std::vector<GInterval> parts;
    };

    PMTrackExpressionVars();
    ~PMTrackExpressionVars();

    // Parse expressions to find track names and prepare variable mappings
    // py_vtracks: optional Python dict mapping vtrack_name -> spec dict
    void parse_exprs(const std::vector<std::string> &track_exprs,
                     std::vector<std::string> &exprs4compile,
                     PyObject *py_vtracks = nullptr);

    // Define Python variables in the local dictionary
    void define_py_vars(unsigned size, PMPY &ldict, bool use_python);

    // Set variable values for current batch of intervals
    void set_vars(const GInterval &interval, unsigned idx);

    // Whether the expressions hold only dense tracks named as they are and virtual tracks that are a
    // sum or avg of a dense track with no filter (with any iterator shifts), which set_vars_bins()
    // and set_vars_intervals() can set
    bool dense_tracks_only() const;

    // Apply an array track's column slice + reduction from the vtrack spec
    // (gvtrack.array.slice). No-op when the spec carries no slice keys, leaving
    // the default avg-over-all-columns reduction. (Also used by pm_vtrack_compute.)
    static void configure_array_slice(GenomeTrackArray &track, PyObject *spec);

    // For dense_tracks_only() variables (the scanner's dense bulk read): sets slots idx, idx + 1, ...
    // of every variable as set_vars() sets them for intervals[0], intervals[1], ... (num_bins of
    // them), the intervals of bins first_bin, first_bin + 1, ... of a fixed-bin iterator of bin size
    // bin_size, clipped to one scope interval: the mean of the track's bins each interval overlaps,
    // the value of the one bin it lies in when the track's bin size is the iterator's.
    void set_vars_bins(const GInterval *intervals, int64_t first_bin, unsigned num_bins, int64_t bin_size,
                       unsigned idx);

    // For dense_tracks_only() variables: sets slots 0, ..., num_intervals - 1 of every variable as
    // set_vars() sets them for intervals[0], ..., intervals[num_intervals - 1], any 1D intervals. What
    // the intervals of each chromosome read is asked for ahead first (read_ahead).
    void set_vars_intervals(const GInterval *intervals, unsigned num_intervals);

    // For dense_tracks_only() variables: asks the kernel to read ahead what the dense tracks and the
    // sources of the virtual tracks will read for these intervals, all of one chromosome, before any
    // of it is read (ReadAhead.h), opening that chromosome as set_vars_bins() and
    // set_vars_intervals() open it; budget is lowered by the bytes asked for. Nothing when the
    // read-ahead is off.
    void read_ahead(const GInterval *intervals, unsigned num_intervals, uint64_t &budget);

    // Get number of track variables
    unsigned get_num_track_vars() const { return m_track_vars.size(); }

    // Get number of vtrack variables
    unsigned get_num_vtrack_vars() const { return m_vtrack_vars.size(); }

    // The Python variable names of the tracks and virtual tracks (after parse_exprs())
    std::vector<std::string> var_names() const
    {
        std::vector<std::string> names;
        names.reserve(m_track_vars.size() + m_vtrack_vars.size());
        for (const auto &v : m_track_vars)
            names.push_back(v.var_name);
        for (const auto &v : m_vtrack_vars)
            names.push_back(v.var_name);
        return names;
    }

    // Get track name for a variable
    const std::string &get_track_name(unsigned ivar) const {
        return m_track_vars[ivar].name;
    }

    // Get track for a variable
    GenomeTrack *get_track(unsigned ivar) const {
        return m_track_vars[ivar].track.get();
    }

    // Look up a variable by name (checks both track vars and vtrack vars)
    const TrackVar *var(const char *name) const;

    // Look up a vtrack variable by name
    const VTrackVar *vtrack_var(const char *name) const;

    // The values of the track or virtual track variable named var_name in the expressions compiled
    // for Python (after define_py_vars()), nullptr if there is none
    const double *values_of(const std::string &var_name) const;

    // Get the bin size used by tracks (0 if not uniform)
    int64_t get_bin_size() const { return m_bin_size; }

    // Whether the expressions hold dense tracks of different bin sizes (read only through an
    // explicit iterator)
    bool has_mixed_bin_sizes() const { return m_mixed_bin_sizes; }

    // Get common track type (NUM_TYPES if none or mixed)
    GenomeTrack::Type get_common_track_type() const { return m_common_track_type; }

    // Whether a common track type was detected
    bool has_common_track_type() const { return m_common_track_type_valid; }

    // Whether the expression mixes 1D scalar formats (dense + sparse). R allows
    // this only with an explicit iterator; implicit iterator inference must
    // refuse it.
    bool has_mixed_track_types() const { return m_mixed_track_types; }
    // a pwm / potts / kmer / masked vtrack (it reads sequence, has no bins)
    bool has_sequence_vtracks() const {
        for (const auto &v : m_vtrack_vars)
            if (v.scorer)
                return true;
        return false;
    }
    // a vtrack that scores a motif along the sequence (pwm, pwm edit distance, potts): work that
    // grows with bp, not with iterator bins
    bool has_motif_vars() const {
        for (const auto &v : m_vtrack_vars)
            if (v.scorer && (v.func.rfind("pwm", 0) == 0 || v.func.rfind("potts", 0) == 0))
                return true;
        return false;
    }

    // Track path for the first track variable (for iterator selection)
    const std::string &first_track_path() const { return m_track_vars.front().track_path; }

    // The bytes the scan of a chromosome holds of the sparse and the array tracks of the expressions,
    // whose intervals are read into memory a chromosome at a time; about, from the size of the files.
    // iterates: an intervals iterator of the first of them is used, which reads its own copy.
    uint64_t track_memory(int chromid, bool iterates) const;

    // Pad tail slots with NaN to prevent stale data in partial batches
    void pad_tail_with_nan(unsigned start_idx, unsigned end_idx);

    // The row of the scope (0-based) of the interval that set_vars() is given next: a sequence
    // vtrack with edits by iterator row reads that row's edits.
    void set_edit_row(int64_t row) { m_edit_row = row; }

    // Per sequence vtrack, (lo, hi) such that a bin [s, e) reads [s + lo, e + hi):
    // its iterator shifts plus the scorer's read_extension(). Used by gextract_variants.
    std::vector<std::pair<int64_t, int64_t>> seq_read_offsets() const;

private:
    std::vector<TrackVar> m_track_vars;
    std::vector<VTrackVar> m_vtrack_vars;
    std::unordered_map<std::string, size_t> m_var_map;  // track_name -> index in m_track_vars
    std::unordered_map<std::string, size_t> m_vtrack_var_map;  // vtrack_name -> index in m_vtrack_vars
    std::unordered_map<std::string, size_t> m_value_vtrack_groups;  // dense (src+sshift+eshift) -> primary vvar index
    std::unordered_map<std::string, std::string> m_varname_to_track;  // var_name -> track_name (for collision detection)
    int64_t m_bin_size;  // Uniform bin size (0 if mixed)
    bool m_mixed_bin_sizes{false};  // dense tracks of different bin sizes
    GenomeTrack::Type m_common_track_type{GenomeTrack::NUM_TYPES};
    bool m_common_track_type_valid{false};
    bool m_mixed_track_types{false};  // dense + sparse mixed in one expression
    int64_t m_edit_row{-1};
    PMSharedRowEdits m_shared_row_edits;   // the row edits the sequence vtracks have in common
    std::shared_ptr<GenomeSeqFetch> m_plain_seqfetch;   // the reader of the sequence vtracks without edits
    // the masks of the filtered vtracks, by the object of the spec they were parsed from
    std::unordered_map<PyObject *, std::shared_ptr<const Genome1DFilter>> m_filters;

    // Bins read by set_vars_bins
    std::vector<float> m_bin_vals;

    // Open chromosome chromid of a dense track variable (cur_chromid_valid false if the track has
    // no file for it)
    void load_dense_chrom(TrackVar &var, int chromid);

    // Convert track name to valid Python variable name
    void name2var(const std::string &name, std::string &var_name) const;

    // Check if character position is a valid variable boundary
    bool is_var(const std::string &str, size_t start, size_t end) const {
        return (!start || !is_py_var_char(str[start - 1])) &&
               (end == str.size() || !is_py_var_char(str[end]));
    }

    // Add a track variable
    TrackVar &add_track_var(const std::string &track_name);

    // Add a virtual track variable from spec dict
    VTrackVar &add_vtrack_var(const std::string &vtrack_name, PyObject *spec);

    // Build scorer for sequence-based vtrack
    void build_vtrack_scorer(VTrackVar &vvar, PyObject *spec);

    // Set up value-based vtrack from physical track source
    void setup_value_based_vtrack(VTrackVar &vvar, PyObject *spec, const std::string &func);


    // Sets slots idx, idx + 1, ... of every virtual track variable (all of them sums or avgs of dense
    // tracks, see dense_tracks_only()) as set_vars() sets them for intervals[0], intervals[1], ...
    // (num_intervals of them, all of one chromosome)
    void set_vtrack_vars_bulk(const GInterval *intervals, unsigned num_intervals, unsigned idx);

    // Evaluate a value-based vtrack for a single interval
    double eval_value_based_vtrack(VTrackVar &vvar, const GInterval &interval);

    // Open chromosome chromid of a value-based vtrack's source; false if the source has no data
    // for it
    bool load_src_chrom(VTrackVar &vvar, int chromid);

    // A filtered vtrack over interval (after the shifts), from its unmasked parts vvar.parts
    double eval_filtered_vtrack(VTrackVar &vvar, const GInterval &interval);
    double eval_filtered_track(VTrackVar &vvar, const GInterval &interval);
    double eval_filtered_seq(VTrackVar &vvar, const GInterval &interval);

    // Register the reducers a filtered value-based func reads from each part
    void register_filtered_funcs(GenomeTrack1D *t, const std::string &func, GenomeTrack::Type type);

    // Register the reducer(s) a value-based func needs on a 1D reader.
    static void register_value_funcs(GenomeTrack1D *t, const std::string &func,
                                     GenomeTrack::Type type);

    // Extract a dense reader's already-computed last_<func>() value (used by a
    // dedup follower, whose primary already did the read for this interval).
    static double extract_dense_last(GenomeTrack1D *t, const std::string &func,
                                     int64_t eval_start, double param);

    // Apply shift to interval, clamping to chromosome bounds
    static bool apply_shift(const GInterval &in, int64_t sshift, int64_t eshift,
                            const GenomeChromKey &chromkey, GInterval &out);
};

#endif /* PMTRACKEXPRESSIONVARS_H_ */
