/*
 * GenomeTrackFixedBin.h
 *
 *  Created on: May 15, 2011
 *      Author: hoichman
 */

#ifndef GENOMETRACKFIXEDBIN_H_
#define GENOMETRACKFIXEDBIN_H_

#include <algorithm>
#include <cstdint>
#include <climits>
#include <cmath>
#include <limits>
#include <string>
#include <vector>
#include <deque>
#include <memory>
#include <utility>

#include "GenomeTrack1D.h"
#include "MmapFile.h"
#include "ReadAhead.h"
#include "utils/RunningLogSumExp.h"

// !!!!!!!!! IN CASE OF ERROR THIS CLASS THROWS TGLException  !!!!!!!!!!!!!!!!

class GenomeTrackFixedBin : public GenomeTrack1D {
public:
	GenomeTrackFixedBin() : GenomeTrack1D(FIXED_BIN), m_bin_size(0), m_num_samples(0), m_cur_coord(0), m_last_min_pos(numeric_limits<double>::quiet_NaN()) {}

	void read_interval(const GInterval &interval) override;
	double last_max_pos() const override;
	double last_min_pos() const override;

	void init_read(const char *filename, int chromid) { init_read(filename, "rb", chromid); }
	void init_write(const char *filename, unsigned bin_size, int chromid);

	void init_update(const char *filename, int chromid) { init_read(filename, "rb+", chromid); }

	// Pushes the stdio buffer out and reports the failure a plain write() cannot:
	// a dense track file finalised without this can be silently truncated on a
	// full disk. Ported from misha 5.11.22.
	void flush_writes()
	{
		if (m_bfile.opened() && m_bfile.flush())
			TGLError<GenomeTrackFixedBin>("Failed to write a dense track file %s: %s", m_bfile.file_name().c_str(), strerror(errno));
	}

	unsigned get_bin_size() const { return m_bin_size; }

	// Read every interval afresh, summing its bins in order, never by sliding the window of the
	// interval before (classify_fast_path_mode)
	void disable_sliding() { m_sliding_disabled = true; }

	bool item_at(int chromid, int64_t coord, int64_t &start, int64_t &end) override {
		if (!m_bin_size)
			return false;
		start = coord - coord % m_bin_size;
		end = start + m_bin_size;
		return true;
	}
	int64_t  get_num_samples() const { return m_num_samples; }

	void goto_bin(uint64_t bin);

	bool read_next_bin(float &val);
	// Bulk read multiple bins into buffer, returns number of bins actually read
	int64_t read_bins_bulk(int64_t start_bin, int64_t num_bins, std::vector<float> &vals);
	// The bins read_bins_bulk would read, in place in the mapping: returns them and sets bins_read, or
	// returns nullptr when the track is not mapped. A stored inf is left as it is (read_bins_bulk gives NaN).
	const float *mapped_bins(int64_t start_bin, int64_t num_bins, int64_t &bins_read);
	// read_interval() for a run of intervals of this chromosome, for a mapped reader whose registered
	// functions are SUM and/or AVG and nothing else (the sliding reducers): interval i is shifted by
	// sshift and eshift and clamped to [0, chrom_size) as a virtual track's iterator shifts are, then
	// read; sums[i] gets last_sum() and avgs[i] last_avg() (either may be nullptr), NaN with no read
	// when nothing is left of the interval. The values and the reader's state afterwards are those of
	// the same read_interval() calls. Returns false, with nothing done, for any other reader.
	bool read_intervals_sum_avg(const GInterval *intervals, unsigned num_intervals, int64_t sshift, int64_t eshift,
	                            int64_t chrom_size, double *sums, double *avgs);
	// Asks the kernel to read ahead the pages of the bins of these intervals of this chromosome,
	// shifted and clamped as read_intervals_sum_avg shifts and clamps them (ReadAhead.h); budget is
	// lowered by the bytes asked for. Nothing for a reader that is not mapped.
	void read_ahead(const GInterval *intervals, unsigned num_intervals, int64_t sshift, int64_t eshift,
	                int64_t chrom_size, uint64_t &budget);
	void write_next_bin(float val);
	void write_next_bins(const float *vals, uint64_t num_vals);

	// Drops the mapped files kept between reads (cached_mmap). Called where the tracks of the
	// database may have changed: a database loaded or reloaded, a track created, removed or
	// replaced.
	static void clear_mmap_cache();

	// The idle spell (no read of a kept mapping) after which the mappings are dropped, so that
	// an idle session does not hold the files of its tracks open; returns the previous one.
	static int64_t set_mmap_idle_ms(int64_t ms);
	// At module init: a fork holds the kept mappings' lock across, and the child starts with none.
	static void register_mmap_fork_handlers();
	// In a multitasking kid, which ends with the call: no thread to drop the mappings.
	static void no_mmap_dropper();
	// Test-only: the number of kept mappings, and a thread that holds their lock for ms
	static size_t num_kept_mmaps();
	static void hold_mmap_cache(int64_t ms);

protected:
	unsigned  m_bin_size;
	int64_t   m_num_samples;
	int64_t   m_cur_coord;
	double    m_last_min_pos;
	int64_t   m_base_offset{0};
	int64_t   m_cached_bin_idx{-1};
	float     m_cached_bin_val{numeric_limits<float>::quiet_NaN()};
	bool      m_cache_valid{false};

	// ---- incremental sliding-window reducer state (R misha mode-1 port) ----
	// A reader slides only when it registered a non-empty subset of these funcs
	// and nothing else (and no quantile). pymisha computes avg/sum/min/max
	// unconditionally, so callers must explicitly register their reducer to opt
	// into sliding; readers that register nothing keep the compute-everything
	// path unchanged. See classify_fast_path_mode().
	static constexpr uint32_t SLIDING_COMPATIBLE_MASK =
		(1u << AVG) | (1u << NEAREST) | (1u << SUM) |
		(1u << LSE) | (1u << EXISTS) | (1u << SIZE);

	int       m_fast_path_mode{0};   // 0=unclassified, 1=sliding reducers, 2=MIN and/or MAX alone, -1=generic
	bool      m_sliding_disabled{false};
	RunningLogSumExp m_running_lse;
	std::deque<float> m_lse_window_bins;   // raw window values incl. NaN placeholders
	int64_t   m_lse_prev_sbin{-1};
	int64_t   m_lse_prev_ebin{-1};
	double    m_sliding_sum{0.0};
	double    m_sliding_sum_comp{0.0};     // Kahan compensation
	int64_t   m_sliding_num_vs{0};         // count of non-NaN values in window
	bool      m_lse_sliding_valid{false};
	bool      m_running_lse_initialized{false};
	// The smallest and the largest exponent field of the values that entered the sliding sum since
	// it was last computed afresh, and whether every sum of them is exact (see slide_window)
	int       m_sum_lo_exp{INT_MAX};
	int       m_sum_hi_exp{INT_MIN};
	bool      m_sum_exact{false};

	// MIN and MAX alone, over a mapped track: the bins of the last window and, once a window continued
	// it, the values that can still become the minimum or the maximum of a later one, in bin order:
	// those that no later value is below, or above (window_extremes)
	struct Extremes {
		std::deque<std::pair<int64_t, float>> values;
		bool known{false};
	};
	int64_t   m_ext_sbin{0};
	int64_t   m_ext_ebin{0};               // m_ext_sbin: no window
	Extremes  m_ext_min;
	Extremes  m_ext_max;

	void classify_fast_path_mode();
	void window_extremes(int64_t sbin, int64_t num_bins, float &min_v, float &max_v);
	void read_interval_reducers_only(const GInterval &interval);
	void read_interval_weighted_sum(const GInterval &interval);
	bool sliding_step(int64_t sbin, int64_t ebin, int64_t &drop, int64_t &add) const;
	bool slide_window(int64_t drop, int64_t add, bool need_lse, bool need_exact_sum);
	void start_sum_range() { m_sum_lo_exp = INT_MAX; m_sum_hi_exp = INT_MIN; }
	static bool add_to_exp_range(float v, int &lo_exp, int &hi_exp);
	static bool sums_exact(int lo_exp, int hi_exp, int64_t num_vals);
	static bool sum_is_lost(double sum, int hi_exp, int64_t num_vals);

	inline void kahan_add_to_sliding_sum(double value) {
		double y = value - m_sliding_sum_comp;
		double t = m_sliding_sum + y;
		m_sliding_sum_comp = (t - m_sliding_sum) - y;
		m_sliding_sum = t;
	}
	inline void kahan_sub_from_sliding_sum(double value) { kahan_add_to_sliding_sum(-value); }
	inline void reset_sliding_state() {
		m_fast_path_mode = 0;
		m_running_lse.clear();
		m_lse_window_bins.clear();
		m_lse_prev_sbin = m_lse_prev_ebin = -1;
		m_sliding_sum = m_sliding_sum_comp = 0.0;
		m_sliding_num_vs = 0;
		m_lse_sliding_valid = false;
		m_running_lse_initialized = false;
		m_sum_exact = false;
		start_sum_range();
		m_ext_sbin = m_ext_ebin = 0;
	}

	// Reusable scratch buffers for multi-bin path (avoids per-call allocation)
	std::vector<float> m_scratch_bin_vals;
	std::vector<float> m_scratch_all_values;
	std::vector<double> m_scratch_all_positions;
	std::vector<float> m_scratch_wsum_vals;

	// State for indexed "smart handle"
	std::string m_dat_path;
	std::string m_dat_mode;
	bool        m_dat_open{false};

	// mmap-backed read path (naryn pattern): pointer dereference instead of fread
	std::shared_ptr<MmapFile> m_mmap;
	std::string m_mmap_path;  // track which file is mmap'd (avoid re-mmap on chrom switch)

	// The mapping of a dense track file, kept in the process between reads and calls, so that a
	// file read again is not opened and mapped again: the one made before if the file's stamp
	// (FileStamp) is still that of the mapped file and was settled, a new one otherwise; nullptr if the file cannot
	// be mapped. The number and the total size of the mappings kept are capped, the least recently
	// used dropped first (a reader keeps its own alive). A forked process inherits the mappings and
	// from then on keeps its own list.
	static std::shared_ptr<MmapFile> cached_mmap(const std::string &path);
	const float *m_mmap_data{nullptr};  // points to first bin value in mmap'd region
	int64_t m_mmap_num_bins{0};
	// read_ahead: what was asked for or skipped last in this mapping (a scan of an indexed track.dat
	// goes on from chromosome to chromosome), and the ranges of a call
	ReadAhead::Last m_ra_last;
	std::vector<ReadAhead::Range> m_ra_ranges;
	int64_t m_cur_bin{0};  // current bin index for mmap path

	void init_read(const char *filename, const char *mode, int chromid);
	void init_read_once(const char *filename, const char *mode, int chromid);

	// Helper to parse header at current file position
	void read_header_at_current_pos_(BufferedFile &bf);
};


//------------------------------ IMPLEMENTATION ------------------------------------

inline void GenomeTrackFixedBin::goto_bin(uint64_t bin)
{
	// Empty contig (e.g. a length-0 contig in an indexed track.dat): there is no data to position
	// to. Skip the seek: for an indexed track m_bfile is the shared track.dat and a seek would land
	// in another chromosome's bytes; for a per-chromosome file it would seek past its end.
	// read_next_bin returns no value.
	if (m_num_samples == 0) {
		m_cur_bin = bin;
		m_cur_coord = bin * m_bin_size;
		return;
	}

	if (m_mmap_data) {
		m_cur_bin = bin;
	} else {
		// Add m_base_offset to the absolute seek for indexed format support
		if (m_bfile.seek((long)(m_base_offset + sizeof(m_bin_size) + (uint64_t)bin * sizeof(float)), SEEK_SET))
			TGLError<GenomeTrackFixedBin>("Failed to seek a dense track file %s: %s", m_bfile.file_name().c_str(), strerror(errno));
	}
	m_cur_coord = bin * m_bin_size;
}


inline const float *GenomeTrackFixedBin::mapped_bins(int64_t start_bin, int64_t num_bins, int64_t &bins_read)
{
	if (!m_mmap_data)
		return nullptr;

	// clamped to the samples, and the cursor moved, as read_bins_bulk does
	bins_read = start_bin < 0 ? 0 : std::min(num_bins, m_num_samples - start_bin);
	if (bins_read <= 0) {
		bins_read = 0;
		return m_mmap_data;
	}
	m_cur_bin = start_bin + bins_read;
	m_cur_coord = m_cur_bin * m_bin_size;
	return m_mmap_data + start_bin;
}

inline bool GenomeTrackFixedBin::read_next_bin(float &val)
{
	// Empty contig: no data, so every read is missing (NaN). This also stops the buffered-file
	// fallback from reading a neighbouring chromosome's bytes out of a shared indexed track.dat
	// (read_bins_bulk already clamps on m_num_samples).
	if (m_num_samples == 0)
		return false;

	if (m_mmap_data) {
		if (m_cur_bin >= m_mmap_num_bins)
			return false;
		val = m_mmap_data[m_cur_bin++];
		if (isinf(val))
			val = numeric_limits<float>::quiet_NaN();
		m_cur_coord += m_bin_size;
		return true;
	}

	if (m_bfile.read(&val, sizeof(val)) != sizeof(val)) {
		if (m_bfile.error())
			TGLError<GenomeTrackFixedBin>("Failed to read a dense track file %s: %s", m_bfile.file_name().c_str(), strerror(errno));
		return false;
	}

	if (isinf(val))
		val = numeric_limits<float>::quiet_NaN();

	m_cur_coord += m_bin_size;
	return true;
}

inline void GenomeTrackFixedBin::write_next_bin(float val)
{
	if (m_bfile.write(&val, sizeof(val)) != sizeof(val)) {
		if (m_bfile.error())
			TGLError<GenomeTrackFixedBin>("Failed to write a dense track file %s: %s", m_bfile.file_name().c_str(), strerror(errno));
		TGLError<GenomeTrackFixedBin>("Failed to write a dense track file %s", m_bfile.file_name().c_str());
	}
	m_num_samples++;
	m_cur_coord += m_bin_size;
}

inline void GenomeTrackFixedBin::write_next_bins(const float *vals, uint64_t num_vals)
{
	uint64_t size = sizeof(vals[0]) * num_vals;
	if (m_bfile.write(vals, size) != size) {
		if (m_bfile.error())
			TGLError<GenomeTrackFixedBin>("Failed to write a dense track file %s: %s", m_bfile.file_name().c_str(), strerror(errno));
		TGLError<GenomeTrackFixedBin>("Failed to write a dense track file %s", m_bfile.file_name().c_str());
	}
	m_num_samples += num_vals;
	m_cur_coord += m_bin_size * num_vals;
}

#endif /* GENOMETRACKFIXEDBIN_H_ */
