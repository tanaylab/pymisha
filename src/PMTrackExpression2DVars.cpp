/*
 * PMTrackExpression2DVars.cpp
 */

#include "PMTrackExpression2DVars.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>

#include "PMDb.h"
#include "TGLException.h"
#include "pmutils.h"

PMTrackExpression2DVars::PMTrackExpression2DVars() {}

PMTrackExpression2DVars::~PMTrackExpression2DVars() = default;

PMTrackExpression2DVars::AggFunc
PMTrackExpression2DVars::parse_func(const std::string &name)
{
    if (name == "area")          return AGG_AREA;
    if (name == "weighted.sum")  return AGG_WEIGHTED_SUM;
    if (name == "min")           return AGG_MIN;
    if (name == "max")           return AGG_MAX;
    if (name == "avg" || name == "mean") return AGG_AVG;
    if (name == "exists")        return AGG_EXISTS;
    if (name == "size")          return AGG_SIZE;
    if (name == "first")         return AGG_FIRST;
    if (name == "last")          return AGG_LAST;
    if (name == "sample")        return AGG_SAMPLE;
    if (name == "quantile")      return AGG_QUANTILE;
    TGLError("2D scanner: unknown aggregation function '%s' "
             "(supported: area, weighted.sum, min, max, avg, "
             "exists, size, first, last, sample, quantile)",
             name.c_str());
    return AGG_AVG;  // unreachable
}

const char *PMTrackExpression2DVars::func_name(AggFunc f)
{
    switch (f) {
        case AGG_AREA:          return "area";
        case AGG_WEIGHTED_SUM:  return "weighted.sum";
        case AGG_MIN:           return "min";
        case AGG_MAX:           return "max";
        case AGG_AVG:           return "avg";
        case AGG_EXISTS:        return "exists";
        case AGG_SIZE:          return "size";
        case AGG_FIRST:         return "first";
        case AGG_LAST:          return "last";
        case AGG_SAMPLE:        return "sample";
        case AGG_QUANTILE:      return "quantile";
    }
    return "?";
}

void PMTrackExpression2DVars::add_var(const std::string &track_name,
                                      const std::string &func_name_str,
                                      int64_t sshift1, int64_t eshift1,
                                      int64_t sshift2, int64_t eshift2,
                                      double param)
{
    AggFunc func = parse_func(func_name_str);

    m_vars.emplace_back();
    TrackVar2D &v = m_vars.back();
    v.name = track_name;
    v.var_name = track_name;
    std::replace(v.var_name.begin(), v.var_name.end(), '.', '_');
    v.func = func;
    v.sshift1 = sshift1;
    v.eshift1 = eshift1;
    v.sshift2 = sshift2;
    v.eshift2 = eshift2;
    if (func == AGG_QUANTILE) {
        v.percentile = param;
        v.sp = std::make_unique<StreamPercentiler<float>>(
            g_pymisha->max_window_sample(), PyMisha::QUANTILE_EDGE_DATA_SIZE, PyMisha::QUANTILE_EDGE_DATA_SIZE);
    }
    if (!is_object_func(func)) {
        auto same = [&](const TrackVar2D &u) {
            return !is_object_func(u.func) && u.name == track_name && u.sshift1 == sshift1 &&
                u.eshift1 == eshift1 && u.sshift2 == sshift2 && u.eshift2 == eshift2;
        };
        v.stats_var = (int)(std::find_if(m_vars.begin(), m_vars.end(), same) - m_vars.begin());
        if (v.stats_var != (int)m_vars.size() - 1)
            return;     // read through that variable
    }
    v.track = std::make_unique<PMGenomeTrack2D>();
    v.track->init(track_name);  // throws on bad track
}

void PMTrackExpression2DVars::define_py_vars(unsigned size, PMPY &ldict,
                                             bool use_python)
{
    npy_intp dims[1] = {static_cast<npy_intp>(size)};

    for (auto &v : m_vars) {
        if (use_python) {
            v.py_var.assign(PyArray_SimpleNew(1, dims, NPY_DOUBLE), true);
            if (!v.py_var) {
                TGLError("Failed to allocate value array for var '%s'",
                         v.name.c_str());
            }
            v.values = static_cast<double *>(
                PyArray_DATA(reinterpret_cast<PyArrayObject *>(*v.py_var)));
            if (ldict) {
                PyDict_SetItemString(ldict, v.var_name.c_str(), v.py_var);
            }
        } else {
            v.cpp_values.resize(size);
            v.values = v.cpp_values.data();
        }
        std::fill_n(v.values, size, std::nan(""));
    }
}

void PMTrackExpression2DVars::set_vars_batch(
    const std::vector<GInterval2D> &intervals,
    unsigned start_idx, unsigned count,
    const quadtree::DiagonalBand *band,
    const std::string *value_track, const float *vals, const uint8_t *single)
{
    if (count == 0) return;

    // Pre-fill the affected slice with NaN - any chrom-pair with no data
    // (or any interval whose occupied_area is 0) must be NaN, and the
    // apply_agg loop skips those slots.
    for (auto &v : m_vars) {
        std::fill_n(v.values + start_idx, count, std::nan(""));
    }

    // The statistics that the objects of the iterator give
    bool all_done = value_track != nullptr;
    for (auto &v : m_vars) {
        if (!value_track || !is_stat_of(v, *value_track)) {
            all_done = false;
            continue;
        }
        for (unsigned i = 0; i < count; ++i) {
            if (single[i])
                v.values[start_idx + i] = object_stat(v.func, vals[i], intervals[start_idx + i], band);
            else
                all_done = false;
        }
    }
    if (all_done)
        return;

    // Group buffer indices by (chromid1, chromid2). Using a vector of
    // (key -> indices) keeps allocation amortised across batches of
    // similar shape. (For Session 2 we don't optimise this; a hash map
    // is correct.)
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
    // The pairs in the order their first cell comes (the iterator's, R's), not hash order: the
    // "sample" draws follow the visit order, so that the same seed draws the same values whether
    // the cells come in one call or a chromosome pair at a time (gextract(file=)).
    std::unordered_map<PairKey, size_t, PairKeyHash> pair_slot;
    std::vector<std::pair<PairKey, std::vector<unsigned>>> by_pair;
    pair_slot.reserve(8);

    for (unsigned i = 0; i < count; ++i) {
        const GInterval2D &iv = intervals[start_idx + i];
        PairKey key{iv.chromid1, iv.chromid2};
        auto slot = pair_slot.emplace(key, by_pair.size());
        if (slot.second)
            by_pair.emplace_back(key, std::vector<unsigned>());
        by_pair[slot.first->second].second.push_back(start_idx + i);
    }

    // For each pair: build (optionally shifted) rects per var, run batch
    // stats, scatter results. Each var may carry independent 2D shifts.
    // Several statistics of one track over the same rects are taken from one query, as in R
    // (TrackExpressionVars keeps one GenomeTrack2D for them).
    struct Stats {
        std::vector<unsigned>      in_range;    // the intervals queried
        bool                       have_data;
        quadtree::BatchQueryStats  batch;
    };
    std::vector<int64_t> rects;
    std::vector<Stats> stats(m_vars.size());
    for (auto &kv : by_pair) {
        const PairKey &key = kv.first;
        const std::vector<unsigned> &idxs = kv.second;

        for (size_t ivar = 0; ivar < m_vars.size(); ++ivar) {
            TrackVar2D &v = m_vars[ivar];
            if (is_object_func(v.func)) {
                // Object-level funcs: one query per cell (shifts applied inside).
                // For exists/size: no data means 0, not NaN (R parity).
                if (v.track->set_chrom_pair(key.c1, key.c2)) {
                    if ((v.func == AGG_EXISTS || v.func == AGG_SIZE) && v.track->is_points())
                        apply_count_points(v, intervals, idxs, band);
                    else
                        apply_agg_objects(v, v.func, intervals, idxs, band);
                } else if (v.func == AGG_EXISTS || v.func == AGG_SIZE) {
                    for (unsigned global_idx : idxs)
                        v.values[global_idx] = 0.0;
                }
                continue;
            }
            Stats &st = stats[v.stats_var];
            const bool has_values = value_track && is_stat_of(v, *value_track);
            if (v.stats_var == (int)ivar) {
                // A stats func reads the rect shifted and clamped to the chromosomes, as R's
                // Iterator_modifier2D::transform does; a rect the clamp collapses is out of
                // range and every func of it is NaN, area included (TrackVarProcessor).
                st.in_range.clear();
                rects.clear();
                bool shifted = v.sshift1 || v.eshift1 || v.sshift2 || v.eshift2;
                int64_t size1 = shifted && g_pmdb ? (int64_t)g_pmdb->chromkey().get_chrom_size(key.c1) : 0;
                int64_t size2 = shifted && g_pmdb ? (int64_t)g_pmdb->chromkey().get_chrom_size(key.c2) : 0;
                rects.reserve(idxs.size() * 4);
                for (unsigned global_idx : idxs) {
                    if (has_values && single[global_idx - start_idx])
                        continue;       // set above
                    const GInterval2D &iv = intervals[global_idx];
                    int64_t x1 = iv.start1 + v.sshift1, y1 = iv.start2 + v.sshift2;
                    int64_t x2 = iv.end1 + v.eshift1, y2 = iv.end2 + v.eshift2;
                    if (shifted && g_pmdb) {
                        x1 = std::max(x1, (int64_t)0);
                        y1 = std::max(y1, (int64_t)0);
                        x2 = std::min(x2, size1);
                        y2 = std::min(y2, size2);
                        if (x1 >= x2 || y1 >= y2)
                            continue;
                    }
                    st.in_range.push_back(global_idx);
                    rects.push_back(x1);
                    rects.push_back(y1);
                    rects.push_back(x2);
                    rects.push_back(y2);
                }
                st.have_data = v.track->set_chrom_pair(key.c1, key.c2);
                if (st.have_data && !st.in_range.empty())
                    st.batch = v.track->query_stats_batch(rects.data(), st.in_range.size(), band);
            }

            if (st.have_data)
                apply_agg(v.func, st.batch, st.in_range, v.values);
            else if (v.func == AGG_AREA) {
                // area is 0 with no data, as R's read_interval gives for a pair with no file;
                // the other funcs stay NaN.
                for (unsigned global_idx : st.in_range)
                    v.values[global_idx] = 0.0;
            }
        }
    }
}

double PMTrackExpression2DVars::object_stat(AggFunc func, float val, const GInterval2D &interval,
                                            const quadtree::DiagonalBand *band)
{
    // the arithmetic of quadtree::query_stats and apply_agg for one object
    const quadtree::Rectangle r = {interval.start1, interval.start2, interval.end1, interval.end2};
    const int64_t area = band && band->active && !band->do_contain(r) ? band->intersected_area(r) : r.area();
    if (func == AGG_AREA)
        return static_cast<double>(area);
    if (std::isnan(val) || !area)
        return std::nan("");
    if (func == AGG_MIN || func == AGG_MAX)
        return val;
    const double sum = 0. + static_cast<double>(val) * area;
    return func == AGG_AVG ? static_cast<float>(sum / static_cast<double>(area)) : sum;
}

bool PMTrackExpression2DVars::uses_values(const std::string &value_track) const
{
    return std::any_of(m_vars.begin(), m_vars.end(),
                       [&](const TrackVar2D &v) { return is_stat_of(v, value_track); });
}

void PMTrackExpression2DVars::pad_tail_with_nan(unsigned start_idx,
                                                unsigned end_idx)
{
    if (end_idx <= start_idx) return;
    for (auto &v : m_vars) {
        std::fill(v.values + start_idx, v.values + end_idx, std::nan(""));
    }
}

void PMTrackExpression2DVars::apply_agg(AggFunc func,
                                        const quadtree::BatchQueryStats &batch,
                                        const std::vector<unsigned> &indices,
                                        double *values)
{
    const size_t n = indices.size();
    for (size_t j = 0; j < n; ++j) {
        int64_t occ = batch.occupied_area[j];
        int64_t valued = occ - batch.nan_area[j];
        unsigned idx = indices[j];
        // area counts every cell the rect meets, NaN ones too; the rest skip NaN
        // cells and are NaN when no cell with a value is met, as in R
        // (StatQuadTreeCached::get_stat, R misha a3a27ed3)
        if (func == AGG_AREA) {
            values[idx] = static_cast<double>(occ);
            continue;
        }
        if (valued == 0)
            continue;
        switch (func) {
            case AGG_WEIGHTED_SUM: values[idx] = batch.weighted_sum[j];                 break;
            case AGG_MIN:          values[idx] = batch.min_val[j];                      break;
            case AGG_MAX:          values[idx] = batch.max_val[j];                      break;
            // the mean over the area that has a value, in single precision as R's (GenomeTrack2D::last_avg)
            case AGG_AVG:
                values[idx] = static_cast<float>(batch.weighted_sum[j] / static_cast<double>(valued));
                break;
            // Object funcs handled separately in apply_agg_objects; cannot reach here.
            default: break;
        }
    }
}

void PMTrackExpression2DVars::apply_count_points(
    TrackVar2D &var,
    const std::vector<GInterval2D> &intervals,
    const std::vector<unsigned> &indices,
    const quadtree::DiagonalBand *band)
{
    // The rects as apply_agg_objects queries them: shifted, not clamped to the chromosomes.
    std::vector<int64_t> rects;
    rects.reserve(indices.size() * 4);
    for (unsigned global_idx : indices) {
        const GInterval2D &iv = intervals[global_idx];
        rects.push_back(iv.start1 + var.sshift1);
        rects.push_back(iv.start2 + var.sshift2);
        rects.push_back(iv.end1 + var.eshift1);
        rects.push_back(iv.end2 + var.eshift2);
    }
    const quadtree::BatchQueryStats batch = var.track->query_stats_batch(rects.data(), indices.size(), band);
    for (size_t j = 0; j < indices.size(); ++j) {
        const int64_t points = batch.occupied_area[j];
        var.values[indices[j]] = var.func == AGG_EXISTS ? (points > 0 ? 1.0 : 0.0) : static_cast<double>(points);
    }
}

void PMTrackExpression2DVars::apply_agg_objects(
    TrackVar2D &var,
    AggFunc func,
    const std::vector<GInterval2D> &intervals,
    const std::vector<unsigned> &indices,
    const quadtree::DiagonalBand *band)
{
    for (unsigned global_idx : indices) {
        const GInterval2D &iv = intervals[global_idx];
        if (func == AGG_QUANTILE) {
            var.values[global_idx] = var.track->quantile(iv.start1 + var.sshift1, iv.start2 + var.sshift2,
                                                         iv.end1 + var.eshift1, iv.end2 + var.eshift2,
                                                         band, var.percentile, *var.sp);
            continue;
        }
        quadtree::QueryObjects qobj =
            var.track->query_objects(iv.start1 + var.sshift1,
                                     iv.start2 + var.sshift2,
                                     iv.end1   + var.eshift1,
                                     iv.end2   + var.eshift2,
                                     band);

        const size_t m = qobj.ids.size();
        double result;

        switch (func) {
            case AGG_EXISTS:
                result = m > 0 ? 1.0 : 0.0;
                break;
            case AGG_SIZE:
                result = static_cast<double>(m);
                break;
            case AGG_FIRST:
                if (m == 0) continue;  // leave NaN
                result = static_cast<double>(qobj.vals[0]);
                break;
            case AGG_LAST:
                if (m == 0) continue;  // leave NaN
                result = static_cast<double>(qobj.vals[m - 1]);
                break;
            case AGG_SAMPLE:
                if (m == 0) continue;  // leave NaN
                {
                    // drawn as every other random draw (pm::pm_rnd_func), so that numpy's seed
                    // reproduces it and kids draw different numbers
                    size_t pick = std::min((size_t)(pm::pm_rnd_func() * m), (size_t)m - 1);
                    result = static_cast<double>(qobj.vals[pick]);
                }
                break;
            default:
                // Stats funcs never reach this helper; treat as NaN.
                continue;
        }

        var.values[global_idx] = result;
    }
}
