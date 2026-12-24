/*
 * PMTrackExpressionTrackRectsIterator.h
 *
 * 2D iterator that walks stored track objects (RECTS or POINTS) and emits
 * one GInterval2D per (track_object, scope_rect) intersection.
 *
 * A port of R misha's TrackExpressionTrackRectsIterator:
 *   - The scope is walked sorted by chromosome pair, as R sorts it.
 *   - For each pair: the track's objects in the order of R's quad-tree
 *     iterator, each intersected with a quad tree of the pair's scope
 *     intervals, emitting the pieces in the order that tree returns them.
 *     Only the leaves that hold an object some scope interval meets are read,
 *     in that same order (quadtree::ObjectWalk).
 *   - When band is active, inter-chrom pairs in scope are skipped entirely,
 *     and the pieces are shrunk to the band as R's StatQuadTree::intersect
 *     shrinks them.
 *
 * Implementation notes:
 *   - The objects are read a leaf at a time. Only the emissions of the
 *     current leaf are held.
 *   - Constructor does NOT prime the iterator; caller must call begin() first.
 */

#ifndef PMTRACKEXPRESSIONTRACKRECTSITERATOR_H_
#define PMTRACKEXPRESSIONTRACKRECTSITERATOR_H_

#include <cstdint>
#include <map>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "GInterval2D.h"
#include "GenomeChromKey.h"
#include "PMGenomeTrack2D.h"
#include "PMTrackExpression2DIterator.h"
#include "QuadTreeReader.h"

class PMTrackExpressionTrackRectsIterator : public PMTrackExpression2DIterator {
public:
    // track_name:  physical track name (must be a RECTS or POINTS 2D track).
    // scope:       user-supplied scope rectangles; may contain multiple chrom pairs.
    // chromkey:    for chrom-size lookup when enumerating all objects per pair.
    // band:        nullptr means no band; non-null activates diagonal filtering.
    //
    // Throws std::runtime_error if the track is unknown, not a 2D track, or
    // not of RECTS/POINTS type.
    PMTrackExpressionTrackRectsIterator(const std::string           &track_name,
                                        std::vector<GInterval2D>     scope,
                                        const GenomeChromKey        &chromkey,
                                        const quadtree::DiagonalBand *band);

    virtual ~PMTrackExpressionTrackRectsIterator() {}

    // Must be called before the first isend()/last_interval()/next() call.
    virtual void begin() override;
    virtual void next() override;
    virtual bool isend() const override { return m_isend; }
    virtual const GInterval2D &last_interval() const override { return m_last; }

    virtual uint64_t idx() const override { return m_emitted; }
    // 1-based index, into the scope as given, of the scope rect of the current emission.
    virtual uint64_t original_interval_idx() const override { return m_emit_scope[m_emit_idx] + 1; }

    virtual bool last_value(float &val) const override {
        val = m_emit_vals[m_emit_idx];
        return m_emit_single[m_emit_idx];
    }
    // the value of a COMPUTED track is not that of its stored object
    virtual const std::string *value_track() const override {
        return m_track.is_computed() ? nullptr : &m_track.track_name();
    }

    // Test-only: true makes every iterator read all the leaves of each chromosome
    // pair, the walk the one of the scope is compared with. Returns the previous setting.
    static bool set_whole_pair_query(bool whole_pair);

private:
    PMGenomeTrack2D              m_track;      // opened once, pairs switched lazily
    const GenomeChromKey        &m_chromkey;
    quadtree::DiagonalBand       m_band;
    bool                         m_use_band;

    // The scope sorted by chromosome pair, and the index of each interval in the scope as given.
    std::vector<GInterval2D>     m_scope;
    std::vector<size_t>          m_scope_orig;

    // The current pair: m_scope[m_pair_first, m_pair_last).
    size_t                       m_pair_first;
    size_t                       m_pair_last;

    // The scope intervals of the current pair, as rectangles and in the quad tree that R
    // cuts the objects with.
    std::vector<quadtree::Rectangle> m_pair_scope;
    RectsQuadTree                m_scope_qtree;

    // The leaves of the current pair. m_whole_pair: all of them are read, m_seen_ids holding
    // the objects met that other leaves hold too.
    quadtree::ObjectWalk         m_walk;
    bool                         m_whole_pair{false};
    std::unordered_set<uint64_t> m_seen_ids;

    // The emissions of the current leaf, and the scope interval (as given) of each.
    std::vector<GInterval2D>     m_emits;
    std::vector<size_t>          m_emit_scope;
    std::vector<float>           m_emit_vals;       // the value of its object
    std::vector<uint8_t>         m_emit_single;     // last_value()
    size_t                       m_emit_idx;

    GInterval2D m_last;
    uint64_t    m_emitted;
    bool        m_isend;

    Rectangles                   m_intersection;    // of emit_object
    std::vector<uint64_t>        m_indices;

    // Computes the emissions of the next leaf that has any; sets m_isend if none is left.
    void next_emissions();

    // Starts the walk of the next chromosome pair of the scope that has objects; false if none is left.
    bool next_pair();

    // Computes the emissions of the current leaf.
    void leaf_emissions();

    // Emits the pieces the scope intervals (and the band) cut of an object.
    void emit_object(const quadtree::Rectangle &obj);

    // Emits an object that scope interval idx of the pair holds.
    void emit_whole(const quadtree::Rectangle &obj, size_t idx);
};

#endif /* PMTRACKEXPRESSIONTRACKRECTSITERATOR_H_ */
