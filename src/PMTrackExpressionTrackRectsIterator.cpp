#include "PMTrackExpressionTrackRectsIterator.h"

#include <algorithm>
#include <atomic>
#include <stdexcept>

#include <string>

namespace {
// Test-only (set_whole_pair_query): read the objects of the whole chromosome pair.
std::atomic<bool> s_whole_pair_query{false};
}

bool PMTrackExpressionTrackRectsIterator::set_whole_pair_query(bool whole_pair)
{
    return s_whole_pair_query.exchange(whole_pair);
}

// ---------------------------------------------------------------------------
// Constructor
// ---------------------------------------------------------------------------

PMTrackExpressionTrackRectsIterator::PMTrackExpressionTrackRectsIterator(
    const std::string            &track_name,
    std::vector<GInterval2D>      scope,
    const GenomeChromKey         &chromkey,
    const quadtree::DiagonalBand *band)
    : m_chromkey(chromkey),
      m_band(band ? *band : quadtree::DiagonalBand{}),
      m_use_band(band != nullptr && band->active),
      m_pair_first(0),
      m_pair_last(0),
      m_emit_idx(0),
      m_emitted(0),
      m_isend(false)
{
    // init() throws TGLException on unknown / non-2D / non-RECTS/POINTS track.
    // We let TGLException propagate; the binding converts it to RuntimeError.
    m_track.init(track_name);

    // R walks the scope sorted by chromosome pair (r_2d_sort_order)
    std::vector<size_t> order = r_2d_sort_order(scope);
    for (size_t i : order) {
        m_scope.push_back(scope[i]);
        m_scope_orig.push_back(i);
    }

    // ctor does NOT prime; caller calls begin().
}

// ---------------------------------------------------------------------------
// begin()
// ---------------------------------------------------------------------------

void PMTrackExpressionTrackRectsIterator::begin()
{
    m_last      = GInterval2D{};
    m_emitted   = 0;
    m_pair_first = m_pair_last = 0;
    m_walk      = quadtree::ObjectWalk();
    m_emits.clear();
    m_emit_scope.clear();
    m_emit_idx  = 0;
    m_isend     = false;
    next_emissions();
}

// ---------------------------------------------------------------------------
// next()
// ---------------------------------------------------------------------------

void PMTrackExpressionTrackRectsIterator::next()
{
    if (m_isend) return;
    ++m_emit_idx;
    if (m_emit_idx < m_emits.size()) {
        m_last = m_emits[m_emit_idx];
        ++m_emitted;
        return;
    }
    next_emissions();
}

// ---------------------------------------------------------------------------
// next_emissions()
//
// TrackExpressionTrackRectsIterator::next() for the next leaf of the walk that
// gives anything: the track's objects in the order R's quad-tree iterator
// returns them, each cut by the scope intervals of the pair as R's scope quad
// tree returns them (intersect_scope_qtree). Sets m_isend when no pair is left.
// ---------------------------------------------------------------------------

void PMTrackExpressionTrackRectsIterator::next_emissions()
{
    m_emits.clear();
    m_emit_scope.clear();
    m_emit_vals.clear();
    m_emit_single.clear();
    m_emit_idx = 0;

    while (m_emits.empty()) {
        if (m_walk.next_leaf())
            leaf_emissions();
        else if (!next_pair()) {
            m_isend = true;
            return;
        }
    }
    m_last = m_emits[0];
    ++m_emitted;
}

// ---------------------------------------------------------------------------
// next_pair()
//
// Under a band an inter-chromosomal pair is skipped.
//
// The rows and their order are those of a walk over all the leaves of the pair
// P = [0, cs1) x [0, cs2), which returns each object at the first leaf that
// holds it (quadtree::ObjectWalk says why). That holds when the root arena is P.
// When it is not (a track written for other chromosome sizes), every leaf that
// meets P is read, and an object that several leaves hold is known by its id.
// ---------------------------------------------------------------------------

bool PMTrackExpressionTrackRectsIterator::next_pair()
{
    while (m_pair_last < m_scope.size()) {
        m_pair_first = m_pair_last;
        while (m_pair_last < m_scope.size() && m_scope[m_pair_last].is_same_chrom_pair(m_scope[m_pair_first]))
            ++m_pair_last;

        int c1 = m_scope[m_pair_first].chromid1;
        int c2 = m_scope[m_pair_first].chromid2;

        if (m_use_band && c1 != c2)
            continue;

        bool has_data = m_track.set_chrom_pair(c1, c2);

        PMGenomeTrack2D::LookupState ls = m_track.lookup_state();
        if (ls == PMGenomeTrack2D::LOOKUP_OPEN_FAILED) {
            throw std::runtime_error(
                "PMTrackExpressionTrackRectsIterator: failed to open track pair ("
                + std::to_string(c1) + ", " + std::to_string(c2) + ")");
        }

        if (!has_data || ls == PMGenomeTrack2D::LOOKUP_ABSENT)
            continue;

        const quadtree::Rectangle pair = {0, 0, static_cast<int64_t>(m_chromkey.get_chrom_size(c1)),
                                          static_cast<int64_t>(m_chromkey.get_chrom_size(c2))};
        quadtree::Rectangle arena;
        m_whole_pair = s_whole_pair_query.load(std::memory_order_relaxed) || !m_track.root_arena(arena) ||
            arena.x1 != pair.x1 || arena.y1 != pair.y1 || arena.x2 != pair.x2 || arena.y2 != pair.y2;

        m_pair_scope.clear();
        quadtree::Rectangle box = pair;
        for (size_t i = m_pair_first; i < m_pair_last; ++i) {
            const GInterval2D &iv = m_scope[i];
            m_pair_scope.push_back({iv.start1, iv.start2, iv.end1, iv.end2});
            const quadtree::Rectangle &r = m_pair_scope.back();
            if (i == m_pair_first)
                box = r;
            else
                box = {std::min(box.x1, r.x1), std::min(box.y1, r.y1), std::max(box.x2, r.x2), std::max(box.y2, r.y2)};
        }

        try {
            build_scope_qtree(m_scope_qtree, m_scope, m_pair_first, m_pair_last, m_chromkey);
        } catch (const TGLException &) {
            // overlapping scope intervals: an error only where the track has objects around them
            if (quadtree::any_object(m_track.tree(), m_track.is_points(), m_track.root_chunk_fpos(),
                                     m_whole_pair ? pair : box))
                throw;
            continue;
        }

        if (m_whole_pair) {
            m_seen_ids.clear();
            m_walk.begin_all(m_track.tree(), m_track.is_points(), m_track.root_chunk_fpos(), pair);
        } else
            m_walk.begin(m_track.tree(), m_track.is_points(), m_track.root_chunk_fpos(), m_pair_scope,
                         m_use_band ? &m_band : nullptr);
        return true;
    }
    return false;
}

// Whether no two of the n objects of a leaf meet. The objects of a track are disjoint, but
// nothing in its file says so. False for a leaf of many objects.
template <class Obj, class Meet>
static bool all_disjoint(const Obj *objs, uint32_t n, const Meet &meet)
{
    // a leaf holds up to 20 objects unless its arena is about 4 cells wide or the tree 20 deep
    if (n > 64)
        return false;
    for (uint32_t i = 1; i < n; ++i) {
        bool met = false;
        for (uint32_t j = 0; j < i; ++j)
            met |= meet(objs[i], objs[j]);
        if (met)
            return false;
    }
    return true;
}

void PMTrackExpressionTrackRectsIterator::leaf_emissions()
{
    using quadtree::PointObj;
    using quadtree::RectObj;

    const quadtree::ObjectWalk::LeafView &leaf = m_walk.leaf();
    // the scope interval that holds every object inside the arena
    const bool held = !m_whole_pair && leaf.inside >= 0;
    // An object that meets one inside the arena is in the leaf too
    bool disjoint;

    auto emit = [&](const quadtree::Rectangle &obj, bool inside, float val) {
        if (held && inside)
            emit_whole(obj, leaf.inside);
        else
            emit_object(obj);
        m_emit_vals.resize(m_emits.size(), val);
        m_emit_single.resize(m_emits.size(), inside && disjoint);
    };

    if (m_track.is_points()) {
        const PointObj *objs = reinterpret_cast<const PointObj *>(leaf.objs);
        disjoint = all_disjoint(objs, leaf.num_objs, [](const PointObj &a, const PointObj &b) {
            return (a.x == b.x) & (a.y == b.y);
        });
        for (uint32_t i = 0; i < leaf.num_objs; ++i)
            emit({objs[i].x, objs[i].y, objs[i].x + 1, objs[i].y + 1}, true, objs[i].val);
        return;
    }

    const RectObj *objs = reinterpret_cast<const RectObj *>(leaf.objs);
    disjoint = all_disjoint(objs, leaf.num_objs, [](const RectObj &a, const RectObj &b) {
        return (a.x1 < b.x2) & (b.x1 < a.x2) & (a.y1 < b.y2) & (b.y1 < a.y2);
    });
    for (uint32_t i = 0; i < leaf.num_objs; ++i) {
        const quadtree::Rectangle obj = {objs[i].x1, objs[i].y1, objs[i].x2, objs[i].y2};
        const bool inside = obj.is_inside(leaf.arena);      // held by this leaf only
        if (inside || (m_whole_pair ? m_seen_ids.insert(objs[i].id).second : m_walk.is_first(obj)))
            emit(obj, inside, objs[i].val);
    }
}

void PMTrackExpressionTrackRectsIterator::emit_whole(const quadtree::Rectangle &obj, size_t idx)
{
    quadtree::Rectangle r = obj;
    if (m_use_band && !m_walk.leaf().in_band && !m_band.do_contain(r)) {
        if (!m_band.do_intersect(r))
            return;
        m_band.shrink2intersected(r);
    }
    m_emits.emplace_back(m_scope[m_pair_first].chromid1, r.x1, r.x2, m_scope[m_pair_first].chromid2, r.y1, r.y2);
    m_emit_scope.push_back(m_scope_orig[m_pair_first + idx]);
}

void PMTrackExpressionTrackRectsIterator::emit_object(const quadtree::Rectangle &obj)
{
    intersect_scope_qtree(m_scope_qtree, Rectangle(obj.x1, obj.y1, obj.x2, obj.y2),
                          m_use_band ? &m_band : nullptr, m_intersection, m_indices);
    for (size_t j = 0; j < m_intersection.size(); ++j) {
        const Rectangle &r = m_intersection[j];
        m_emits.emplace_back(m_scope[m_pair_first].chromid1, r.x1, r.x2, m_scope[m_pair_first].chromid2, r.y1, r.y2);
        m_emit_scope.push_back(m_scope_orig[m_pair_first + m_indices[j]]);
    }
}
