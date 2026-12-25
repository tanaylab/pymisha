/*
 * QuadTreeReader.cpp
 *
 * Fast C++ reader for misha StatQuadTreeCached binary format.
 * Implements the recursive quad-tree traversal for stat and object queries,
 * matching R misha's get_stat() algorithm.
 */

#include "QuadTreeReader.h"
#include "ReadAhead.h"
#include "pymisha.h"
#include <cstring>
#include <algorithm>
#include <cmath>

namespace quadtree {

// A written tree has some tens of levels (at most 20 below a subtree). A deeper one is damaged, its nodes
// pointing back at a node above them, and the walkers below, which recurse, must not follow it.
static constexpr int MAX_DEPTH = 256;

static inline void check_depth(size_t depth)
{
    if (depth > (size_t)MAX_DEPTH)
        TGLError("Truncated or corrupt 2D track file: the quad tree is over %d levels deep", MAX_DEPTH);
}

// Under a memory limit, a query whose objects do not fit ends with the error of the call's result
static inline void check_memory(const QueryObjects &result)
{
    if (!(result.ids.size() & 0xFFFF) && g_pymisha)
        g_pymisha->verify_pending_memory(result.ids.size());
}

// -------------------------------------------------------------------
// Helper: resolve kid pointer to (chunk_fpos, node_offset)
// -------------------------------------------------------------------
static inline void resolve_kid(const FileView &file, int64_t chunk_fpos,
                                int64_t kid_ptr,
                                int64_t &out_chunk_fpos,
                                int64_t &out_node_offset) {
    if (kid_ptr >= 0) {
        // Positive: offset from chunk start (within same chunk)
        out_chunk_fpos = chunk_fpos;
        out_node_offset = kid_ptr;
    } else {
        // Negative: absolute file position of another chunk
        int64_t cross_chunk_fpos = -kid_ptr;
        out_chunk_fpos = cross_chunk_fpos;
        out_node_offset = get_chunk_top_node_offset(file, cross_chunk_fpos);
    }
}

// -------------------------------------------------------------------
// Helper: read NodeBase at absolute offset
// -------------------------------------------------------------------
static inline const NodeBase *read_node_base(const FileView &file, int64_t abs_offset) {
    need_bytes(file.len, abs_offset, sizeof(NodeBase));
    return reinterpret_cast<const NodeBase *>(file.buf + abs_offset);
}

static inline const Leaf *read_leaf(const FileView &file, int64_t abs_offset, bool is_points) {
    need_bytes(file.len, abs_offset, sizeof(Leaf));
    const Leaf *leaf = reinterpret_cast<const Leaf *>(file.buf + abs_offset);
    need_bytes(file.len, abs_offset, sizeof(Leaf) + (size_t)leaf->num_objs * (is_points ? sizeof(PointObj) : sizeof(RectObj)));
    return leaf;
}

static inline const Node *read_node(const FileView &file, int64_t abs_offset) {
    need_bytes(file.len, abs_offset, sizeof(Node));
    return reinterpret_cast<const Node *>(file.buf + abs_offset);
}

// -------------------------------------------------------------------
// Read-ahead of chunks
// -------------------------------------------------------------------
void ChunkPages::open(const uint8_t *base, size_t offset, size_t len) {
    // from the start of the unit of the first byte: the pair of an indexed track can lie far
    // into its file
    m_offset = offset & (((size_t)1 << PAGE_BITS) - 1);
    m_base = ReadAhead::enabled() ? base + (offset - m_offset) : nullptr;
    m_len = len;
    m_run_start = m_run_end = m_run_bytes = 0;
    m_away = -1;
    m_entered.clear();
    m_asked.clear();
    if (m_base) {
        m_entered.resize((((m_offset + len) >> PAGE_BITS) >> 6) + 1, 0);
        m_asked.resize(m_entered.size(), 0);
    }
}

void ChunkPages::ask(int64_t from, int64_t to) {
    from = std::max<int64_t>(from, 0);
    to = std::min(to, m_len);
    if (from >= to)
        return;
    const size_t last = page_of(to - 1);
    // one call reads at most ReadAhead::PIECE
    constexpr size_t MAX_PAGES = ReadAhead::PIECE >> PAGE_BITS;
    for (size_t p = page_of(from); p <= last;) {
        if (is_set(m_asked, p)) {
            ++p;
            continue;
        }
        size_t end = p;
        while (end <= last && end - p < MAX_PAGES && !is_set(m_asked, end)) {
            m_asked[end >> 6] |= (uint64_t)1 << (end & 63);
            ++end;
        }
        ReadAhead::ask_mapped(m_base, p << PAGE_BITS, (end - p) << PAGE_BITS);
        p = end;
    }
}

void ChunkPages::enter_first(int64_t fpos, bool all) {
    const size_t page = page_of(fpos);
    m_entered[page >> 6] |= (uint64_t)1 << (page & 63);
    if (fpos < 0 || fpos > m_len - 16)
        return;     // the reader of the chunk raises the error
    ask(fpos, fpos + CHUNK);
    int64_t size;
    memcpy(&size, m_base + m_offset + fpos, sizeof(size));
    if (size < 16 || size > m_len - fpos)
        return;     // likewise
    ask(fpos + CHUNK, fpos + size);
    if (!all)
        return;

    // The chunks of the subtrees of a chunk come before it in the file, in the
    // order of the walk, which enters it first: it is away from the run.
    if (fpos < m_run_start || fpos > m_run_end + CHUNK) {
        const bool new_run = m_away >= 0 && fpos >= m_away && fpos <= m_away + 2 * CHUNK;
        m_away = fpos;
        if (!new_run)
            return;
        m_run_start = fpos;
        m_run_end = fpos + size;
        m_run_bytes = 0;
    }
    m_run_bytes += size;
    const int64_t end = fpos + size + std::min(WINDOW, m_run_bytes);
    if (end > m_run_end) {
        ask(m_run_end, end);
        m_run_end = std::min(end, m_len);
    }
}

// -------------------------------------------------------------------
// The kids of a node
// -------------------------------------------------------------------

// The arena of a quad of a node: every writer splits an arena at its middle
// (StatQuadTree::insert, StatQuadTreeCachedSerializer::serialize_top_tree). The
// arena of a kid that is not visited is not read, for the kid can be in another chunk.
static inline Rectangle quad_arena(const Rectangle &a, int iquad) {
    const int64_t x = (a.x1 + a.x2) / 2, y = (a.y1 + a.y2) / 2;
    switch (iquad) {
        case NW: return {a.x1, y, x, a.y2};
        case NE: return {x, y, a.x2, a.y2};
        case SE: return {x, a.y1, a.x2, y};
        default: return {a.x1, a.y1, x, y};
    }
}

// What a query reads of a kid: nothing, its node, or its subtree
enum KidUse { KID_SKIP, KID_NODE, KID_TREE };

// The quads of a node that a query reads, a bit for each: use(arena) says what it
// reads of a quad. Those in other chunks are asked for together.
template <class Use>
static inline unsigned kids_to_read(const FileView &file, const Node *node, const Use &use) {
    unsigned kids = 0;
    for (int iquad = 0; iquad < NUM_QUADS; ++iquad) {
        const KidUse u = use(quad_arena(node->arena, iquad));
        if (u == KID_SKIP)
            continue;
        kids |= 1u << iquad;
        if (file.pages && node->kid_ptr[iquad] < 0) {
            if (u == KID_TREE)
                file.pages->ask_chunk(-node->kid_ptr[iquad]);
            else
                file.pages->ask_header(-node->kid_ptr[iquad]);
        }
    }
    return kids;
}

// The walk goes on to a kid; all: it reads every chunk of the subtree of the node
static inline void enter_kid(const FileView &file, int64_t kid_ptr, bool all = false) {
    if (file.pages && kid_ptr < 0)
        file.pages->enter(-kid_ptr, all);
}

static inline KidUse tree_if(bool used) { return used ? KID_TREE : KID_SKIP; }

// The cells of an object of a leaf
static inline Rectangle object_rect(const char *obj, bool is_points) {
    if (is_points) {
        const PointObj *p = reinterpret_cast<const PointObj *>(obj);
        return {p->x, p->y, p->x + 1, p->y + 1};
    }
    const RectObj *r = reinterpret_cast<const RectObj *>(obj);
    return {r->x1, r->y1, r->x2, r->y2};
}

// -------------------------------------------------------------------
// Stat updates, as R's StatQuadTreeCached::update_stat makes them (R misha
// a3a27ed3).
//
// A NaN object adds its area to occupied_area and to nan_area, and nothing
// else: the weighted sum, min and max skip it, as the 1D summarizers skip a
// NaN bin. The node statistics the writer stored hold a NaN object's value
// (one makes the stored weighted sum NaN), so such a node is read object by
// object instead (node_stat_usable).
// -------------------------------------------------------------------
static inline void update_stat_obj(float val, int64_t area, QueryStat &stat) {
    stat.occupied_area += area;
    if (std::isnan(val)) {
        stat.nan_area += area;
        return;
    }
    double dval = static_cast<double>(val);
    stat.weighted_sum += dval * area;
    stat.min_val = std::min(dval, stat.min_val);
    stat.max_val = std::max(dval, stat.max_val);
}

// A node's stored statistics count all its objects; with a NaN among them the
// weighted sum is NaN and min / max are whatever the objects after it gave.
static inline bool node_stat_usable(const Stat &ns) {
    return !std::isnan(ns.weighted_sum);
}

static inline void update_stat_node(const Stat &ns, QueryStat &stat) {
    stat.weighted_sum += ns.weighted_sum;
    stat.min_val = std::min(ns.min_val, stat.min_val);
    stat.max_val = std::max(ns.max_val, stat.max_val);
    stat.occupied_area += ns.occupied_area;
}

// A query no value touches (no object, or only NaN ones) gives NaN, as in R;
// area stays. R reads min and max into GenomeTrack2D's float m_last_min /
// m_last_max.
static inline void finish_stat(QueryStat &stat) {
    if (stat.occupied_area == stat.nan_area) {
        stat.weighted_sum = std::numeric_limits<double>::quiet_NaN();
        stat.min_val = std::numeric_limits<double>::quiet_NaN();
        stat.max_val = std::numeric_limits<double>::quiet_NaN();
    } else {
        stat.min_val = static_cast<double>(static_cast<float>(stat.min_val));
        stat.max_val = static_cast<double>(static_cast<float>(stat.max_val));
    }
}

// -------------------------------------------------------------------
// Stat query: no band
// -------------------------------------------------------------------
void query_stats_node(const FileView &file, int64_t chunk_fpos, int64_t node_offset,
                      bool is_points,
                      const Rectangle &query,
                      QueryStat &stat,
                      int depth) {
    check_depth(depth);

    int64_t abs_offset = chunk_fpos + node_offset;
    const NodeBase *nb = read_node_base(file, abs_offset);

    // Prune: no intersection with query
    if (!nb->arena.do_intersect(query)) return;

    if (nb->is_leaf) {
        const Leaf *leaf = read_leaf(file, abs_offset, is_points);
        const char *objs_ptr = file.buf + abs_offset + sizeof(Leaf);

        if (is_points) {
            // The query clamped to the leaf arena, once for the leaf: computed for every point,
            // it was a fifth of the time of a grid of small cells.
            const int64_t eqx1 = std::max(query.x1, nb->arena.x1);
            const int64_t eqy1 = std::max(query.y1, nb->arena.y1);
            const int64_t eqx2 = std::min(query.x2, nb->arena.x2);
            const int64_t eqy2 = std::min(query.y2, nb->arena.y2);
            const uint32_t num_objs = leaf->num_objs;
            const PointObj *objs = reinterpret_cast<const PointObj *>(objs_ptr);
            for (uint32_t i = 0; i < num_objs; ++i) {
                const PointObj *obj = objs + i;
                if (obj->x >= eqx1 && obj->x < eqx2 &&
                    obj->y >= eqy1 && obj->y < eqy2) {
                    update_stat_obj(obj->val, 1, stat);
                }
            }
        } else {
            // Effective query rect clamped to leaf arena
            int64_t eqx1 = std::max(query.x1, nb->arena.x1);
            int64_t eqy1 = std::max(query.y1, nb->arena.y1);
            int64_t eqx2 = std::min(query.x2, nb->arena.x2);
            int64_t eqy2 = std::min(query.y2, nb->arena.y2);

            for (uint32_t i = 0; i < leaf->num_objs; ++i) {
                const RectObj *obj = reinterpret_cast<const RectObj *>(
                    objs_ptr + i * sizeof(RectObj));
                // Intersection of obj with effective query (query intersect arena)
                int64_t ix1 = std::max(eqx1, obj->x1);
                int64_t iy1 = std::max(eqy1, obj->y1);
                int64_t ix2 = std::min(eqx2, obj->x2);
                int64_t iy2 = std::min(eqy2, obj->y2);
                if (ix1 < ix2 && iy1 < iy2) {
                    int64_t area = (ix2 - ix1) * (iy2 - iy1);
                    update_stat_obj(obj->val, area, stat);
                }
            }
        }
    } else {
        // Internal node: check each child quadrant
        const Node *node = read_node(file, abs_offset);
        const unsigned kids = kids_to_read(file, node, [&](const Rectangle &arena) {
            return !arena.do_intersect(query) ? KID_SKIP : arena.is_inside(query) ? KID_NODE : KID_TREE;
        });
        for (int iquad = 0; iquad < NUM_QUADS; ++iquad) {
            if (!(kids >> iquad & 1)) continue;
            int64_t kid_chunk, kid_offset;
            resolve_kid(file, chunk_fpos, node->kid_ptr[iquad],
                        kid_chunk, kid_offset);

            int64_t kid_abs = kid_chunk + kid_offset;
            const NodeBase *kid_nb = read_node_base(file, kid_abs);

            // Skip if child doesn't intersect query
            if (!kid_nb->arena.do_intersect(query)) continue;

            // Fast path: child fully inside query -> use pre-computed stats
            // (R skips a child with no occupied area here, but not in the
            // band traversal below), unless they hold a NaN
            if (kid_nb->arena.is_inside(query) && node_stat_usable(kid_nb->stat)) {
                if (kid_nb->stat.occupied_area)
                    update_stat_node(kid_nb->stat, stat);
            } else {
                // Partial overlap: recurse
                enter_kid(file, node->kid_ptr[iquad]);
                query_stats_node(file, kid_chunk, kid_offset,
                                 is_points, query, stat, depth + 1);
            }
        }
    }
}

// -------------------------------------------------------------------
// Stat query: with band
// -------------------------------------------------------------------
void query_stats_node_band(const FileView &file, int64_t chunk_fpos, int64_t node_offset,
                           bool is_points,
                           const Rectangle &query,
                           const DiagonalBand &band,
                           QueryStat &stat,
                           int depth) {
    check_depth(depth);

    int64_t abs_offset = chunk_fpos + node_offset;
    const NodeBase *nb = read_node_base(file, abs_offset);

    // Prune: no intersection with query
    if (!nb->arena.do_intersect(query)) return;

    if (nb->is_leaf) {
        const Leaf *leaf = read_leaf(file, abs_offset, is_points);
        const char *objs_ptr = file.buf + abs_offset + sizeof(Leaf);

        if (is_points) {
            int64_t eqx1 = std::max(query.x1, nb->arena.x1);
            int64_t eqy1 = std::max(query.y1, nb->arena.y1);
            int64_t eqx2 = std::min(query.x2, nb->arena.x2);
            int64_t eqy2 = std::min(query.y2, nb->arena.y2);

            for (uint32_t i = 0; i < leaf->num_objs; ++i) {
                const PointObj *obj = reinterpret_cast<const PointObj *>(
                    objs_ptr + i * sizeof(PointObj));
                if (obj->x >= eqx1 && obj->x < eqx2 &&
                    obj->y >= eqy1 && obj->y < eqy2 &&
                    band.contains_point(obj->x, obj->y)) {
                    update_stat_obj(obj->val, 1, stat);
                }
            }
        } else {
            int64_t eqx1 = std::max(query.x1, nb->arena.x1);
            int64_t eqy1 = std::max(query.y1, nb->arena.y1);
            int64_t eqx2 = std::min(query.x2, nb->arena.x2);
            int64_t eqy2 = std::min(query.y2, nb->arena.y2);

            for (uint32_t i = 0; i < leaf->num_objs; ++i) {
                const RectObj *obj = reinterpret_cast<const RectObj *>(
                    objs_ptr + i * sizeof(RectObj));
                // 3-way intersection: obj intersect query intersect arena
                Rectangle obj_rect = {obj->x1, obj->y1, obj->x2, obj->y2};
                Rectangle eff_query = {eqx1, eqy1, eqx2, eqy2};
                Rectangle intersection = obj_rect.intersect(eff_query);

                if (intersection.is_non_empty_area()) {
                    // Check band intersection
                    if (band.do_contain(intersection)) {
                        update_stat_obj(obj->val, intersection.area(), stat);
                    } else if (band.do_intersect(intersection)) {
                        band.shrink2intersected(intersection);
                        update_stat_obj(obj->val, band.intersected_area(intersection), stat);
                    }
                }
            }
        }
    } else {
        // Internal node
        const Node *node = read_node(file, abs_offset);
        const unsigned kids = kids_to_read(file, node, [&](const Rectangle &arena) {
            if (!arena.do_intersect(query) || !band.do_intersect(arena.intersect(query)))
                return KID_SKIP;
            return arena.is_inside(query) && band.do_contain(arena) ? KID_NODE : KID_TREE;
        });
        for (int iquad = 0; iquad < NUM_QUADS; ++iquad) {
            if (!(kids >> iquad & 1)) continue;
            int64_t kid_chunk, kid_offset;
            resolve_kid(file, chunk_fpos, node->kid_ptr[iquad],
                        kid_chunk, kid_offset);

            int64_t kid_abs = kid_chunk + kid_offset;
            const NodeBase *kid_nb = read_node_base(file, kid_abs);

            if (!kid_nb->arena.do_intersect(query)) continue;

            if (kid_nb->arena.is_inside(query)) {
                // Child fully inside query
                if (band.do_contain(kid_nb->arena)) {
                    // Also fully inside band: use pre-computed stats, even
                    // those of an empty child (as R does), unless they hold a
                    // NaN: then the band no longer matters
                    if (node_stat_usable(kid_nb->stat)) {
                        update_stat_node(kid_nb->stat, stat);
                    } else {
                        enter_kid(file, node->kid_ptr[iquad]);
                        query_stats_node(file, kid_chunk, kid_offset,
                                         is_points, query, stat, depth + 1);
                    }
                } else if (band.do_intersect(kid_nb->arena)) {
                    // Partially overlaps band: shrink and recurse
                    enter_kid(file, node->kid_ptr[iquad]);
                    Rectangle r = kid_nb->arena;
                    band.shrink2intersected(r);
                    query_stats_node_band(file, kid_chunk, kid_offset,
                                          is_points, r, band, stat, depth + 1);
                }
            } else {
                // Partial overlap with query
                enter_kid(file, node->kid_ptr[iquad]);
                Rectangle intersection = kid_nb->arena.intersect(query);
                if (band.do_contain(intersection)) {
                    // Band fully contains the intersection: no band recursion needed
                    query_stats_node(file, kid_chunk, kid_offset,
                                     is_points, query, stat, depth + 1);
                } else if (band.do_intersect(intersection)) {
                    Rectangle r = kid_nb->arena;
                    band.shrink2intersected(r);
                    query_stats_node_band(file, kid_chunk, kid_offset,
                                          is_points, intersection, band, stat, depth + 1);
                }
            }
        }
    }
}

// -------------------------------------------------------------------
// Object query: no band
//
// walk_objects is the walk: depth first, the kids of a node in quad order,
// into every node whose arena meets the query (a leaf only when it holds
// objects) and that skip(arena) does not exclude; f(arena, id, x1, y1, x2, y2,
// val), arena the leaf's, for each object of a visited leaf that meets the
// query, in the order of the leaf. An object stored in several leaves is passed at each of them that the
// walk visits.
// -------------------------------------------------------------------
template <class F, class Skip>
static void walk_objects(const FileView &file, int64_t chunk_fpos, int64_t node_offset,
                         bool is_points,
                         const Rectangle &query,
                         F &f,
                         const Skip &skip,
                         int depth) {
    check_depth(depth);

    int64_t abs_offset = chunk_fpos + node_offset;
    const NodeBase *nb = read_node_base(file, abs_offset);

    // Prune: no intersection with query
    if (!nb->arena.do_intersect(query) || skip(nb->arena)) return;

    if (nb->is_leaf) {
        const Leaf *leaf = read_leaf(file, abs_offset, is_points);
        const char *objs_ptr = file.buf + abs_offset + sizeof(Leaf);

        if (is_points) {
            for (uint32_t i = 0; i < leaf->num_objs; ++i) {
                const PointObj *obj = reinterpret_cast<const PointObj *>(
                    objs_ptr + i * sizeof(PointObj));
                // Point occupies [x, x+1) x [y, y+1)
                if (obj->x < query.x2 && obj->x + 1 > query.x1 &&
                    obj->y < query.y2 && obj->y + 1 > query.y1)
                    f(nb->arena, obj->id, obj->x, obj->y, obj->x + 1, obj->y + 1, obj->val);
            }
        } else {
            for (uint32_t i = 0; i < leaf->num_objs; ++i) {
                const RectObj *obj = reinterpret_cast<const RectObj *>(
                    objs_ptr + i * sizeof(RectObj));
                if (obj->x1 < query.x2 && obj->x2 > query.x1 &&
                    obj->y1 < query.y2 && obj->y2 > query.y1)
                    f(nb->arena, obj->id, obj->x1, obj->y1, obj->x2, obj->y2, obj->val);
            }
        }
    } else {
        const Node *node = read_node(file, abs_offset);
        const unsigned kids = kids_to_read(file, node, [&](const Rectangle &arena) {
            return tree_if(arena.do_intersect(query) && !skip(arena));
        });
        for (int iquad = 0; iquad < NUM_QUADS; ++iquad) {
            if (!(kids >> iquad & 1)) continue;
            int64_t kid_chunk, kid_offset;
            resolve_kid(file, chunk_fpos, node->kid_ptr[iquad],
                        kid_chunk, kid_offset);

            int64_t kid_abs = kid_chunk + kid_offset;
            const NodeBase *kid_nb = read_node_base(file, kid_abs);

            // Object queries must reach every spatially-overlapping subtree
            // that holds objects, whatever its stored stats say (a file
            // written by an older pymisha left NaN objects out of them).
            // Use num_objs > 0 as the "has any objects" signal for leaves
            // (cheap, already serialized); internal kids always carry
            // objects by writer invariant (a node only splits when a leaf
            // overflows >= max_node_objs), so we recurse unconditionally
            // when spatially relevant.
            if (!kid_nb->arena.do_intersect(query)) continue;
            if (kid_nb->is_leaf) {
                const Leaf *kid_leaf = read_leaf(file, kid_abs, is_points);
                if (kid_leaf->num_objs == 0) continue;
            }
            enter_kid(file, node->kid_ptr[iquad]);
            walk_objects(file, kid_chunk, kid_offset,
                         is_points, query, f, skip, depth + 1);
        }
    }
}

void query_objects_node(const FileView &file, int64_t chunk_fpos, int64_t node_offset,
                        bool is_points,
                        const Rectangle &query,
                        std::unordered_set<uint64_t> &seen_ids,
                        QueryObjects &result,
                        int depth) {
    // each object once, at the first leaf that passes it; an object that lies inside the
    // arena is stored in this leaf only
    auto add = [&](const Rectangle &arena, uint64_t id, int64_t x1, int64_t y1, int64_t x2, int64_t y2, float val) {
        if (!Rectangle{x1, y1, x2, y2}.is_inside(arena) && !seen_ids.insert(id).second)
            return;
        result.ids.push_back(id);
        result.x1s.push_back(x1);
        result.y1s.push_back(y1);
        result.x2s.push_back(x2);
        result.y2s.push_back(y2);
        result.vals.push_back(val);
        check_memory(result);
    };
    walk_objects(file, chunk_fpos, node_offset, is_points, query, add,
                 [](const Rectangle &) { return false; }, depth);
}

// -------------------------------------------------------------------
// Object query: with band
// -------------------------------------------------------------------
void query_objects_node_band(const FileView &file, int64_t chunk_fpos, int64_t node_offset,
                             bool is_points,
                             const Rectangle &query,
                             const DiagonalBand &band,
                             std::unordered_set<uint64_t> &seen_ids,
                             QueryObjects &result,
                             int depth) {
    check_depth(depth);

    int64_t abs_offset = chunk_fpos + node_offset;
    const NodeBase *nb = read_node_base(file, abs_offset);

    if (!nb->arena.do_intersect(query)) return;

    if (nb->is_leaf) {
        const Leaf *leaf = read_leaf(file, abs_offset, is_points);
        const char *objs_ptr = file.buf + abs_offset + sizeof(Leaf);

        if (is_points) {
            for (uint32_t i = 0; i < leaf->num_objs; ++i) {
                const PointObj *obj = reinterpret_cast<const PointObj *>(
                    objs_ptr + i * sizeof(PointObj));
                if (obj->x < query.x2 && obj->x + 1 > query.x1 &&
                    obj->y < query.y2 && obj->y + 1 > query.y1 &&
                    band.contains_point(obj->x, obj->y)) {
                    result.ids.push_back(obj->id);
                    result.x1s.push_back(obj->x);
                    result.y1s.push_back(obj->y);
                    result.x2s.push_back(obj->x + 1);
                    result.y2s.push_back(obj->y + 1);
                    result.vals.push_back(obj->val);
                    check_memory(result);
                }
            }
        } else {
            for (uint32_t i = 0; i < leaf->num_objs; ++i) {
                const RectObj *obj = reinterpret_cast<const RectObj *>(
                    objs_ptr + i * sizeof(RectObj));
                const Rectangle whole = {obj->x1, obj->y1, obj->x2, obj->y2};
                const bool only_here = whole.is_inside(nb->arena);
                if (!only_here && seen_ids.count(obj->id)) continue;
                // The object counts if the part of it inside the query meets the
                // band: the query may reach past the band (a shifted cell, a scope
                // interval), and the object may meet the band only outside the query.
                Rectangle r = whole.intersect(query);
                if (r.is_non_empty_area() && band.do_intersect(r)) {
                    // emit the band-clipped coords, not the raw obj coords, so
                    // downstream gextract rows reflect the band-intersected slice
                    // (R's StatQuadTree::intersect with a band)
                    band.shrink2intersected(r);
                    if (!only_here)
                        seen_ids.insert(obj->id);
                    result.ids.push_back(obj->id);
                    result.x1s.push_back(r.x1);
                    result.y1s.push_back(r.y1);
                    result.x2s.push_back(r.x2);
                    result.y2s.push_back(r.y2);
                    result.vals.push_back(obj->val);
                    check_memory(result);
                }
            }
        }
    } else {
        const Node *node = read_node(file, abs_offset);
        const unsigned kids = kids_to_read(file, node, [&](const Rectangle &arena) {
            return tree_if(arena.do_intersect(query) && band.do_intersect(arena.intersect(query)));
        });
        for (int iquad = 0; iquad < NUM_QUADS; ++iquad) {
            if (!(kids >> iquad & 1)) continue;
            int64_t kid_chunk, kid_offset;
            resolve_kid(file, chunk_fpos, node->kid_ptr[iquad],
                        kid_chunk, kid_offset);

            int64_t kid_abs = kid_chunk + kid_offset;
            const NodeBase *kid_nb = read_node_base(file, kid_abs);

            // See query_objects_node: prune on num_objs (cheap, on disk)
            // for leaves rather than occupied_area.
            if (!kid_nb->arena.do_intersect(query)) continue;
            if (kid_nb->is_leaf) {
                const Leaf *kid_leaf = read_leaf(file, kid_abs, is_points);
                if (kid_leaf->num_objs == 0) continue;
            }
            // Check if child arena intersects band at all
            Rectangle intersection = kid_nb->arena.intersect(query);
            if (band.do_intersect(intersection)) {
                enter_kid(file, node->kid_ptr[iquad]);
                query_objects_node_band(file, kid_chunk, kid_offset,
                                        is_points, query, band,
                                        seen_ids, result, depth + 1);
            }
        }
    }
}

// -------------------------------------------------------------------
// Top-level API
// -------------------------------------------------------------------

QueryStat query_stats(const FileView &file, bool is_points,
                      int64_t root_chunk_fpos,
                      int64_t qx1, int64_t qy1, int64_t qx2, int64_t qy2,
                      const DiagonalBand *band) {
    QueryStat stat;
    int64_t top_node_offset = get_chunk_top_node_offset(file, root_chunk_fpos);

    Rectangle query = {qx1, qy1, qx2, qy2};

    if (band && band->active) {
        query_stats_node_band(file, root_chunk_fpos, top_node_offset,
                              is_points, query, *band, stat, 0);
    } else {
        query_stats_node(file, root_chunk_fpos, top_node_offset,
                         is_points, query, stat, 0);
    }

    finish_stat(stat);
    return stat;
}

static void query_points_node(const FileView &file, int64_t chunk_fpos, int64_t node_offset,
                              const Rectangle &query,
                              std::vector<PointHit> &out,
                              int depth) {
    check_depth(depth);

    int64_t abs_offset = chunk_fpos + node_offset;
    const NodeBase *nb = read_node_base(file, abs_offset);
    if (!nb->arena.do_intersect(query)) return;

    if (nb->is_leaf) {
        const Leaf *leaf = read_leaf(file, abs_offset, true);
        const PointObj *objs = reinterpret_cast<const PointObj *>(file.buf + abs_offset + sizeof(Leaf));
        for (uint32_t i = 0; i < leaf->num_objs; ++i) {
            const PointObj &obj = objs[i];
            if (obj.x >= query.x1 && obj.x < query.x2 && obj.y >= query.y1 && obj.y < query.y2)
                out.push_back({obj.x, obj.y, obj.val});
        }
        return;
    }

    const Node *node = read_node(file, abs_offset);
    const unsigned kids = kids_to_read(file, node, [&](const Rectangle &arena) {
        return tree_if(arena.do_intersect(query));
    });
    for (int iquad = 0; iquad < NUM_QUADS; ++iquad) {
        if (!(kids >> iquad & 1)) continue;
        int64_t kid_chunk, kid_offset;
        resolve_kid(file, chunk_fpos, node->kid_ptr[iquad], kid_chunk, kid_offset);
        enter_kid(file, node->kid_ptr[iquad]);
        query_points_node(file, kid_chunk, kid_offset, query, out, depth + 1);
    }
}

void query_points(const FileView &file, int64_t root_chunk_fpos,
                  int64_t qx1, int64_t qy1, int64_t qx2, int64_t qy2,
                  std::vector<PointHit> &out) {
    int64_t top_node_offset = get_chunk_top_node_offset(file, root_chunk_fpos);
    Rectangle query = {qx1, qy1, qx2, qy2};
    query_points_node(file, root_chunk_fpos, top_node_offset, query, out, 0);
}

QueryObjects query_objects(const FileView &file, bool is_points,
                           int64_t root_chunk_fpos,
                           int64_t qx1, int64_t qy1, int64_t qx2, int64_t qy2,
                           const DiagonalBand *band) {
    QueryObjects result;
    std::unordered_set<uint64_t> seen_ids;
    int64_t top_node_offset = get_chunk_top_node_offset(file, root_chunk_fpos);

    Rectangle query = {qx1, qy1, qx2, qy2};

    if (band && band->active) {
        query_objects_node_band(file, root_chunk_fpos, top_node_offset,
                                is_points, query, *band,
                                seen_ids, result, 0);
    } else {
        query_objects_node(file, root_chunk_fpos, top_node_offset,
                           is_points, query, seen_ids, result, 0);
    }

    return result;
}

void for_each_object_value(const FileView &file, bool is_points,
                           int64_t root_chunk_fpos,
                           int64_t qx1, int64_t qy1, int64_t qx2, int64_t qy2,
                           const DiagonalBand *band,
                           const std::function<void(float)> &f) {
    if (band && !band->active)
        band = nullptr;
    Rectangle query = {qx1, qy1, qx2, qy2};
    std::unordered_set<uint64_t> seen_ids;  // of the objects that other leaves hold too
    auto visit = [&](const Rectangle &arena, uint64_t id,
                     int64_t x1, int64_t y1, int64_t x2, int64_t y2, float val) {
        Rectangle obj = {x1, y1, x2, y2};
        if (band && !band->do_intersect(obj.intersect(query)))
            return;
        // an object that lies inside the arena is stored in this leaf only
        if (!obj.is_inside(arena) && !seen_ids.insert(id).second)
            return;
        f(val);
    };
    auto outside_band = [&](const Rectangle &arena) {
        return band && !band->do_intersect(arena.intersect(query));
    };
    int64_t top_node_offset = get_chunk_top_node_offset(file, root_chunk_fpos);
    walk_objects(file, root_chunk_fpos, top_node_offset, is_points, query, visit, outside_band, 0);
}

Rectangle root_arena(const FileView &file, int64_t root_chunk_fpos) {
    int64_t top_node_offset = get_chunk_top_node_offset(file, root_chunk_fpos);
    return read_node_base(file, root_chunk_fpos + top_node_offset)->arena;
}

// -------------------------------------------------------------------
// The leaves of a region, one after another
// -------------------------------------------------------------------

bool any_object(const FileView &file, bool is_points, int64_t root_chunk_fpos, const Rectangle &query) {
    const size_t obj_size = is_points ? sizeof(PointObj) : sizeof(RectObj);
    ObjectWalk walk;
    walk.begin_all(file, is_points, root_chunk_fpos, query);
    while (walk.next_leaf()) {
        const ObjectWalk::LeafView &leaf = walk.leaf();
        for (uint32_t i = 0; i < leaf.num_objs; ++i)
            if (object_rect(leaf.objs + i * obj_size, is_points).do_intersect(query))
                return true;
    }
    return false;
}

void ObjectWalk::begin(const FileView &file, bool is_points, int64_t root_chunk_fpos,
                       const std::vector<Rectangle> &scope, const DiagonalBand *band) {
    if (scope.size() > UINT32_MAX)
        TGLError("Too many 2D scope intervals: %zu", scope.size());
    m_file = file;
    m_is_points = is_points;
    m_root = root_chunk_fpos;
    m_root_arena = root_arena(file, root_chunk_fpos);
    m_scope = scope;
    m_band = band ? *band : DiagonalBand();
    m_all = false;

    std::vector<Cell> cells;
    if (!is_points) {
        start({}, true);
        Rectangle last_arena = {0, 0, 0, 0};
        while (next_leaf()) {
            for (uint32_t i = 0; i < m_leaf.num_objs; ++i) {
                const Rectangle obj = object_rect(m_leaf.objs + i * sizeof(RectObj), false);
                if (!obj.is_inside(m_leaf.arena) && in_region(obj, m_leaf_scope, m_idx.size()) && !is_first(obj))
                    find_first_leaf(obj, cells, last_arena);
            }
        }
        auto before = [](const Cell &a, const Cell &b) { return a.x < b.x || (a.x == b.x && a.y < b.y); };
        std::sort(cells.begin(), cells.end(), before);
        cells.erase(std::unique(cells.begin(), cells.end(),
                                [](const Cell &a, const Cell &b) { return a.x == b.x && a.y == b.y; }), cells.end());
    }
    start(std::move(cells), false);
}

void ObjectWalk::begin_all(const FileView &file, bool is_points, int64_t root_chunk_fpos, const Rectangle &pair) {
    m_file = file;
    m_is_points = is_points;
    m_root = root_chunk_fpos;
    m_root_arena = root_arena(file, root_chunk_fpos);
    m_scope.assign(1, pair);
    m_band = DiagonalBand();
    m_all = true;
    start({}, false);
}

void ObjectWalk::start(std::vector<Cell> cells, bool edges) {
    m_edges = edges;
    m_path.clear();
    m_cells = std::move(cells);
    m_idx.resize(m_scope.size());
    for (size_t i = 0; i < m_idx.size(); ++i)
        m_idx[i] = (uint32_t)i;
    m_at_root = true;
}

// Whether a cell of arena lies in the region. [idx_begin, idx_end): the scope intervals to look at.
bool ObjectWalk::in_region(const Rectangle &arena, size_t idx_begin, size_t idx_end) const {
    for (size_t i = idx_begin; i < idx_end; ++i) {
        const Rectangle r = arena.intersect(m_scope[m_idx[i]]);
        if (r.is_non_empty_area() && (!m_band.active || m_band.do_intersect(r)))
            return true;
    }
    return false;
}

// Whether the cells of arena and their neighbours in the pair all lie in one scope interval and in the band
bool ObjectWalk::is_inner(const Rectangle &arena, size_t idx_begin, size_t idx_end) const {
    const Rectangle r = Rectangle{arena.x1 - 1, arena.y1 - 1, arena.x2 + 1, arena.y2 + 1}.intersect(m_root_arena);
    if (m_band.active && !m_band.do_contain(r))
        return false;
    for (size_t i = idx_begin; i < idx_end; ++i)
        if (r.is_inside(m_scope[m_idx[i]]))
            return true;
    return false;
}

bool ObjectWalk::to_visit(const Rectangle &arena, const Frame &parent) const {
    if (parent.inside >= 0 && parent.in_band && !m_edges)
        return true;
    if (in_region(arena, parent.idx_begin, parent.idx_end))
        return !m_edges || !is_inner(arena, parent.idx_begin, parent.idx_end);
    for (size_t i = parent.cells_begin; i < parent.cells_end; ++i) {
        const Cell &c = m_cells[i];
        if (c.x >= arena.x1 && c.x < arena.x2 && c.y >= arena.y1 && c.y < arena.y2)
            return true;
    }
    return false;
}

// Makes the node at kid_ptr of a chunk (the root for parent null) the current leaf, or the last
// frame of the path. False for a leaf without objects.
bool ObjectWalk::visit(int64_t chunk, int64_t kid_ptr, const Frame *parent) {
    int64_t node_offset;
    resolve_kid(m_file, chunk, kid_ptr, chunk, node_offset);
    enter_kid(m_file, kid_ptr, m_all || (parent && parent->inside >= 0 && parent->in_band && !m_edges));

    const int64_t abs_offset = chunk + node_offset;
    const NodeBase *nb = read_node_base(m_file, abs_offset);
    const Rectangle &arena = nb->arena;

    // the scope intervals and the cells of the leaves to visit that lie in the arena
    size_t idx_begin = 0, idx_end = m_idx.size(), cells_begin = 0, cells_end = m_cells.size();
    int64_t inside = parent ? parent->inside : -1;
    bool in_band = parent ? parent->in_band : !m_band.active;
    if (!in_band)
        in_band = m_band.do_contain(arena);
    if (parent) {
        idx_begin = m_idx.size();
        cells_begin = m_cells.size();
        for (size_t i = parent->idx_begin; i < parent->idx_end; ++i) {
            const uint32_t idx = m_idx[i];
            if (arena.do_intersect(m_scope[idx]))
                m_idx.push_back(idx);
        }
        idx_end = m_idx.size();
        for (size_t i = parent->cells_begin; i < parent->cells_end; ++i) {
            const Cell c = m_cells[i];
            if (c.x >= arena.x1 && c.x < arena.x2 && c.y >= arena.y1 && c.y < arena.y2)
                m_cells.push_back(c);
        }
        cells_end = m_cells.size();
    }
    // the scope intervals are disjoint: one that holds the arena is the only one that meets it
    if (inside < 0 && idx_end - idx_begin == 1 && arena.is_inside(m_scope[m_idx[idx_begin]]))
        inside = m_idx[idx_begin];

    if (nb->is_leaf) {
        const Leaf *leaf = read_leaf(m_file, abs_offset, m_is_points);
        m_leaf_scope = idx_begin;
        m_leaf = {arena, m_file.buf + abs_offset + sizeof(Leaf), leaf->num_objs, inside, in_band};
        return leaf->num_objs > 0;
    }

    check_depth(m_path.size());
    Frame f = {read_node(m_file, abs_offset), chunk, idx_begin, idx_end, cells_begin, cells_end, inside, in_band, 0, -1};
    f.kids = (uint8_t)kids_to_read(m_file, f.node, [&](const Rectangle &kid) { return tree_if(to_visit(kid, f)); });
    m_path.push_back(f);
    return false;
}

bool ObjectWalk::next_leaf() {
    if (m_at_root) {
        m_at_root = false;
        const Rectangle &pair = m_root_arena;
        // the root is visited when the region (or the rectangle of begin_all) meets it
        if (!in_region(pair, 0, m_idx.size()))
            return false;
        if (visit(0, -m_root, nullptr))
            return true;
    }
    while (!m_path.empty()) {
        Frame &f = m_path.back();
        m_idx.resize(f.idx_end);
        m_cells.resize(f.cells_end);
        if (++f.quad == NUM_QUADS) {
            m_path.pop_back();
            continue;
        }
        if (!(f.kids >> f.quad & 1))
            continue;
        const Frame parent = f;     // visit() can move the frames
        if (visit(parent.chunk, parent.node->kid_ptr[(int)parent.quad], &parent))
            return true;
    }
    return false;
}

bool ObjectWalk::is_first(const Rectangle &obj) const {
    for (size_t i = m_path.size(); i-- > 0;) {
        const Frame &f = m_path[i];
        for (int iquad = 0; iquad < f.quad; ++iquad)
            if (quad_arena(f.node->arena, iquad).do_intersect(obj))
                return false;
    }
    return true;
}

// Adds a cell of the first leaf that holds obj, an object of the current leaf, to cells, unless the
// leaf meets the region: the walk visits it then. last_arena: the arena of the last leaf found.
void ObjectWalk::find_first_leaf(const Rectangle &obj, std::vector<Cell> &cells, Rectangle &last_arena) const {
    for (const Frame &f : m_path) {
        for (int iquad = 0; iquad < f.quad; ++iquad) {
            if (!quad_arena(f.node->arena, iquad).do_intersect(obj))
                continue;
            const Node *node = f.node;
            int64_t chunk = f.chunk;
            for (size_t depth = 0;; ++depth) {
                check_depth(depth);
                const int64_t kid_ptr = node->kid_ptr[iquad];
                int64_t node_offset;
                if (m_file.pages && kid_ptr < 0)
                    m_file.pages->ask_chunk(-kid_ptr);
                resolve_kid(m_file, chunk, kid_ptr, chunk, node_offset);
                enter_kid(m_file, kid_ptr);
                const NodeBase *nb = read_node_base(m_file, chunk + node_offset);
                if (nb->is_leaf) {
                    const Rectangle &arena = nb->arena;
                    if (!memcmp(&arena, &last_arena, sizeof(arena)))
                        return;
                    last_arena = arena;
                    if (!in_region(arena, f.idx_begin, f.idx_end))
                        cells.push_back({arena.x1, arena.y1});
                    return;
                }
                node = read_node(m_file, chunk + node_offset);
                iquad = 0;
                while (iquad < NUM_QUADS && !quad_arena(node->arena, iquad).do_intersect(obj))
                    ++iquad;
                if (iquad == NUM_QUADS)
                    return;     // not a tree a writer builds
            }
        }
    }
}

// -------------------------------------------------------------------
// Objects in a band, piece by piece
// -------------------------------------------------------------------

static void band_pieces_node(const FileView &file, int64_t chunk_fpos, int64_t node_offset,
                             bool is_points,
                             const DiagonalBand &band,
                             const std::function<void(const Rectangle &, float)> &f,
                             int depth) {
    check_depth(depth);

    int64_t abs_offset = chunk_fpos + node_offset;
    const NodeBase *nb = read_node_base(file, abs_offset);
    if (!band.do_intersect(nb->arena)) return;

    if (nb->is_leaf) {
        const Leaf *leaf = read_leaf(file, abs_offset, is_points);
        const char *objs_ptr = file.buf + abs_offset + sizeof(Leaf);
        const Rectangle &arena = nb->arena;

        if (is_points) {
            for (uint32_t i = 0; i < leaf->num_objs; ++i) {
                const PointObj *obj = reinterpret_cast<const PointObj *>(
                    objs_ptr + i * sizeof(PointObj));
                if (obj->x >= arena.x1 && obj->x < arena.x2 &&
                    obj->y >= arena.y1 && obj->y < arena.y2 &&
                    band.contains_point(obj->x, obj->y))
                    f(Rectangle{obj->x, obj->y, obj->x + 1, obj->y + 1}, obj->val);
            }
        } else {
            for (uint32_t i = 0; i < leaf->num_objs; ++i) {
                const RectObj *obj = reinterpret_cast<const RectObj *>(
                    objs_ptr + i * sizeof(RectObj));
                Rectangle piece = Rectangle{obj->x1, obj->y1, obj->x2, obj->y2}.intersect(arena);
                if (piece.is_non_empty_area() && band.do_intersect(piece))
                    f(piece, obj->val);
            }
        }
    } else {
        const Node *node = read_node(file, abs_offset);
        const unsigned kids = kids_to_read(file, node, [&](const Rectangle &arena) {
            return tree_if(band.do_intersect(arena));
        });
        for (int iquad = 0; iquad < NUM_QUADS; ++iquad) {
            if (!(kids >> iquad & 1)) continue;
            int64_t kid_chunk, kid_offset;
            resolve_kid(file, chunk_fpos, node->kid_ptr[iquad], kid_chunk, kid_offset);
            enter_kid(file, node->kid_ptr[iquad]);
            band_pieces_node(file, kid_chunk, kid_offset, is_points, band, f, depth + 1);
        }
    }
}

void for_each_band_piece(const FileView &file, bool is_points,
                         int64_t root_chunk_fpos,
                         const DiagonalBand &band,
                         const std::function<void(const Rectangle &, float)> &f) {
    int64_t top_node_offset = get_chunk_top_node_offset(file, root_chunk_fpos);
    band_pieces_node(file, root_chunk_fpos, top_node_offset, is_points, band, f, 0);
}

// -------------------------------------------------------------------
// Batch stats query
// -------------------------------------------------------------------

BatchQueryStats query_stats_batch(const FileView &file, bool is_points,
                                  int64_t root_chunk_fpos,
                                  const int64_t *rects, size_t n,
                                  const DiagonalBand *band) {
    BatchQueryStats result;
    result.resize(n);

    int64_t top_node_offset = get_chunk_top_node_offset(file, root_chunk_fpos);

    // The nodes from the root down to the deepest one whose arena holds the query and is not the
    // query itself. A query from the root goes down this path and nowhere else: at each node of
    // it one quad holds the query, the others do not meet it, and a node that is not inside the
    // query is entered, not read for its statistics. The query is therefore started at the end of
    // the path, which gives the same sums in the same order; and the next query, usually a
    // neighbouring cell of a grid, keeps the part of the path that holds it too, instead of
    // coming down from the root again (half the time of a grid of small cells).
    struct PathNode {
        int64_t   chunk_fpos, node_offset;
        Rectangle arena;
        bool      is_leaf;
    };
    std::vector<PathNode> path;
    auto holds = [](const Rectangle &arena, const Rectangle &q) {
        return q.is_inside(arena) && !arena.is_inside(q);
    };
    {
        const NodeBase *nb = read_node_base(file, root_chunk_fpos + top_node_offset);
        path.push_back({root_chunk_fpos, top_node_offset, nb->arena, nb->is_leaf != 0});
    }
    const bool banded = band && band->active;

    for (size_t i = 0; i < n; ++i) {
        int64_t qx1 = rects[i * 4 + 0];
        int64_t qy1 = rects[i * 4 + 1];
        int64_t qx2 = rects[i * 4 + 2];
        int64_t qy2 = rects[i * 4 + 3];

        Rectangle query = {qx1, qy1, qx2, qy2};
        QueryStat stat;

        while (path.size() > 1 && !holds(path.back().arena, query))
            path.pop_back();
        while (!path.back().is_leaf && (int)path.size() <= MAX_DEPTH && query.is_non_empty_area()) {
            const PathNode top = path.back();
            const Node *node = read_node(file, top.chunk_fpos + top.node_offset);
            int iquad = 0;
            Rectangle quad{0, 0, 0, 0};
            for (; iquad < NUM_QUADS; ++iquad) {
                quad = quad_arena(node->arena, iquad);
                if (holds(quad, query))
                    break;
            }
            if (iquad == NUM_QUADS)
                break;
            // as the query from the root reads the kid and enters it
            if (file.pages && node->kid_ptr[iquad] < 0)
                file.pages->ask_chunk(-node->kid_ptr[iquad]);
            int64_t kid_chunk, kid_offset;
            resolve_kid(file, top.chunk_fpos, node->kid_ptr[iquad], kid_chunk, kid_offset);
            const NodeBase *kid_nb = read_node_base(file, kid_chunk + kid_offset);
            // a query goes by the arena the kid stores: the path ends at a kid that stores another
            if (kid_nb->arena.x1 != quad.x1 || kid_nb->arena.y1 != quad.y1 || kid_nb->arena.x2 != quad.x2 ||
                kid_nb->arena.y2 != quad.y2)
                break;
            enter_kid(file, node->kid_ptr[iquad]);
            path.push_back({kid_chunk, kid_offset, kid_nb->arena, kid_nb->is_leaf != 0});
        }
        const PathNode &start = path.back();
        const int depth = (int)path.size() - 1;

        if (!banded) {
            query_stats_node(file, start.chunk_fpos, start.node_offset,
                             is_points, query, stat, depth);
        } else if (!depth) {
            query_stats_node_band(file, start.chunk_fpos, start.node_offset,
                                  is_points, query, *band, stat, 0);
        } else if (band->do_contain(query)) {
            // the node above entered this one without the band
            query_stats_node(file, start.chunk_fpos, start.node_offset,
                             is_points, query, stat, depth);
        } else if (band->do_intersect(query)) {
            query_stats_node_band(file, start.chunk_fpos, start.node_offset,
                                  is_points, query, *band, stat, depth);
        }

        finish_stat(stat);
        result.occupied_area[i] = stat.occupied_area;
        result.weighted_sum[i] = stat.weighted_sum;
        result.min_val[i] = stat.min_val;
        result.max_val[i] = stat.max_val;
        result.nan_area[i] = stat.nan_area;
    }

    return result;
}

} // namespace quadtree
