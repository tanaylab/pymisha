/*
 * QuadTreeReader.h
 *
 * Fast C++ reader for misha StatQuadTreeCached binary format.
 * Replaces the pure-Python struct.unpack-based reader in pymisha/_quadtree.py.
 *
 * Operates on raw const byte buffers (from mmap or bytes) - zero-copy.
 * All structures match the on-disk binary layout with #pragma pack(8).
 */

#ifndef QUADTREEREADER_H_
#define QUADTREEREADER_H_

#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <functional>
#include <limits>
#include <vector>
#include <unordered_set>
#include "TGLException.h"

namespace quadtree {

// Format signatures from GenomeTrack.cpp
static constexpr int32_t SIGNATURE_RECTS  = -9;
static constexpr int32_t SIGNATURE_POINTS = -10;

// Quad indices: NW=0, NE=1, SE=2, SW=3
enum { NW = 0, NE = 1, SE = 2, SW = 3, NUM_QUADS = 4 };

// -------------------------------------------------------------------
// On-disk structures - must match R misha's #pragma pack(8) layout
// -------------------------------------------------------------------

#pragma pack(push, 8)

struct Stat {
    int64_t occupied_area;
    double  weighted_sum;
    double  min_val;
    double  max_val;

    void reset() {
        occupied_area = 0;
        weighted_sum = 0.0;
        min_val = std::numeric_limits<double>::max();
        max_val = -std::numeric_limits<double>::max();
    }
};

struct Rectangle {
    int64_t x1;
    int64_t y1;
    int64_t x2;
    int64_t y2;

    bool do_intersect(const Rectangle &r) const {
        return std::max(x1, r.x1) < std::min(x2, r.x2) &&
               std::max(y1, r.y1) < std::min(y2, r.y2);
    }

    bool is_inside(const Rectangle &r) const {
        return x1 >= r.x1 && y1 >= r.y1 && x2 <= r.x2 && y2 <= r.y2;
    }

    Rectangle intersect(const Rectangle &r) const {
        return {std::max(x1, r.x1), std::max(y1, r.y1),
                std::min(x2, r.x2), std::min(y2, r.y2)};
    }

    int64_t area() const { return (x2 - x1) * (y2 - y1); }
    bool is_non_empty_area() const { return x2 > x1 && y2 > y1; }
};

struct NodeBase {
    uint8_t   is_leaf;    // 1 byte + 7 padding (uint8_t avoids UB when reinterpret_cast'd from disk bytes)
    Stat      stat;       // 32 bytes
    Rectangle arena;      // 32 bytes
    // Total: 72 bytes
};

struct Node : public NodeBase {
    int64_t kid_ptr[NUM_QUADS]; // 32 bytes
    // Total: 104 bytes
};

struct Leaf : public NodeBase {
    uint32_t num_objs;    // 4 bytes + 4 padding
    // Total: 80 bytes
};

// Object types
struct RectObj {
    uint64_t id;
    int64_t  x1, y1, x2, y2;
    float    val;
    // 4 bytes padding to reach 48 bytes
};

struct PointObj {
    uint64_t id;
    int64_t  x, y;
    float    val;
    // 4 bytes padding to reach 32 bytes
};

#pragma pack(pop)

// Compile-time size verification
static_assert(sizeof(Stat) == 32, "Stat must be 32 bytes");
static_assert(sizeof(Rectangle) == 32, "Rectangle must be 32 bytes");
static_assert(sizeof(NodeBase) == 72, "NodeBase must be 72 bytes");
static_assert(sizeof(Node) == 104, "Node must be 104 bytes");
static_assert(sizeof(Leaf) == 80, "Leaf must be 80 bytes");
static_assert(sizeof(RectObj) == 48, "RectObj must be 48 bytes");
static_assert(sizeof(PointObj) == 32, "PointObj must be 32 bytes");

// -------------------------------------------------------------------
// Diagonal band filter
// -------------------------------------------------------------------

struct DiagonalBand {
    int64_t d1;
    int64_t d2;
    bool    active;

    DiagonalBand() : d1(0), d2(0), active(false) {}
    DiagonalBand(int64_t _d1, int64_t _d2) : d1(_d1), d2(_d2), active(true) {}

    // Point inside band?
    bool contains_point(int64_t px, int64_t py) const {
        int64_t diff = px - py;
        return diff >= d1 && diff < d2;
    }

    // Rectangle fully contained in band?
    bool do_contain(const Rectangle &r) const {
        return (r.x1 - r.y2 + 1 >= d1) && (r.x2 - r.y1 <= d2);
    }

    // Rectangle intersects band?
    bool do_intersect(const Rectangle &r) const {
        return (r.x2 - r.y1 > d1) && (r.x1 - r.y2 + 1 < d2);
    }

    // Shrink rectangle to minimal area that still contains the intersection with the band.
    // The band holds the points with d1 <= x - y <= d2 - 1 (d2 is excluded), so the last
    // coordinate it reaches on the d2 side is one before the diagonal itself.
    void shrink2intersected(Rectangle &r) const {
        if (r.x1 - r.y1 < d1)
            r.x1 = r.y1 + d1;
        else if (r.x1 - r.y1 >= d2)
            r.y1 = r.x1 - d2 + 1;

        if (r.x2 - r.y2 < d1)
            r.y2 = r.x2 - d1;
        else if (r.x2 - r.y2 >= d2)
            r.x2 = r.y2 + d2 - 1;
    }

    // Compute intersected area of (already shrinked) rectangle with band
    //
    // R parity (DiagonalBand::intersected_area in misha/src/DiagonalBand.h):
    //   n = x1(y2) - x1 = (y2 + d1) - x1
    // The triangle to subtract sits above the d1 diagonal; its width on the
    // top edge (y = y2) is the distance from the rect's left edge to where the
    // d1 line crosses y2 -- hence y2, not y1. Using y1 (the old pymisha
    // formula) collapsed the subtraction on near-diagonal contact bins and
    // over-reported weighted.sum by ~3x on the diagonal.
    int64_t intersected_area(const Rectangle &r) const {
        int64_t a = r.area();

        // subtract the area of the triangle above d1
        if (r.x1 - r.y2 + 1 < d1) {
            int64_t n = (r.y2 + d1) - r.x1;
            a -= (n * n - n) >> 1;
        }

        // subtract the area of the triangle below d2
        if (r.x2 - r.y1 > d2) {
            int64_t n = r.x2 - (r.y1 + d2);
            a -= (n * n + n) >> 1;
        }

        return a;
    }
};

// -------------------------------------------------------------------
// Query result structures
// -------------------------------------------------------------------

struct QueryStat {
    int64_t occupied_area;   // NaN-valued objects included
    double  weighted_sum;
    double  min_val;
    double  max_val;
    int64_t nan_area;        // the part of occupied_area whose value is NaN

    QueryStat() : occupied_area(0), weighted_sum(0.0),
                  min_val(std::numeric_limits<double>::max()),
                  max_val(-std::numeric_limits<double>::max()), nan_area(0) {}
};

struct QueryObjects {
    std::vector<uint64_t> ids;
    std::vector<int64_t>  x1s, y1s, x2s, y2s;
    std::vector<float>    vals;
};

// -------------------------------------------------------------------
// Read-ahead of the chunks of a mapped file
// -------------------------------------------------------------------

// A tree is read through a mapping that the kernel is told not to read ahead of
// (MADV_RANDOM), so a page that is not in the page cache costs a round trip to
// the disk or the file server. The nodes and the objects of a subtree of about
// 160 KB lie together, in a chunk. The first time a walk enters a chunk, the
// kernel is asked for the pages of the whole chunk (MADV_WILLNEED), as R misha
// reads chunks whole. While a walk that reads every chunk goes on from one chunk
// to the next in the file, the chunks after them are asked for too, up to as many
// bytes as it has read so far and at most WINDOW: a query of a region asks for
// little beyond it. PYMISHA_DISABLE_READAHEAD=1 turns the read-ahead off.
class ChunkPages {
public:
    // Most chunks written with the default chunk size are smaller than this
    static constexpr int64_t CHUNK = 256 << 10;
    static constexpr int64_t WINDOW = 16 << 20;
    // Asked for in units of 16 KB, a multiple of the page of the systems in use
    static constexpr int PAGE_BITS = 14;

    // The tree is bytes [offset, offset + len) of the mapping that starts at base
    void open(const uint8_t *base, size_t offset, size_t len);

    // The whole tree was read into the page cache: nothing more is asked for
    void close() { m_base = nullptr; }

    // Asks for the pages of the chunk at fpos, whose size is not known yet
    void ask_chunk(int64_t fpos) {
        if (m_base && !is_set(m_entered, page_of(fpos)))
            ask(fpos, fpos + CHUNK);
    }
    // Asks for the first pages of the chunk at fpos, which hold its header
    void ask_header(int64_t fpos) {
        if (m_base && !is_set(m_entered, page_of(fpos)))
            ask(fpos, fpos + 16);
    }
    // The walk enters the chunk at fpos; all: it reads every chunk around it
    void enter(int64_t fpos, bool all) {
        if (m_base && !is_set(m_entered, page_of(fpos)))
            enter_first(fpos, all);
    }

private:
    const uint8_t        *m_base{nullptr};    // null: no read-ahead
    int64_t               m_offset{0};
    int64_t               m_len{0};
    std::vector<uint64_t> m_entered;          // by unit: a chunk that starts there was entered
    std::vector<uint64_t> m_asked;            // by unit: asked for
    // the run of chunks read one after another: it was asked for up to m_run_end;
    // and the last chunk entered away from it
    int64_t               m_run_start{0}, m_run_end{0}, m_run_bytes{0};
    int64_t               m_away{-1};

    size_t page_of(int64_t fpos) const { return (size_t)((m_offset + fpos) >> PAGE_BITS); }
    static bool is_set(const std::vector<uint64_t> &bits, size_t i) {
        return i >> 6 >= bits.size() || (bits[i >> 6] >> (i & 63) & 1);
    }
    void ask(int64_t from, int64_t to);
    void enter_first(int64_t fpos, bool all);
};

// The bytes of a tree, from the signature of its file on
struct FileView {
    const char *buf;
    size_t      len;
    ChunkPages *pages{nullptr};   // the read-ahead of a mapped file

    FileView(const char *_buf, size_t _len, ChunkPages *_pages = nullptr) : buf(_buf), len(_len), pages(_pages) {}
};

// -------------------------------------------------------------------
// Core query functions
// -------------------------------------------------------------------

// Parse the file header after the signature.
// Returns: num_objs, root_chunk_fpos
// The signature (int32_t at offset 0) should already be read by the caller.
// buffer starts at the signature.
// Every offset read from a 2D track file is checked against its length: a
// truncated or corrupt file is an error, not a read past the mapping.
inline void need_bytes(size_t len, int64_t off, size_t n) {
    if (off < 0 || (uint64_t)off > len || n > len - (uint64_t)off)
        TGLError("Truncated or corrupt 2D track file: %zu bytes needed at offset %lld of %zu",
                 n, (long long)off, len);
}

inline void parse_header(const char *buf, size_t len,
                         uint64_t &num_objs, int64_t &root_chunk_fpos) {
    // After int32 signature (4 bytes): uint64 num_objs, int64 root_chunk_fpos
    need_bytes(len, 0, 12);
    memcpy(&num_objs, buf + 4, sizeof(uint64_t));
    if (num_objs > 0) {
        need_bytes(len, 12, 8);
        memcpy(&root_chunk_fpos, buf + 12, sizeof(int64_t));
    } else {
        root_chunk_fpos = 0;
    }
}

// Get the top_node_offset from a chunk header.
// Chunk format: [int64 chunk_size] [int64 top_node_offset] [data...]
inline int64_t get_chunk_top_node_offset(const FileView &file, int64_t chunk_fpos) {
    need_bytes(file.len, chunk_fpos, 16);
    int64_t top_node_offset;
    memcpy(&top_node_offset, file.buf + chunk_fpos + 8, sizeof(int64_t));
    return top_node_offset;
}

// -------------------------------------------------------------------
// Stat query (no band)
// -------------------------------------------------------------------
void query_stats_node(const FileView &file, int64_t chunk_fpos, int64_t node_offset,
                      bool is_points,
                      const Rectangle &query,
                      QueryStat &stat,
                      int depth);

// Stat query (with band)
void query_stats_node_band(const FileView &file, int64_t chunk_fpos, int64_t node_offset,
                           bool is_points,
                           const Rectangle &query,
                           const DiagonalBand &band,
                           QueryStat &stat,
                           int depth);

// Object query (no band)
void query_objects_node(const FileView &file, int64_t chunk_fpos, int64_t node_offset,
                        bool is_points,
                        const Rectangle &query,
                        std::unordered_set<uint64_t> &seen_ids,
                        QueryObjects &result,
                        int depth);

// Object query (with band)
void query_objects_node_band(const FileView &file, int64_t chunk_fpos, int64_t node_offset,
                             bool is_points,
                             const Rectangle &query,
                             const DiagonalBand &band,
                             std::unordered_set<uint64_t> &seen_ids,
                             QueryObjects &result,
                             int depth);

// -------------------------------------------------------------------
// Top-level query API
// -------------------------------------------------------------------

// Query stats for a rectangle. band can be nullptr for no band filtering.
QueryStat query_stats(const FileView &file, bool is_points,
                      int64_t root_chunk_fpos,
                      int64_t qx1, int64_t qy1, int64_t qx2, int64_t qy2,
                      const DiagonalBand *band = nullptr);

// Query objects intersecting a rectangle. band can be nullptr.
//
// The tree is walked depth first, the kids of a node in quad order, into
// every node whose arena meets the rectangle; each object that meets it is
// returned once, at the first leaf of the walk that holds it.
QueryObjects query_objects(const FileView &file, bool is_points,
                           int64_t root_chunk_fpos,
                           int64_t qx1, int64_t qy1, int64_t qx2, int64_t qy2,
                           const DiagonalBand *band = nullptr);

// Calls f(val) for each object query_objects returns, in its order, without
// keeping the objects.
void for_each_object_value(const FileView &file, bool is_points,
                           int64_t root_chunk_fpos,
                           int64_t qx1, int64_t qy1, int64_t qx2, int64_t qy2,
                           const DiagonalBand *band,
                           const std::function<void(float)> &f);

// Whether any object meets the rectangle.
bool any_object(const FileView &file, bool is_points, int64_t root_chunk_fpos, const Rectangle &query);

// The arena of the root node: the rectangle the tree was built over.
Rectangle root_arena(const FileView &file, int64_t root_chunk_fpos);

// The leaves of the tree of a chromosome pair that hold the objects which meet a
// region, the cells of any of a set of disjoint rectangles (the scope) that lie in
// a band, one after another, so that a scan of the objects keeps none of them.
//
// The leaves come in the order of a walk of the whole tree, depth first and the
// quads of a node in order. Every writer (StatQuadTree::insert of R misha and of
// pymisha, StatQuadTreeCachedSerializer, the Python QuadTree) builds the tree of a
// pair over an arena, splits the arena of a node at its middle into four quads
// that partition it, and stores an object in exactly the leaves whose arenas it
// meets. So the first leaf of the whole walk that holds an object O, first(O), is
// known from arenas alone: a leaf is first(O) if O meets none of the quads that
// come before the leaf's own path (is_first). An object that lies inside the arena
// of a leaf is held by that leaf only, as every point is.
//
// begin() makes the walk visit the leaves whose arenas meet the region and also
// first(O) of each rectangle O that meets the region. Such a rectangle gives rows
// at first(O), where the whole walk meets it first, even when that leaf lies off
// the region. It is found ahead by a walk of the edges of the region: O holds a
// cell a of the region and a cell b of first(O), which is not in the region; on a
// path of adjacent cells of O from a to b, the last cell in the region has a
// neighbour outside of it, so its leaf is not one whose cells and their neighbours
// all lie in one interval of the scope and in the band. Only the other leaves are
// walked for it (is_inner).
class ObjectWalk {
public:
    // The current leaf
    struct LeafView {
        Rectangle   arena;
        const char *objs;       // PointObj or RectObj
        uint32_t    num_objs;
        int64_t     inside;     // the scope interval that holds the whole arena, or -1
        bool        in_band;    // the band holds the whole arena
    };

    // Walks the leaves of the region of scope and band (null: no band) in a tree
    // whose root arena is the chromosome pair.
    void begin(const FileView &file, bool is_points, int64_t root_chunk_fpos,
               const std::vector<Rectangle> &scope, const DiagonalBand *band);

    // Walks every leaf whose arena meets pair: is_first() cannot be used.
    void begin_all(const FileView &file, bool is_points, int64_t root_chunk_fpos, const Rectangle &pair);

    // Moves to the next leaf that holds objects; false if none is left.
    bool next_leaf();

    const LeafView &leaf() const { return m_leaf; }

    // Whether the current leaf is the first one that holds obj, an object of it.
    bool is_first(const Rectangle &obj) const;

private:
    struct Cell { int64_t x, y; };

    // An internal node on the path from the root to the current leaf
    struct Frame {
        const Node *node;
        int64_t     chunk;
        size_t      idx_begin, idx_end;       // of m_idx: the scope intervals that meet its arena
        size_t      cells_begin, cells_end;   // of m_cells: the cells in its arena
        int64_t     inside;                   // as in LeafView
        bool        in_band;
        uint8_t     kids;                     // a bit for each quad to visit
        int8_t      quad;                     // the quad visited last
    };

    FileView               m_file{nullptr, 0};
    bool                   m_is_points{false};
    int64_t                m_root{0};
    Rectangle              m_root_arena{};
    std::vector<Rectangle> m_scope;
    DiagonalBand           m_band;
    bool                   m_all{false};      // begin_all
    bool                   m_edges{false};    // the walk of the edges of the region
    std::vector<Frame>     m_path;
    std::vector<uint32_t>  m_idx;
    std::vector<Cell>      m_cells;           // a cell of each leaf to visit off the region
    size_t                 m_leaf_scope{0};   // m_idx from here on: the intervals that meet the leaf
    LeafView               m_leaf{};
    bool                   m_at_root{false};

    bool in_region(const Rectangle &arena, size_t idx_begin, size_t idx_end) const;
    bool is_inner(const Rectangle &arena, size_t idx_begin, size_t idx_end) const;
    bool to_visit(const Rectangle &arena, const Frame &parent) const;
    bool visit(int64_t chunk, int64_t kid_ptr, const Frame *parent);
    void start(std::vector<Cell> cells, bool edges);
    void find_first_leaf(const Rectangle &obj, std::vector<Cell> &cells, Rectangle &last_arena) const;
};

// Calls f(piece, val) for each object that meets band: a point once; a rectangle once per leaf it
// is stored in, cut to the leaf's arena, so that its pieces partition it (get_stat sums over the
// same pieces). Subtrees whose arena misses the band are not read.
void for_each_band_piece(const FileView &file, bool is_points,
                         int64_t root_chunk_fpos,
                         const DiagonalBand &band,
                         const std::function<void(const Rectangle &, float)> &f);

// A point of a POINTS tree
struct PointHit {
    int64_t x, y;
    float   val;
};

// Appends the points of a POINTS tree inside [qx1, qx2) x [qy1, qy2) to out, in the order of the
// tree. The quadrants of a node do not overlap and a point is a 1 x 1 cell, so a point is stored in
// one leaf only: unlike query_objects, no point is met twice, and none is looked up in a set of ids.
void query_points(const FileView &file, int64_t root_chunk_fpos,
                  int64_t qx1, int64_t qy1, int64_t qx2, int64_t qy2,
                  std::vector<PointHit> &out);

// -------------------------------------------------------------------
// Batch stats query — process N rectangles in a single C++ call
// -------------------------------------------------------------------

struct BatchQueryStats {
    std::vector<int64_t> occupied_area;
    std::vector<double>  weighted_sum;
    std::vector<double>  min_val;
    std::vector<double>  max_val;
    std::vector<int64_t> nan_area;

    void resize(size_t n) {
        occupied_area.resize(n, 0);
        weighted_sum.resize(n, 0.0);
        min_val.resize(n, std::numeric_limits<double>::quiet_NaN());
        max_val.resize(n, std::numeric_limits<double>::quiet_NaN());
        nan_area.resize(n, 0);
    }
};

// Query stats for N rectangles in batch.
// rects is an N×4 array of int64_t (qx1, qy1, qx2, qy2 per row, row-major).
// band can be nullptr for no band filtering.
BatchQueryStats query_stats_batch(const FileView &file, bool is_points,
                                  int64_t root_chunk_fpos,
                                  const int64_t *rects, size_t n,
                                  const DiagonalBand *band = nullptr);

} // namespace quadtree

#endif /* QUADTREEREADER_H_ */
