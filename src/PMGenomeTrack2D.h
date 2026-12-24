/*
 * PMGenomeTrack2D.h
 *
 * Wrapper that opens a 2D track for one chrom-pair at a time and forwards
 * stats / object queries to the quadtree namespace. Holds at most one open
 * mmap; switching pairs releases the previous mapping.
 *
 * Supports three storage layouts (in priority order):
 *   1. Indexed: track.dat + track.idx (single concatenated file).
 *   2. Per-pair file with pymisha name (e.g. "1-2").
 *   3. Per-pair file with R misha name (e.g. "chr1-chr2").
 *
 * Note on indexed pair access: TrackIndex2D gives us (offset, length)
 * into track.dat. We compute root_chunk_fpos relative to the start of
 * the pair slice (a bytes() copy), and pass that buffer to the quadtree
 * query functions.
 */

#ifndef PMGENOMETRACK2D_H_
#define PMGENOMETRACK2D_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "GenomeTrack.h"
#include "MmapFile.h"
#include "QuadTreeReader.h"
#include "StreamPercentiler.h"

class TrackIndex2D;
struct Track2DPairEntry;

class PMGenomeTrack2D {
public:
    // Pair-lookup result for the most recent set_chrom_pair() call.
    enum LookupState {
        LOOKUP_NOT_ATTEMPTED, // set_chrom_pair() has not yet been called for this pair
        LOOKUP_FOUND,         // pair was opened; num_objs may be 0 (empty pair) or >0
        LOOKUP_ABSENT,        // pair is genuinely missing from the track (no index entry, no per-pair file)
        LOOKUP_OPEN_FAILED,   // a candidate file existed but failed to open / parse - HARD ERROR for the next caller
    };

    PMGenomeTrack2D();
    ~PMGenomeTrack2D();

    // Initialize the wrapper for a given physical track name.
    // Throws TGLException on:
    //   - unknown track,
    //   - non-2D track,
    //   - non-RECTS/POINTS track type.
    void init(const std::string &track_name);

    // Switch to a different chrom-pair. Releases the previous mapping.
    // Returns true if the pair has data (num_objs > 0), false otherwise.
    // After a false return all query_* calls are no-ops.
    bool set_chrom_pair(int chromid1, int chromid2);

    // Whether the underlying track stores POINTS (vs RECTS).
    bool is_points() const { return m_is_points; }

    // Number of objects in the currently-open pair (0 if no pair open).
    uint64_t num_objs() const { return m_num_objs; }

    // Result of the most recent set_chrom_pair() lookup.
    LookupState lookup_state() const { return m_lookup_state; }

    // Batch stats query for N rectangles on the currently-open pair.
    // `rects` is an N*4 array of int64 in (qx1, qy1, qx2, qy2) order.
    // Returns a BatchQueryStats sized N (all zeros if no pair open).
    quadtree::BatchQueryStats query_stats_batch(const int64_t *rects, size_t n,
                                                const quadtree::DiagonalBand *band) const;

    // Read the currently-open pair's bytes once, sequentially, into the page cache that backs
    // the mapping. The queries read ahead a chunk of the tree at a time (quadtree::ChunkPages); a
    // sweep over most of a pair is faster on NFS after this. With threads > 1 the pair is read as that
    // many consecutive parts at once, which a network file system serves several times faster.
    void prefetch(unsigned threads = 1) const;

    // Query objects intersecting (qx1, qy1, qx2, qy2) on the currently-open pair.
    // Returns an empty QueryObjects if no pair is open or num_objs == 0.
    quadtree::QueryObjects query_objects(int64_t qx1, int64_t qy1,
                                         int64_t qx2, int64_t qy2,
                                         const quadtree::DiagonalBand *band) const;

    // The quantile of the values of the objects query_objects returns, each object once, NaN
    // values skipped; NaN if none is left. Computed by sp, which is reset first: exact up to its
    // sample size, beyond that estimated from a random sample, as the 1D quantile is.
    float quantile(int64_t qx1, int64_t qy1, int64_t qx2, int64_t qy2,
                   const quadtree::DiagonalBand *band, double percentile,
                   StreamPercentiler<float> &sp) const;

    // The currently-open pair's tree, valid until the next pair is opened, and the position of
    // its root chunk, for a quadtree::ObjectWalk. A pair with objects must be open.
    quadtree::FileView tree() const { return view(); }
    int64_t root_chunk_fpos() const { return m_root_chunk_fpos; }

    // The arena of the root node of the currently-open pair's tree: the
    // rectangle the writer built it over. False if no pair with objects is open.
    bool root_arena(quadtree::Rectangle &arena) const;

    // Calls f(piece, val) for each object of the currently-open pair that meets band, a rectangle
    // in the pieces the quadtree's leaves cut it into (quadtree::for_each_band_piece). Nothing if
    // no pair is open.
    void for_each_band_piece(const quadtree::DiagonalBand &band,
                             const std::function<void(const quadtree::Rectangle &, float)> &f) const;

    // Whether the track is COMPUTED (its statistics are not those of its stored objects).
    bool is_computed() const { return m_is_computed; }

    // Appends the points inside [qx1, qx2) x [qy1, qy2) of the currently-open pair of a POINTS
    // track to out (quadtree::query_points). Nothing if no pair is open or num_objs == 0.
    void query_points(int64_t qx1, int64_t qy1, int64_t qx2, int64_t qy2,
                      std::vector<quadtree::PointHit> &out) const;

    // Track name (for diagnostics).
    const std::string &track_name() const { return m_track_name; }

private:
    std::string                  m_track_name;
    std::string                  m_track_path;
    bool                         m_is_points{false};
    bool                         m_is_computed{false};

    // Indexed-format index (may be nullptr if the track is per-pair).
    std::shared_ptr<TrackIndex2D> m_index;

    // The mmap that backs m_cur_buf. For the indexed format this is a single
    // mmap of track.dat that lives for the lifetime of the PMGenomeTrack2D
    // (or until close_pair() is called). For per-pair format it is a mmap
    // of that one file and gets reopened on each pair switch.
    MmapFile m_mmap;
    std::string m_cur_path;    // the file behind m_cur_buf
    size_t      m_cur_offset{0};   // m_cur_buf's offset in it

    // The read-ahead of the chunks of the pair's tree, a state of the reads and not of the track
    mutable quadtree::ChunkPages m_pages;

    quadtree::FileView view() const {
        return {reinterpret_cast<const char *>(m_cur_buf), m_cur_len, &m_pages};
    }

    // Currently-open pair state.
    const uint8_t *m_cur_buf{nullptr};
    size_t         m_cur_len{0};
    uint64_t       m_num_objs{0};
    int64_t        m_root_chunk_fpos{0};
    int            m_cur_chromid1{-1};
    int            m_cur_chromid2{-1};
    LookupState    m_lookup_state{LOOKUP_NOT_ATTEMPTED};

    // Try opening the pair from the indexed format given a resolved entry.
    // Returns true on success.
    bool try_open_indexed(const Track2DPairEntry &entry);

    // Try opening the pair from a per-pair file.
    // Returns 0 if no per-pair file exists, 1 if it opened OK,
    // -1 if a candidate file existed but failed to mmap / parse.
    int try_open_per_pair(int chromid1, int chromid2);

    // Parse the (signature, num_objs, root_chunk_fpos) header that lives
    // at the start of every pair buffer.
    // Returns true on success, false if signature is unrecognized.
    bool parse_pair_header(const uint8_t *buf, size_t len);

    // Release any open pair.
    void close_pair();
};

#endif /* PMGENOMETRACK2D_H_ */
