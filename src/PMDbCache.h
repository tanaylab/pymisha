/*
 * PMDbCache.h
 *
 * The cache of a database's track and interval-set names that R misha keeps in <groot>/.db.cache
 * (R misha's db-cache.R), read and written as R misha 5.16.0 and later do, so that the two
 * packages can share a database and its cache. pymisha also writes <groot>/.db.cache.stamps,
 * which tells whether the names in .db.cache are still those a scan of tracks/ gives.
 *
 * R misha uses a database's .db.cache unless the cache is marked dirty: by a flag file per mark,
 * <groot>/.db.cache.dirty.<token>, or by <groot>/.db.cache.dirty, the single flag of earlier
 * versions. A change made by hand leaves no mark, so R misha lists the names in the cache until
 * gdb.reload(). pymisha uses the cache only when, in addition, .db.cache.stamps shows that the
 * names are those of the last scan pymisha made and that no directory the scan listed has
 * changed since: a change made by hand, by R misha or by another pymisha session gives a rescan.
 *
 * .db.cache holds the names R misha's own scan finds (gfind_tracks_n_intervals), which R misha
 * sessions list. pymisha's scan also lists a few that R misha's does not (a <name>.track
 * directory whose name has a dot, <name>.interv2d) and leaves out a few it does (a <name>.track
 * that is not a directory, a <name>.interv that is neither a file nor a directory); a database
 * where the two differ gets no stamps, and so a rescan at each open. So does a database with a
 * directory under tracks/ on another file system than its root (tracks/ itself, or a directory
 * of tracks, linked from elsewhere): the stamps are timed by the clock of the root's file system.
 */

#ifndef PMDBCACHE_H_
#define PMDBCACHE_H_

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace DbCache {

// The names of the tracks and of the interval sets of a database, relative to its tracks/
struct Names {
    std::vector<std::string> tracks;
    std::vector<std::string> intervs;
};

// What a scan of a tracks/ directory read that its names depend on: every directory it listed
// (by its path relative to tracks/, "" for tracks/ itself, and its stamp then), and what every
// symbolic link it followed led to. A file added, removed or renamed in a directory changes the
// directory's stamp; the target of a link can change without its directory changing.
struct ScanStamps {
    enum LinkType { MISSING = 0, DIR = 1, REG = 2, OTHER = 3 };

    struct Dir {
        std::string rel;
        int64_t ino, size, mtime, ctime;
        int64_t dev;   // the file system (not written in the stamps: only one is vouched for)
    };
    struct Link {
        std::string rel;
        int type;
    };

    std::vector<Dir> dirs;
    std::vector<Link> links;
    // false when a directory could not be listed in full, or the stamps cannot vouch for the names
    bool usable{true};
};

// The hidden name in the same directory that a writer builds the file path in before renaming it
// into place, as _gdb_staging_name() in Python gives it: .<name>.tmp.<host>-<pid>.<random>
std::string staging_name(const std::string &path);

// R's serialize() of list(tracks, intervals), as R misha writes .db.cache (XDR, format version 2)
std::string serialize_names(const Names &names);

// The first two elements of an R-serialized list of character vectors (XDR, format version 2 or
// 3), as .db.cache holds them. False if the data is not one.
bool parse_names(const std::string &data, Names &names);

// Whether the cache of the database at root is marked dirty (R misha's .gdb.cache_is_dirty)
bool is_dirty(const std::string &root);

// The names of the database at root from its .db.cache, when they can be used: the cache is not
// marked dirty, and its .db.cache.stamps shows that the names are those the last scan found and
// that nothing they depend on has changed since (ScanStamps). False otherwise.
bool read(const std::string &root, Names &names);

// The names `scan` finds in the database at root: those pymisha lists, put in `names`, and those
// R misha's scan finds, written to its .db.cache, as R misha's .gdb.cache_rescan does. Its own
// dirty flag is set before the scan so that no other session writes into the cache meanwhile, and
// the scan is written (with its stamps, .db.cache.stamps, if the two lists are the same) only if
// that flag is still there, under the cache's lock; then the flags that were there before the
// scan are removed. A rescan that cannot take the lock to write removes its own flag and leaves
// the cache as it was. Nothing is written to a database root that cannot be written.
void rescan(const std::string &root, const std::function<void(Names &listed, Names &r_listed, ScanStamps &)> &scan,
            Names &names);

}  // namespace DbCache

#endif /* PMDBCACHE_H_ */
