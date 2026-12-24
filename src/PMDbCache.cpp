/*
 * PMDbCache.cpp
 *
 * R misha's .db.cache of a database's track and interval-set names, and the stamps pymisha keeps
 * beside it (PMDbCache.h). The flags, the lock and the writes follow R misha's db-cache.R
 * (.gdb.cache_mark_dirty, .gdb.cache_lock, .gdb.cache_rescan, .gdb.cache_write_file).
 */

#include <algorithm>
#include <atomic>
#include <climits>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <fcntl.h>
#include <memory>
#include <random>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <thread>
#include <unistd.h>

#include "MmapFile.h"
#include "PMDb.h"
#include "PMDbCache.h"

namespace DbCache {
namespace {

const char *const CACHE_FILE = ".db.cache";
const char *const STAMPS_FILE = ".db.cache.stamps";
const char *const DIRTY_FILE = ".db.cache.dirty";
const char *const LOCK_FILE = ".db.cache.lock";
const char *const STAMPS_HEADER = "pymisha .db.cache stamps 1";

// R misha's .gdb.cache_lock: the time a writer waits for the lock, and the age of a lock left by
// a holder that was killed
const int64_t LOCK_WAIT_NS = 5000000000LL;
const int64_t LOCK_STALE_NS = 30000000000LL;

// R's serialize() (R's serialize.c): type codes, the attribute bit of the flags, and the
// encoding bits of a CHARSXP (the flags' levels, from bit 12)
const int VECSXP = 19, STRSXP = 16, CHARSXP = 9;
const int HAS_ATTR_BIT = 1 << 9;
const int BYTES_MASK = 1 << 1, LATIN1_MASK = 1 << 2, UTF8_MASK = 1 << 3, ASCII_MASK = 1 << 6;
// the R version that wrote the data and the oldest that reads it (2.3.0: format version 2)
const int WRITER_R_VERSION = 0x00040301, READER_R_VERSION = 0x00020300;

std::string path_of(const std::string &root, const std::string &name) { return root + "/" + name; }

// (for tests: a shift of this host's clock against the file system's, as between a client and a
// file server whose clocks disagree)
std::atomic<int64_t> g_clock_shift_ns{0};

int64_t now_ns()
{
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (int64_t)ts.tv_sec * 1000000000 + ts.tv_nsec + g_clock_shift_ns.load();
}

int64_t mtime_ns(const struct stat &st)
{
    FileStamp stamp;
    stamp.set(st);
    return stamp.mtime;
}

bool exists(const std::string &path)
{
    struct stat st;
    return stat(path.c_str(), &st) == 0;
}

bool writable(const std::string &dir) { return access(dir.c_str(), W_OK) == 0; }

// The whole of a file; false if it cannot be read
bool read_file(const std::string &path, std::string &data)
{
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return false;
    data.clear();
    struct stat st;
    if (fstat(fd, &st) == 0 && st.st_size > 0)
        data.reserve(st.st_size);
    char buf[1 << 16];
    for (;;) {
        ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR)
                continue;
            close(fd);
            return false;
        }
        if (n == 0)
            break;
        data.append(buf, n);
    }
    close(fd);
    return true;
}

// Writes data to path, a new file if `exclusive` (it must not exist) and in place otherwise.
// False if it was not written in full; a new file that was not is removed.
bool write_file(const std::string &path, const std::string &data, bool exclusive)
{
    int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_CLOEXEC | (exclusive ? O_EXCL : O_TRUNC), 0666);
    if (fd < 0)
        return false;
    size_t done = 0;
    bool ok = true;
    while (done < data.size()) {
        ssize_t n = ::write(fd, data.data() + done, data.size() - done);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            ok = false;
            break;
        }
        done += n;
    }
    if (close(fd) != 0)
        ok = false;
    if (!ok && exclusive)
        unlink(path.c_str());
    return ok;
}

// Puts data at path through a temporary file of this writer's renamed over it, so that a reader
// finds the old file or the new one in full
bool replace_file(const std::string &path, const std::string &data);

// The lines of a file as R's readLines() gives them; false if it cannot be read
bool read_lines(const std::string &path, std::vector<std::string> &lines)
{
    std::string data;
    if (!read_file(path, data))
        return false;
    lines.clear();
    size_t start = 0;
    while (start < data.size()) {
        size_t nl = data.find('\n', start);
        if (nl == std::string::npos) {
            lines.push_back(data.substr(start));
            break;
        }
        lines.push_back(data.substr(start, nl - start));
        start = nl + 1;
    }
    return true;
}

// R misha's .gdb.host_tag(): the host's name up to its first dot, with every character other
// than a letter, a digit or _ as _
std::string host_tag()
{
    struct utsname u;
    std::string node = uname(&u) == 0 ? u.nodename : "";
    node = node.substr(0, node.find('.'));
    for (char &c : node) {
        if (!isalnum((unsigned char)c) && c != '_')
            c = '_';
    }
    return node.empty() ? "unknown" : node;
}

std::string random_hex()
{
    static std::mt19937_64 rng((uint64_t)std::random_device{}() ^ (uint64_t)now_ns() ^ ((uint64_t)getpid() << 32));
    char buf[17];
    snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)rng());
    return buf;
}

bool replace_file(const std::string &path, const std::string &data)
{
    const std::string tmp = path + ".tmp." + std::to_string(getpid()) + "." + random_hex();
    if (!write_file(tmp, data, true))
        return false;
    if (rename(tmp.c_str(), path.c_str()) != 0) {
        unlink(tmp.c_str());
        return false;
    }
    return true;
}

// format(Sys.time(), "%Y-%m-%d %H:%M:%OS6"), what R misha writes in a dirty flag
std::string timestamp()
{
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    struct tm tm;
    localtime_r(&ts.tv_sec, &tm);
    char buf[64];
    size_t n = strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tm);
    snprintf(buf + n, sizeof(buf) - n, ".%06ld", (long)(ts.tv_nsec / 1000));
    return buf;
}

// R misha's .gdb.cache_dirty_files(): <root>/.db.cache.dirty and every <root>/.db.cache.dirty.<token>
std::vector<std::string> dirty_files(const std::string &root)
{
    std::vector<std::string> res;
    std::unique_ptr<DIR, int (*)(DIR *)> dir(opendir(root.c_str()), closedir);
    if (!dir)
        return res;
    const size_t len = strlen(DIRTY_FILE);
    while (struct dirent *entry = readdir(dir.get())) {
        const char *name = entry->d_name;
        if (strncmp(name, DIRTY_FILE, len) != 0)
            continue;
        const char *rest = name + len;
        if (*rest == '\0' || (rest[0] == '.' && rest[1] != '\0'))
            res.push_back(path_of(root, name));
    }
    return res;
}

// R misha's .gdb.cache_mark_dirty(): marks the cache dirty with a flag of this mark's own,
// <root>/.db.cache.dirty.<token>, and with `legacy` also <root>/.db.cache.dirty (the flag earlier
// versions read), which holds the token. Returns the token, empty if the flag was not written.
std::string mark_dirty(const std::string &root, bool legacy)
{
    if (!writable(root))
        return "";
    const std::string token = host_tag() + "-" + std::to_string(getpid()) + "-" + random_hex();
    if (!write_file(path_of(root, std::string(DIRTY_FILE) + "." + token), timestamp() + "\n", false))
        return "";
    if (legacy)
        write_file(path_of(root, DIRTY_FILE), token + "\n", false);
    return token;
}

// R misha's .gdb.cache_clear_dirty(): removes the flag this session made with `token`
void clear_dirty(const std::string &root, const std::string &token)
{
    if (!token.empty())
        unlink(path_of(root, std::string(DIRTY_FILE) + "." + token).c_str());
}

// R misha's .gdb.cache_break_lock(): breaks the lock at path, judged stale by its modification
// time `mtime`. It is renamed to a name of its own, then removed if it is still the lock that was
// judged stale (the same modification time and holder), or else put back.
bool break_lock(const std::string &path, int64_t mtime)
{
    std::vector<std::string> held;
    const bool has_held = read_lines(path, held);
    const std::string moved = path + ".stale." + random_hex();
    if (rename(path.c_str(), moved.c_str()) != 0)
        return false;
    struct stat st;
    std::vector<std::string> held_now;
    const bool same = stat(moved.c_str(), &st) == 0 && mtime_ns(st) == mtime &&
        (!has_held || (read_lines(moved, held_now) && held_now == held));
    if (!same && !exists(path) && rename(moved.c_str(), path.c_str()) == 0)
        return false;
    unlink(moved.c_str());
    return true;
}

// How far the clock of the file system that holds root is ahead of this host's: the modification
// time of a file made there for the purpose (and removed at once) less this host's time. False if
// no file can be made there.
bool fs_clock_offset(const std::string &root, int64_t &offset)
{
    const std::string path =
        path_of(root, std::string(LOCK_FILE) + ".clock." + host_tag() + "-" + std::to_string(getpid()) + "-" + random_hex());
    int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666);
    if (fd < 0)
        return false;
    close(fd);
    struct stat st;
    const bool made = stat(path.c_str(), &st) == 0;
    const int64_t now = now_ns();
    unlink(path.c_str());
    if (made)
        offset = mtime_ns(st) - now;
    return made;
}

// R misha's .gdb.cache_lock(): the lock of the cache, <root>/.db.cache.lock, created exclusively
// and holding its holder's token; one older than LOCK_STALE_NS is broken. Returns the token, empty
// if the lock was not taken within LOCK_WAIT_NS or cannot be made (a root that cannot be written).
// The age of a lock is its modification time against the time of its own file system, by the
// clock of the file server (R misha takes this host's clock, which may disagree with it by more
// than LOCK_STALE_NS: a lock left by a killed holder would be kept, or a live one broken).
std::string take_lock(const std::string &root)
{
    const std::string path = path_of(root, LOCK_FILE);
    const std::string token = host_tag() + " " + std::to_string(getpid()) + " " + random_hex();
    const int64_t deadline = now_ns() + LOCK_WAIT_NS;
    std::mt19937 rng((unsigned)now_ns());
    std::uniform_int_distribution<int> pause_us(5000, 30000);
    // the file system's clock less this host's, read when a lock is first found held (this
    // host's clock when it cannot be read)
    bool clock_read = false;
    int64_t clock_offset = 0;
    for (;;) {
        int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
        if (fd >= 0) {
            const std::string line = token + "\n";
            const bool written = ::write(fd, line.data(), line.size()) == (ssize_t)line.size();
            const bool closed = close(fd) == 0;
            if (written && closed)
                return token;
            unlink(path.c_str());
            return "";
        }
        struct stat st;
        const bool held = stat(path.c_str(), &st) == 0;
        if (!held && !writable(root))
            return "";
        if (held && !clock_read) {
            clock_read = true;
            if (!fs_clock_offset(root, clock_offset))
                clock_offset = 0;
        }
        const bool broken = held && now_ns() + clock_offset - mtime_ns(st) > LOCK_STALE_NS && break_lock(path, mtime_ns(st));
        if (now_ns() > deadline)
            return "";
        if (!broken)
            usleep(pause_us(rng));
    }
}

// R misha's .gdb.cache_unlock(): releases the lock if it is still this holder's. False if it is
// not: it was broken meanwhile, and another writer may have written the cache too.
bool release_lock(const std::string &root, const std::string &token)
{
    const std::string path = path_of(root, LOCK_FILE);
    std::vector<std::string> held;
    if (!read_lines(path, held) || held.size() != 1 || held[0] != token)
        return false;
    unlink(path.c_str());
    return true;
}

// The lock of a cache, released (if held) when it goes out of scope
struct Lock {
    std::string root, token;

    explicit Lock(const std::string &root_) : root(root_) {}
    ~Lock() { release(); }

    bool take() { token = take_lock(root); return !token.empty(); }
    bool held() const { return !token.empty(); }
    // false if the lock was held and is not this holder's any more
    bool release()
    {
        if (token.empty())
            return true;
        const bool was_held = release_lock(root, token);
        token.clear();
        return was_held;
    }
};

// ------------------------------------------------------------------------------------------
// R's serialize() of list(tracks, intervals)

void put_int(std::string &out, int32_t v)
{
    const uint32_t u = (uint32_t)v;
    const char b[4] = {(char)(u >> 24), (char)(u >> 16), (char)(u >> 8), (char)u};
    out.append(b, 4);
}

struct Cursor {
    const unsigned char *p, *end;

    bool get(int32_t &v)
    {
        if (end - p < 4)
            return false;
        v = (int32_t)(((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3]);
        p += 4;
        return true;
    }

    bool skip(int64_t n)
    {
        if (n < 0 || end - p < n)
            return false;
        p += n;
        return true;
    }
};

// A character vector without attributes and without NA, in UTF-8 (or ASCII)
bool get_strings(Cursor &c, std::vector<std::string> &out)
{
    int32_t flags, n;
    if (!c.get(flags) || !c.get(n) || (flags & 0xff) != STRSXP || (flags & HAS_ATTR_BIT) || n < 0)
        return false;
    out.clear();
    // (each string takes at least 8 bytes: a count read from a corrupt file reserves no more)
    out.reserve(std::min<int64_t>(n, (c.end - c.p) / 8));
    for (int32_t i = 0; i < n; ++i) {
        int32_t f, len;
        if (!c.get(f) || !c.get(len) || (f & 0xff) != CHARSXP || len < 0 || c.end - c.p < len)
            return false;
        if ((f >> 12) & (BYTES_MASK | LATIN1_MASK))
            return false;
        out.emplace_back(reinterpret_cast<const char *>(c.p), (size_t)len);
        c.p += len;
    }
    return true;
}

// ------------------------------------------------------------------------------------------
// .db.cache.stamps

// FNV-1a, then a finalizer that spreads its bits (splitmix64)
uint64_t name_hash(const std::string &s)
{
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
}

// A digest of a list of names that does not depend on their order
uint64_t digest(const std::vector<std::string> &names)
{
    uint64_t h = 0;
    for (const auto &s : names)
        h += name_hash(s);
    return h;
}

// The text of .db.cache.stamps for the scan that found names; empty if its stamps tell nothing
// or a path cannot be written on a line. Every change to a directory sets its ctime to the time
// of the file system's clock (that of the server, on a network file system), which nothing can set
// back (unlike the mtime, which a copy that keeps times sets to that of the original). But a
// directory's stamp tells nothing about later changes when it changed within the tick of that
// clock it was read in: a change made later in the same tick leaves its times as they are. So
// every directory has to have last changed FileStamp::SETTLE_NS (above the coarsest tick in use)
// before `before`, a time of that clock before the scan began, read on the file system before_dev
// (the database root's). A directory on another file system (tracks/ or a directory of tracks
// linked from elsewhere) has another clock, which may disagree with that one by more than that:
// its stamps cannot be vouched for, and the database is scanned at each open.
std::string stamps_text(const Names &names, const ScanStamps &stamps, int64_t before, int64_t before_dev)
{
    if (!stamps.usable)
        return "";
    for (const auto &d : stamps.dirs) {
        if (d.dev != before_dev || d.ctime + FileStamp::SETTLE_NS >= before)
            return "";
    }
    std::string text = std::string(STAMPS_HEADER) + "\n";
    char buf[128];
    snprintf(buf, sizeof(buf), "tracks %zu %llu\nintervals %zu %llu\n", names.tracks.size(),
             (unsigned long long)digest(names.tracks), names.intervs.size(), (unsigned long long)digest(names.intervs));
    text += buf;
    for (const auto &d : stamps.dirs) {
        if (d.rel.find('\n') != std::string::npos)
            return "";
        snprintf(buf, sizeof(buf), "D %lld %lld %lld %lld ", (long long)d.ino, (long long)d.size, (long long)d.mtime,
                 (long long)d.ctime);
        text += buf;
        text += d.rel;
        text += '\n';
    }
    for (const auto &l : stamps.links) {
        if (l.rel.find('\n') != std::string::npos)
            return "";
        snprintf(buf, sizeof(buf), "L %d ", l.type);
        text += buf;
        text += l.rel;
        text += '\n';
    }
    return text;
}

// What one line of .db.cache.stamps says to look at again: a directory and its stamp, or a link
// and what it led to
struct Check {
    std::string path;
    bool dir;
    int64_t ino, size, mtime, ctime;
    int type;
};

// Reads fields of integers separated by single spaces from the start of `line`; the position
// after the last one's space, std::string::npos if the line does not start so
size_t read_fields(const std::string &line, size_t pos, int count, long long *out)
{
    for (int i = 0; i < count; ++i) {
        if (pos >= line.size())
            return std::string::npos;
        const char *start = line.c_str() + pos;
        char *end;
        errno = 0;
        out[i] = strtoll(start, &end, 10);
        if (end == start || errno || *end != ' ')
            return std::string::npos;
        pos += (end - start) + 1;
    }
    return pos;
}

// The checks the stamps in text give for the database whose tracks/ is tracks_dir, if they are
// those of the scan that found `names`; false otherwise
bool parse_stamps(const std::string &text, const std::string &tracks_dir, const Names &names, std::vector<Check> &checks)
{
    std::vector<std::string> lines;
    size_t start = 0;
    while (start < text.size()) {
        size_t nl = text.find('\n', start);
        if (nl == std::string::npos)
            return false;   // a truncated file
        lines.push_back(text.substr(start, nl - start));
        start = nl + 1;
    }
    if (lines.size() < 3 || lines[0] != STAMPS_HEADER)
        return false;
    char buf[128];
    snprintf(buf, sizeof(buf), "tracks %zu %llu", names.tracks.size(), (unsigned long long)digest(names.tracks));
    if (lines[1] != buf)
        return false;
    snprintf(buf, sizeof(buf), "intervals %zu %llu", names.intervs.size(), (unsigned long long)digest(names.intervs));
    if (lines[2] != buf)
        return false;

    checks.clear();
    checks.reserve(lines.size() - 3);
    for (size_t i = 3; i < lines.size(); ++i) {
        const std::string &line = lines[i];
        if (line.size() < 2 || line[1] != ' ')
            return false;
        Check c;
        long long f[4];
        size_t pos;
        if (line[0] == 'D') {
            if ((pos = read_fields(line, 2, 4, f)) == std::string::npos)
                return false;
            c.dir = true;
            c.ino = f[0];
            c.size = f[1];
            c.mtime = f[2];
            c.ctime = f[3];
            c.type = ScanStamps::DIR;
        } else if (line[0] == 'L') {
            if ((pos = read_fields(line, 2, 1, f)) == std::string::npos)
                return false;
            c.dir = false;
            c.ino = c.size = c.mtime = c.ctime = 0;
            c.type = (int)f[0];
        } else
            return false;
        const std::string rel = line.substr(pos);
        c.path = rel.empty() ? tracks_dir : tracks_dir + "/" + rel;
        checks.push_back(std::move(c));
    }
    return true;
}

// Whether what a check looks at is as the scan saw it. A directory is opened, as the scan opens it,
// and not only looked up: a network file system may answer a stat() from attributes it cached a
// while ago, and an open() of a directory makes it ask the server (close-to-open consistency).
bool check_one(const Check &c)
{
    struct stat st;
    if (c.dir) {
        const int fd = open(c.path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        bool found;
        if (fd >= 0) {
            found = fstat(fd, &st) == 0;
            close(fd);
        } else {
            // (one the scan could not read either: EACCES)
            found = errno == EACCES && stat(c.path.c_str(), &st) == 0;
        }
        if (!found || !S_ISDIR(st.st_mode))
            return false;
        FileStamp stamp;
        stamp.set(st);
        return stamp.ino == c.ino && stamp.size == c.size && stamp.mtime == c.mtime && stamp.ctime == c.ctime;
    }
    const bool found = stat(c.path.c_str(), &st) == 0;
    const int type = !found ? ScanStamps::MISSING : S_ISDIR(st.st_mode) ? ScanStamps::DIR
        : S_ISREG(st.st_mode) ? ScanStamps::REG : ScanStamps::OTHER;
    return type == c.type;
}

// Whether every check holds. A large database is looked at by several threads: on a network file
// system each look waits for the server.
bool check_all(const std::vector<Check> &checks)
{
    const size_t n = checks.size();
    const size_t chunk = 64;
    const unsigned nthreads = (unsigned)std::min<size_t>(16, n / chunk);
    if (nthreads <= 1) {
        for (const auto &c : checks) {
            if (!check_one(c))
                return false;
        }
        return true;
    }
    std::atomic<bool> ok{true};
    std::atomic<size_t> next{0};
    auto work = [&]() {
        try {
            for (;;) {
                const size_t b = next.fetch_add(chunk);
                if (b >= n || !ok)
                    return;
                const size_t e = std::min(n, b + chunk);
                for (size_t i = b; i < e; ++i) {
                    if (!check_one(checks[i])) {
                        ok = false;
                        return;
                    }
                }
            }
        } catch (...) {
            ok = false;
        }
    };
    std::vector<std::thread> threads;
    try {
        for (unsigned i = 1; i < nthreads; ++i)
            threads.emplace_back(work);
    } catch (...) {
        // fewer threads, as many as could be started
    }
    work();
    for (auto &t : threads)
        t.join();
    return ok;
}

// Sorted by their bytes, without duplicates
void normalize(std::vector<std::string> &names)
{
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());
}

// Whether a list holds the names of b (normalized), in any order
bool same_names(std::vector<std::string> a, const std::vector<std::string> &b)
{
    if (a.size() != b.size())
        return false;
    normalize(a);
    return a == b;
}

// Puts names (normalized) in <root>/.db.cache, sorted as R misha sorts them (r_collate_sort),
// unless it holds them already (in any order): a temporary file renamed over it (R misha's
// .gdb.cache_write_file)
bool write_names(const std::string &root, const Names &names)
{
    const std::string path = path_of(root, CACHE_FILE);
    std::string data;
    Names cached;
    if (read_file(path, data) && parse_names(data, cached) && same_names(cached.tracks, names.tracks) &&
        same_names(cached.intervs, names.intervs))
        return true;
    Names sorted(names);
    r_collate_sort(sorted.tracks);
    r_collate_sort(sorted.intervs);
    return replace_file(path, serialize_names(sorted));
}

// Puts the stamps of the scan that found names in <root>/.db.cache.stamps (stamps_text); removes
// the file when they tell nothing
void write_stamps(const std::string &root, const Names &names, const ScanStamps &stamps, int64_t before,
                  int64_t before_dev)
{
    const std::string path = path_of(root, STAMPS_FILE);
    const std::string text = stamps_text(names, stamps, before, before_dev);
    if (text.empty()) {
        unlink(path.c_str());
        return;
    }
    std::string now;
    if (read_file(path, now) && now == text)
        return;
    replace_file(path, text);
}

}  // namespace

std::string serialize_names(const Names &names)
{
    size_t size = 2 + 3 * 4 + 2 * 4;
    for (const auto *v : {&names.tracks, &names.intervs}) {
        size += 2 * 4;
        for (const auto &s : *v)
            size += 2 * 4 + s.size();
    }
    std::string out;
    out.reserve(size);
    out.append("X\n", 2);
    put_int(out, 2);
    put_int(out, WRITER_R_VERSION);
    put_int(out, READER_R_VERSION);
    put_int(out, VECSXP);
    put_int(out, 2);
    for (const auto *v : {&names.tracks, &names.intervs}) {
        put_int(out, STRSXP);
        put_int(out, (int32_t)v->size());
        for (const auto &s : *v) {
            const bool ascii = std::all_of(s.begin(), s.end(), [](char ch) { return (unsigned char)ch < 128; });
            put_int(out, CHARSXP | ((ascii ? ASCII_MASK : UTF8_MASK) << 12));
            put_int(out, (int32_t)s.size());
            out.append(s);
        }
    }
    return out;
}

bool parse_names(const std::string &data, Names &names)
{
    if (data.size() < 2 || data[0] != 'X' || data[1] != '\n')
        return false;
    Cursor c{reinterpret_cast<const unsigned char *>(data.data()) + 2,
             reinterpret_cast<const unsigned char *>(data.data()) + data.size()};
    int32_t version, writer, reader;
    if (!c.get(version) || (version != 2 && version != 3) || !c.get(writer) || !c.get(reader))
        return false;
    if (version == 3) {
        int32_t len;
        if (!c.get(len) || !c.skip(len))
            return false;
    }
    int32_t flags, n;
    if (!c.get(flags) || !c.get(n) || (flags & 0xff) != VECSXP || n < 2)
        return false;
    return get_strings(c, names.tracks) && get_strings(c, names.intervs);
}

void set_test_clock_shift(int64_t ns) { g_clock_shift_ns = ns; }

bool is_dirty(const std::string &root) { return !dirty_files(root).empty(); }

bool read(const std::string &root, Names &names)
{
    try {
        if (is_dirty(root))
            return false;
        std::string data, text;
        Names cached;
        std::vector<Check> checks;
        if (!read_file(path_of(root, CACHE_FILE), data) || !parse_names(data, cached))
            return false;
        if (!read_file(path_of(root, STAMPS_FILE), text) || !parse_stamps(text, root + "/tracks", cached, checks))
            return false;
        if (!check_all(checks))
            return false;
        names = std::move(cached);
        return true;
    } catch (const std::bad_alloc &) {
        throw;
    } catch (...) {
        return false;
    }
}

void rescan(const std::string &root, const std::function<void(Names &, Names &, ScanStamps &)> &scan, Names &names)
{
    const std::string legacy = path_of(root, DIRTY_FILE);
    Lock lock(root);
    std::string token;
    std::vector<std::string> seen;
    // the legacy flag as it was before the scan: removed after it only if no mark rewrote it
    // meanwhile; one that cannot be read is removed as earlier versions did
    enum { LEGACY_NONE, LEGACY_UNREADABLE, LEGACY_READ } legacy_state = LEGACY_NONE;
    std::vector<std::string> legacy_seen;
    if (writable(root)) {
        lock.take();
        seen = dirty_files(root);
        if (std::find(seen.begin(), seen.end(), legacy) != seen.end())
            legacy_state = read_lines(legacy, legacy_seen) ? LEGACY_READ : LEGACY_UNREADABLE;
        token = mark_dirty(root, false);
        if (lock.held() && !lock.release())
            mark_dirty(root, true);
    }
    // the time the flag was written by the file system's clock, before the scan, and that file
    // system (stamps_text)
    int64_t before = INT64_MIN, before_dev = -1;
    struct stat st;
    if (!token.empty() && stat(path_of(root, std::string(DIRTY_FILE) + "." + token).c_str(), &st) == 0) {
        before = mtime_ns(st);
        before_dev = (int64_t)st.st_dev;
    }

    ScanStamps stamps;
    Names r_names;
    names = Names();
    scan(names, r_names, stamps);
    normalize(names.tracks);
    normalize(names.intervs);
    normalize(r_names.tracks);
    normalize(r_names.intervs);
    // (stamps vouch for the names in .db.cache, so only for a scan that lists those)
    if (names.tracks != r_names.tracks || names.intervs != r_names.intervs)
        stamps.usable = false;

    if (token.empty())
        return;
    // A rescan that cannot take the lock to write removes its own flag and leaves the cache as it
    // was: a writer that found the cache dirty during the scan left a flag of its own, and the
    // flags there were before the scan stay. (R misha's rescan leaves its flag, for the next
    // session to rescan; with many sessions opening a database at once, those that waited for the
    // lock in vain would leave it dirty for all of them.)
    if (!lock.take()) {
        clear_dirty(root, token);
        return;
    }
    // the scan is written only if no rescan that started after it removed its flag (and wrote a
    // newer scan)
    if (exists(path_of(root, std::string(DIRTY_FILE) + "." + token)) && write_names(root, r_names)) {
        write_stamps(root, r_names, stamps, before, before_dev);
        for (const auto &f : seen) {
            if (f != legacy)
                unlink(f.c_str());
        }
        std::vector<std::string> legacy_now;
        if (legacy_state == LEGACY_UNREADABLE ||
            (legacy_state == LEGACY_READ && read_lines(legacy, legacy_now) && legacy_now == legacy_seen))
            unlink(legacy.c_str());
        clear_dirty(root, token);
    }
    if (!lock.release())
        mark_dirty(root, true);
}

}  // namespace DbCache
