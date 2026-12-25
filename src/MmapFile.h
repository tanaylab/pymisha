/*
 * MmapFile.h
 *
 * RAII wrapper for memory-mapped file I/O.
 * Provides a clean interface for mmap-based reads. Read-ahead is driven by
 * MADV_SEQUENTIAL alone — MAP_POPULATE forces synchronous page-in of the
 * entire mapped file on every mmap call, which is catastrophic for the
 * common workload of re-mmapping a per-chrom track file at every chromosome
 * transition (R misha #96).
 *
 * Usage:
 *   MmapFile mf;
 *   if (mf.open("/path/to/file", true)) {
 *       const float *data = reinterpret_cast<const float*>(mf.data() + offset);
 *       // ... use data ...
 *   }
 *   // automatically unmapped on destruction
 */

#ifndef MMAP_FILE_H
#define MMAP_FILE_H

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdint>
#include <cstddef>
#include <string>

#include "FileClock.h"

// What tells a file from another one put at its path since: its device, inode and size, and the
// times of its last modification and status change (a write or a rename changes them).
//
// A change made within the same tick of the file system's clock as the last one before the stamp
// was taken leaves the times as they are, so a stamp tells nothing about later changes while its
// times are within SETTLE_NS of when it was taken (settled()), by the clock of the file system
// (FileClock): what was read then is to be read again.
struct FileStamp {
    static constexpr int64_t SETTLE_NS = 2000000000;   // above the 1 s of the coarsest clocks in use

    int64_t dev{0}, ino{0}, size{-1}, mtime{0}, ctime{0};
    int64_t taken{0};   // when the stamp was read (this host's clock)

    bool settled() const {
        const int64_t changed = mtime > ctime ? mtime : ctime;
        return changed + SETTLE_NS < taken + FileClock::ahead_ns(dev, changed, taken);
    }

    bool operator==(const FileStamp &o) const {
        return dev == o.dev && ino == o.ino && size == o.size && mtime == o.mtime && ctime == o.ctime;
    }

    void set(const struct stat &st) {
#ifdef __APPLE__
        const struct timespec &mt = st.st_mtimespec, &ct = st.st_ctimespec;
#else
        const struct timespec &mt = st.st_mtim, &ct = st.st_ctim;
#endif
        dev = st.st_dev;
        ino = st.st_ino;
        size = st.st_size;
        mtime = (int64_t)mt.tv_sec * 1000000000 + mt.tv_nsec;
        ctime = (int64_t)ct.tv_sec * 1000000000 + ct.tv_nsec;
        taken = FileClock::now_ns();
    }

    // false if there is no such file
    bool read(const std::string &path) {
        struct stat st;
        if (stat(path.c_str(), &st))
            return false;
        set(st);
        return true;
    }
};

class MmapFile {
public:
    MmapFile() : m_data(nullptr), m_size(0), m_fd(-1) {}
    ~MmapFile() { close(); }

    // Non-copyable
    MmapFile(const MmapFile&) = delete;
    MmapFile& operator=(const MmapFile&) = delete;

    // Moveable
    MmapFile(MmapFile&& other) noexcept
        : m_data(other.m_data), m_size(other.m_size), m_fd(other.m_fd) {
        other.m_data = nullptr;
        other.m_size = 0;
        other.m_fd = -1;
    }

    MmapFile& operator=(MmapFile&& other) noexcept {
        if (this != &other) {
            close();
            m_data = other.m_data;
            m_size = other.m_size;
            m_fd = other.m_fd;
            other.m_data = nullptr;
            other.m_size = 0;
            other.m_fd = -1;
        }
        return *this;
    }

    bool open(const std::string &path, bool sequential = false) {
        m_fd = ::open(path.c_str(), O_RDONLY);
        if (m_fd < 0) return false;
        struct stat st;
        if (fstat(m_fd, &st) < 0) { ::close(m_fd); m_fd = -1; return false; }
        m_size = st.st_size;
        m_stamp.set(st);
        if (m_size == 0) { ::close(m_fd); m_fd = -1; return true; }
        int flags = MAP_PRIVATE;
        m_data = static_cast<uint8_t*>(mmap(nullptr, m_size, PROT_READ, flags, m_fd, 0));
        if (m_data == MAP_FAILED) { m_data = nullptr; ::close(m_fd); m_fd = -1; return false; }
        ::close(m_fd); m_fd = -1;  // fd not needed after mmap (naryn pattern)
        madvise(m_data, m_size, sequential ? MADV_SEQUENTIAL : MADV_RANDOM);
        return true;
    }

    void close() {
        if (m_data) { munmap(m_data, m_size); m_data = nullptr; }
        if (m_fd >= 0) { ::close(m_fd); m_fd = -1; }
        m_size = 0;
    }

    bool is_open() const { return m_data != nullptr; }
    const uint8_t* data() const { return m_data; }
    size_t size() const { return m_size; }
    // the stamp of the file when it was opened
    const FileStamp &stamp() const { return m_stamp; }

    template<typename T>
    const T& read_at(size_t offset) const {
        return *reinterpret_cast<const T*>(m_data + offset);
    }

    const uint8_t* range(size_t offset, size_t len) const {
        return m_data + offset;
    }

private:
    uint8_t* m_data;
    size_t m_size;
    int m_fd;
    FileStamp m_stamp;
};

#endif // MMAP_FILE_H
