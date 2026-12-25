/*
 * FileClock.cpp
 *
 * See FileClock.h.
 */

#include "FileClock.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <deque>
#include <map>
#include <mutex>
#include <random>

#include <fcntl.h>
#include <pthread.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

namespace FileClock {

namespace {

const int64_t DAY_NS = 86400 * (int64_t)1000000000;
const std::chrono::minutes MEASURE_AGAIN(10);
const size_t MAX_ROOTS = 8;     // databases remembered on a file system, the last opened first

std::atomic<int64_t> g_shift_ns{0};

struct Clock {
    std::deque<std::string> roots;
    bool measured{false};
    std::chrono::steady_clock::time_point at;   // when it was measured
    int64_t ahead{0};
};

std::mutex g_mutex;

// (never destroyed: a thread may ask while the process exits)
std::map<int64_t, Clock> &clocks()
{
    static std::map<int64_t, Clock> *map = new std::map<int64_t, Clock>;
    return *map;
}

void before_fork() { g_mutex.lock(); }
void after_fork() { g_mutex.unlock(); }

}  // namespace

int64_t now_ns()
{
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (int64_t)ts.tv_sec * 1000000000 + ts.tv_nsec + g_shift_ns.load(std::memory_order_relaxed);
}

void set_test_shift(int64_t ns)
{
    std::lock_guard<std::mutex> lock(g_mutex);
    g_shift_ns = ns;
    for (auto &clock : clocks())
        clock.second.measured = false;
}

bool measure(const std::string &path, int64_t &ahead)
{
    const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666);
    if (fd < 0)
        return false;
    close(fd);
    struct stat st;
    const bool made = stat(path.c_str(), &st) == 0;
    const int64_t now = now_ns();
    unlink(path.c_str());
    if (made) {
#ifdef __APPLE__
        const struct timespec &mtime = st.st_mtimespec;
#else
        const struct timespec &mtime = st.st_mtim;
#endif
        ahead = (int64_t)mtime.tv_sec * 1000000000 + mtime.tv_nsec - now;
    }
    return made;
}

void add_database(const std::string &root)
{
    struct stat st;
    if (stat(root.c_str(), &st))
        return;
    std::lock_guard<std::mutex> lock(g_mutex);
    std::deque<std::string> &roots = clocks()[(int64_t)st.st_dev].roots;
    const auto it = std::find(roots.begin(), roots.end(), root);
    if (it != roots.end())
        roots.erase(it);
    roots.push_front(root);
    if (roots.size() > MAX_ROOTS)
        roots.pop_back();
}

int64_t ahead_ns(int64_t dev, int64_t changed, int64_t taken)
{
    if (changed + DAY_NS < taken)
        return 0;
    std::lock_guard<std::mutex> lock(g_mutex);
    const auto it = clocks().find(dev);
    if (it == clocks().end())
        return 0;
    Clock &clock = it->second;
    const auto now = std::chrono::steady_clock::now();
    if (!clock.measured || now - clock.at > MEASURE_AGAIN) {
        clock.measured = true;
        clock.at = now;
        clock.ahead = 0;
        char host[256] = "";
        gethostname(host, sizeof(host) - 1);
        // (named as the file with which the lock of .db.cache measures it)
        const std::string name = std::string("/.db.cache.lock.clock.") + host + "-" + std::to_string(getpid()) + "-" +
            std::to_string(std::random_device{}());
        for (const std::string &root : clock.roots) {
            if (measure(root + name, clock.ahead))
                break;
        }
    }
    return clock.ahead;
}

void register_fork_handlers() { pthread_atfork(before_fork, after_fork, after_fork); }

}  // namespace FileClock
