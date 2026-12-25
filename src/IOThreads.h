/*
 * IOThreads.h
 *
 * Calls that each wait for a file server (a stat, the listing of a directory), made by several
 * threads: on a network file system the time of many such calls is the sum of their waits.
 */

#ifndef IOTHREADS_H_
#define IOTHREADS_H_

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

// Calls work(i) for each i below n: by several threads, up to 16, when there are at least
// 2 * per_thread of them, in this thread otherwise. work must not touch Python objects. The first
// exception a call throws is thrown again once the threads have ended, and the calls not started
// by then are not made.
template <class Work> void for_each_on_io_threads(size_t n, size_t per_thread, const Work &work) {
    const unsigned nthreads = (unsigned)std::min<size_t>(16, n / per_thread);
    if (nthreads <= 1) {
        for (size_t i = 0; i < n; ++i)
            work(i);
        return;
    }
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::exception_ptr error;
    std::mutex error_mutex;
    auto run = [&]() {
        try {
            for (;;) {
                const size_t i = next.fetch_add(1);
                if (i >= n || failed)
                    return;
                work(i);
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!error)
                error = std::current_exception();
            failed = true;
        }
    };
    std::vector<std::thread> threads;
    try {
        for (unsigned i = 1; i < nthreads; ++i)
            threads.emplace_back(run);
    } catch (...) {
        // fewer threads, as many as could be started
    }
    run();
    for (auto &t : threads)
        t.join();
    if (error)
        std::rethrow_exception(error);
}

#endif /* IOTHREADS_H_ */
