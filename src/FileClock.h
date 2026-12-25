/*
 * FileClock.h
 *
 * The clocks of the file systems that databases are on. The times of a file on a network file
 * system are those of the server's clock, which may be ahead of this host's, or behind it, by
 * minutes: how long ago a file changed is only told by the server's clock.
 */

#ifndef FILECLOCK_H_
#define FILECLOCK_H_

#include <cstdint>
#include <string>

namespace FileClock {

// This host's clock, in ns since the epoch
int64_t now_ns();
// For tests: shifts this host's clock by ns against those of the file systems
void set_test_shift(int64_t ns);

// How far the clock of a file system is ahead of this host's, at least (by the time that making a
// file takes, less): the modification time of the file path, made for the purpose and removed at
// once, less this host's time after that. False if the file cannot be made.
bool measure(const std::string &path, int64_t &ahead);

// The database at root is open: a file is made in it to measure the clock of its file system, when
// that is asked for
void add_database(const std::string &root);

// How far the clock of file system dev is ahead of this host's, to tell how long before `taken`, a
// time of this host's clock, a file last changed at `changed` did. It is measured when it is
// first asked for a file that changed within a day (or after `taken`: a clock that is ahead), and
// again after 10 minutes, since either clock may be set. 0 for a file that changed long ago, which
// needs no file made, and where the clock is not known: no open database is on dev, or none that
// can be written.
int64_t ahead_ns(int64_t dev, int64_t changed, int64_t taken);

// At module init, before the handlers of GenomeTrackFixedBin (whose lock is held while this one's
// is taken): a fork holds the lock across
void register_fork_handlers();

}  // namespace FileClock

#endif /* FILECLOCK_H_ */
