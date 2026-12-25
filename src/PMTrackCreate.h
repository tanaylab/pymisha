#ifndef PMTRACKCREATE_H_
#define PMTRACKCREATE_H_

#include <functional>
#include <string>
#include <vector>

#include <Python.h>

#include "GInterval.h"

class PMTrackExprScanner;

namespace pymisha_track_create {

// Writes the files of the new track track_name from the scan of scanner (prepared) over the scope
// intervals, as gtrack_create writes them: a dense track of the scanner's bins, or a sparse one of its
// intervals; value(scanner) is the value of the scanner's current interval. func names the calling
// pymisha function in the records of the multitasking logger. With binsize > 0, a scan that is not one
// of bins of that size writes nothing and returns false.
bool create_by_scan(const std::string &track_name, PMTrackExprScanner &scanner, const std::vector<GInterval> &intervals,
                    PyObject *py_config, const char *func, int64_t binsize,
                    const std::function<float(PMTrackExprScanner &)> &value);

// The intervals of a data frame of chrom, start and end, as pm_track_create_expr reads its scope
void scope_intervals(PyObject *py_intervals, std::vector<GInterval> &intervals);

}

#endif /* PMTRACKCREATE_H_ */
