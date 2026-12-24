#ifndef TRACKIMPORT_H_
#define TRACKIMPORT_H_

#include <cstdint>
#include <string>

#include "pymisha.h"
#include "GenomeChromKey.h"
#include "UnknownChroms.h"

// The readers of gtrack_import (PMWigImport.cpp): each passes the records of a file to a RecordSink as it
// reads them and holds a block of the file at a time, so the memory does not depend on the file's size.

// Takes the records of an imported file. Those of a chromosome come together, sorted by start (then by
// end) and within the chromosome; the chromosomes come in any order.
class RecordSink {
public:
    virtual ~RecordSink() {}
    virtual void add(int chromid, int64_t start, int64_t end, float value) = 0;
};

// What a reader found in a file besides the records it passed on
struct ImportReport {
    UnknownChroms unknown;          // chromosomes the database does not have
    uint64_t      num_matched{0};   // chromosomes it has
    uint64_t      num_clipped{0};   // records past the end of their chromosome: clipped to it, or
    uint64_t      num_dropped{0};   // dropped (starting at or past it)
    std::string   first_clipped;    // the first of those in the file

    // A text file that breaks the rules of WIG / bedGraph. Once one of these is set, no more records
    // are passed on.
    std::string   not_wig;          // not a WIG / bedGraph file: why. The reader stops there.
    std::string   error;            // records that are empty, overlap or are out of order
    int           bad_chromid{-1};  // the first record of a WIG step section that is not an interval
    int64_t       bad_start{0};
    int64_t       bad_end{0};

    bool failed() const { return !not_wig.empty() || !error.empty() || bad_chromid >= 0; }
    // Every chromosome the file names is missing from the database
    bool no_chrom_matched() const { return !num_matched && !unknown.empty(); }
};

// Reads the WIG / bedGraph text of stream, a Python binary file object (its read() is called). name is
// what messages call the file.
void read_wig(PyObject *stream, const char *name, const GenomeChromKey &chromkey, RecordSink &sink, ImportReport &report);

// Reads a bigWig file. Its errors are thrown (see BigWig.h).
void read_bigwig(const char *path, const GenomeChromKey &chromkey, RecordSink &sink, ImportReport &report);

// Raises the pending Python exception as the exception of the call
[[noreturn]] void throw_py_error();

// The chromosomes and the clipped records of report as entries of a dict: see pm_parse_bigwig(). false
// (with a Python exception) on error.
bool report_to_dict(PyObject *dict, const ImportReport &report);

#endif /* TRACKIMPORT_H_ */
