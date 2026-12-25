// The WIG / bedGraph and bigWig readers of gtrack_import (TrackImport.h).
//
// pm_is_bigwig / pm_parse_bigwig / pm_parse_bigbed: misha's native bigWig and bigBed reader (BigWig.cpp).

#include "pymisha.h"
#include "BigWig.h"
#include "PMDb.h"
#include "TrackImport.h"

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

// PMStubs.cpp
extern void convert_py_intervals(PyObject *py_intervals, std::vector<GInterval> &intervals);
extern void intervals_sort(std::vector<GInterval> &intervals);
extern void intervals_unify_overlaps(std::vector<GInterval> &intervals, bool merge_touching);

namespace {

enum Mode { MODE_NONE, MODE_FIXED, MODE_VAR };

// The text is not that of a WIG / bedGraph file
struct NotWig {
    std::string msg;
};

[[noreturn, gnu::format(printf, 1, 2)]] void not_wig(const char *fmt, ...)
{
    char buf[1000];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    throw NotWig{buf};
}

// Parse "k=v" tokens in a fixedStep/variableStep declaration line into the
// requested keys. Unknown keys are ignored. Throws NotWig on parse error.
struct StepDecl {
    std::string chrom;
    int64_t start = -1;
    int64_t step = 1;
    int64_t span = 1;
    bool has_chrom = false;
    bool has_start = false;
};

bool starts_with_ci(const char *s, const char *prefix)
{
    while (*prefix) {
        if (!*s) return false;
        char a = (char)::tolower((unsigned char)*s);
        char b = (char)::tolower((unsigned char)*prefix);
        if (a != b) return false;
        ++s; ++prefix;
    }
    return true;
}

void parse_kv_args(const char *line, size_t header_skip, StepDecl &decl,
                   const char *kind, long long lineno, const char *path)
{
    const char *p = line + header_skip;
    while (*p) {
        // skip whitespace
        while (*p && isspace((unsigned char)*p)) ++p;
        if (!*p) break;
        const char *k_begin = p;
        while (*p && *p != '=' && !isspace((unsigned char)*p)) ++p;
        if (*p != '=') {
            // bare token, skip
            continue;
        }
        std::string key(k_begin, p - k_begin);
        ++p; // skip '='
        const char *v_begin = p;
        while (*p && !isspace((unsigned char)*p)) ++p;
        std::string val(v_begin, p - v_begin);

        // Case-insensitive key match
        for (auto &c : key) c = (char)::tolower((unsigned char)c);
        if (key == "chrom") { decl.chrom = val; decl.has_chrom = true; }
        else if (key == "start") {
            char *endp = nullptr;
            long long n = strtoll(val.c_str(), &endp, 10);
            if (*endp || n < 1) not_wig("Malformed %s line at %s:%lld - invalid start=%s",
                                         kind, path, lineno, val.c_str());
            decl.start = (int64_t)n;
            decl.has_start = true;
        }
        else if (key == "step") {
            char *endp = nullptr;
            long long n = strtoll(val.c_str(), &endp, 10);
            if (*endp) not_wig("Malformed %s line at %s:%lld - invalid step=%s",
                               kind, path, lineno, val.c_str());
            decl.step = (int64_t)n;
        }
        else if (key == "span") {
            char *endp = nullptr;
            long long n = strtoll(val.c_str(), &endp, 10);
            if (*endp) not_wig("Malformed %s line at %s:%lld - invalid span=%s",
                               kind, path, lineno, val.c_str());
            decl.span = (int64_t)n;
        }
        // other keys ignored
    }
}

// Strip leading whitespace and return true if line is blank or a comment / header.
// A coordinate as R's Wig::str2coord reads it: an integer >= base, made 0-based.
// (Parsing it as a double let "nan" through as INT64_MIN and "0.9" as 0.)
int64_t wig_coord(const char *str, int64_t base, const char *what, const char *path, long long lineno)
{
    char *endp = nullptr;
    long long c = strtoll(str, &endp, 10);
    if (endp == str || *endp || c < base)
        not_wig("Cannot parse %s at %s:%lld - '%s'", what, path, lineno, str);
    return (int64_t)c - base;
}

// a + b for a, b >= 0, capped at INT64_MAX (R's Wig.cpp add_capped): a record that far is past
// the chromosome end and dropped
inline int64_t add_capped(int64_t a, int64_t b)
{
    return b > INT64_MAX - a ? INT64_MAX : a + b;
}

bool is_skip_line(const char *line)
{
    while (*line && isspace((unsigned char)*line)) ++line;
    if (!*line) return true;
    if (*line == '#') return true;
    if (starts_with_ci(line, "track")) {
        // require following whitespace or end-of-line to avoid skipping a chrom
        // named "track..."
        const char *p = line + 5;
        return (!*p || isspace((unsigned char)*p));
    }
    if (starts_with_ci(line, "browser")) {
        const char *p = line + 7;
        return (!*p || isspace((unsigned char)*p));
    }
    return false;
}

// Split line by whitespace into up to max_tokens null-terminated cstrs.
// Returns the token count. Tokens point into `buf` which is mutated in-place.
size_t split_ws(char *buf, char *out_tokens[], size_t max_tokens)
{
    size_t n = 0;
    char *p = buf;
    while (*p && n < max_tokens) {
        while (*p && isspace((unsigned char)*p)) *p++ = '\0';
        if (!*p) break;
        out_tokens[n++] = p;
        while (*p && !isspace((unsigned char)*p)) ++p;
        if (*p) *p++ = '\0';
    }
    return n;
}

// The lines of a Python binary file object, read a block at a time
class LineReader {
public:
    LineReader(PyObject *stream, const char *path) : m_stream(stream), m_path(path) {}

    // The next line, NUL-terminated in place without its line end; nullptr past the last one
    char *next()
    {
        while (1) {
            char *start = m_buf.data() + m_pos;
            char *nl = m_scan < m_end ? (char *)memchr(m_buf.data() + m_scan, '\n', m_end - m_scan) : nullptr;
            char *line_end;

            if (nl) {
                m_pos = m_scan = nl + 1 - m_buf.data();
                line_end = nl;
            } else {
                m_scan = m_end;
                if (!m_eof) {
                    fill();
                    continue;
                }
                if (m_pos == m_end)
                    return nullptr;
                line_end = m_buf.data() + m_end;   // the last line of the file has no newline
                m_pos = m_end;
            }
            while (line_end > start && (line_end[-1] == '\n' || line_end[-1] == '\r'))
                --line_end;
            *line_end = '\0';
            return start;
        }
    }

private:
    static constexpr Py_ssize_t BLOCK_SIZE = 1 << 20;

    PyObject         *m_stream;
    const char       *m_path;
    std::vector<char> m_buf;
    size_t            m_pos{0};    // the first byte not returned yet
    size_t            m_scan{0};   // where the search for the next newline goes on
    size_t            m_end{0};
    bool              m_eof{false};

    void fill()
    {
        check_interrupt();

        PMPY block(PyObject_CallMethod(m_stream, "read", "n", BLOCK_SIZE), true);
        char *data;
        Py_ssize_t size;

        if (!block || PyBytes_AsStringAndSize(block, &data, &size) < 0)
            throw_py_error();
        // a write that failed on a network file system leaves a stretch of them; a line that starts
        // with one would be taken for an empty line
        if (memchr(data, 0, size))
            not_wig("Invalid format of WIG file %s: it has NUL bytes", m_path);

        // the partial line goes to the front; one byte stays free for the NUL of the last line
        size_t left = m_end - m_pos;
        memmove(m_buf.data(), m_buf.data() + m_pos, left);
        if (m_buf.size() < left + size + 1)
            m_buf.resize(left + size + 1);
        memcpy(m_buf.data() + left, data, size);
        m_scan -= m_pos;
        m_pos = 0;
        m_end = left + size;
        m_eof = !size;
    }
};

// strtod(). A plain decimal number of at most 2^53 without its point, with at most 22 digits after it, is
// read here: it is the quotient of two integers that a double holds exactly, so it is rounded once, as
// strtod() rounds it.
double parse_double(const char *str, char **endp)
{
    static const double POW10[] = { 1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
                                    1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22 };
    const char *p = str;
    bool neg = *p == '-';
    uint64_t mantissa = 0;
    int num_digits = 0, num_decimals = 0;

    if (*p == '-' || *p == '+')
        ++p;
    for (; *p >= '0' && *p <= '9'; ++p, ++num_digits)
        mantissa = mantissa * 10 + (*p - '0');
    if (*p == '.') {
        for (++p; *p >= '0' && *p <= '9'; ++p, ++num_digits, ++num_decimals)
            mantissa = mantissa * 10 + (*p - '0');
    }
    if (*p || !num_digits || num_digits > 19 || mantissa > (uint64_t)1 << 53)
        return strtod(str, endp);
    *endp = (char *)p;
    double v = (double)mantissa / POW10[num_decimals];
    return neg ? -v : v;
}

// Applies misha's rules to the records of a WIG / bedGraph file as they are read, and passes them on.
//
// A chromosome's records must be together: a block of a chromosome that resumes after another one, known
// to the database or not, makes the file not a WIG file. An empty bedGraph record is an error. A record
// that runs past the chromosome end is clipped to it, and one that starts at or past the end is dropped.
// The records of a chromosome must be sorted and must not overlap.
class WigChecker {
public:
    WigChecker(const char *name, const GenomeChromKey &chromkey, RecordSink &sink, ImportReport &report) :
        m_name(name), m_chromkey(chromkey), m_sink(sink), m_report(report), m_seen(chromkey.get_num_chroms(), false) {}

    // The chromosome of the next records. It counts as named by the file once it has one.
    void set_chrom(const char *chrom)
    {
        if (m_chrom != chrom) {
            m_chrom = chrom;
            m_resolved = false;
        }
    }

    // step: a record of a fixedStep / variableStep section
    void add(int64_t start, int64_t end, double value, bool step, long long lineno)
    {
        if (!m_resolved)
            resolve();
        if (m_chromid < 0)
            return;

        if (!step && start >= end) {
            if (m_empty.empty())
                m_empty = format("WIG file %s: invalid record %s:%lld-%lld (chromosome size %lld)", m_name,
                                 m_chromkey.id2chrom(m_chromid).c_str(), (long long)start, (long long)end, (long long)m_chromsize);
            return;
        }
        if (end > m_chromsize) {
            if (m_report.first_clipped.empty())
                m_report.first_clipped = format("line %lld: (%s, %lld, %lld), chromosome size %lld", lineno,
                                                m_chromkey.id2chrom(m_chromid).c_str(), (long long)start, (long long)end,
                                                (long long)m_chromsize);
            if (start >= m_chromsize) {
                ++m_report.num_dropped;
                return;
            }
            ++m_report.num_clipped;
            end = m_chromsize;
        }
        if (start < m_last_end && m_report.error.empty())
            m_report.error = format("WIG file %s: records of %s are overlapping or unsorted at %lld", m_name,
                                    m_chromkey.id2chrom(m_chromid).c_str(), (long long)start);
        m_last_end = end;
        // a span or a step below 1
        if ((start < 0 || start >= end) && m_report.bad_chromid < 0) {
            m_report.bad_chromid = m_chromid;
            m_report.bad_start = start;
            m_report.bad_end = end;
        }
        if (m_empty.empty() && !m_report.failed())
            m_sink.add(m_chromid, start, end, (float)value);
    }

    // After the last record
    void finish()
    {
        if (!m_empty.empty())   // reported before records that overlap
            m_report.error = m_empty;
    }

private:
    const char           *m_name;
    const GenomeChromKey &m_chromkey;
    RecordSink           &m_sink;
    ImportReport         &m_report;
    std::vector<bool>     m_seen;           // database chromosomes the file named
    std::unordered_map<std::string, int> m_known;   // their names in the file
    std::string           m_chrom;
    bool                  m_resolved{false};
    int                   m_chromid{-1};    // of m_chrom, -1 for one the database does not have
    int64_t               m_chromsize{0};
    int64_t               m_last_end{0};    // of the previous record of the chromosome
    std::string           m_empty;          // the error of the first empty bedGraph record

    [[gnu::format(printf, 1, 2)]] static std::string format(const char *fmt, ...)
    {
        char buf[10000];
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(buf, sizeof(buf), fmt, ap);
        va_end(ap);
        return buf;
    }

    void resolve()
    {
        int chromid = -1;
        std::unordered_map<std::string, int>::const_iterator iknown = m_known.find(m_chrom);

        if (iknown != m_known.end())
            chromid = iknown->second;
        else {
            PMPY py_name(import_chrom_name(m_chrom), true);
            const char *str = py_name ? PyUnicode_AsUTF8(py_name) : nullptr;
            if (!str)
                throw_py_error();
            chromid = m_chromkey.find_chromid(str);
            // the names the database has are few; a file with the wrong first column can hold any
            // number of others
            if (chromid < 0)
                m_report.unknown.record(str);
            else
                m_known[m_chrom] = chromid;
        }
        m_resolved = true;
        if (chromid == m_chromid)
            return;
        m_chromid = chromid;
        if (chromid < 0)
            return;
        if (m_seen[chromid])
            not_wig("Invalid format of WIG file %s: file is not sorted by chromosomes", m_name);
        m_seen[chromid] = true;
        ++m_report.num_matched;
        m_chromsize = m_chromkey.get_chrom_size(chromid);
        m_last_end = INT64_MIN;
    }
};

} // namespace

[[noreturn]] void throw_py_error()
{
    PyMisha::keep_py_error();
    TGLError("Python error");
}

static void parse_wig(PyObject *stream, const char *path, WigChecker &records)
{
    LineReader reader(stream, path);
    Mode mode = MODE_NONE;
    int64_t cur_step = 1;
    int64_t cur_span = 1;
    int64_t cur_pos0 = 0;
    long long lineno = 0;

    while (char *line = reader.next()) {
        char *endp = nullptr;
        ++lineno;

        // A number alone on a line of a fixedStep section: all the lines but a few of a per-base file
        if (mode == MODE_FIXED && ((*line >= '0' && *line <= '9') || *line == '-' || *line == '.')) {
            double v = parse_double(line, &endp);
            if (!*endp) {
                records.add(cur_pos0, add_capped(cur_pos0, cur_span), v, true, lineno);
                cur_pos0 = add_capped(cur_pos0, cur_step);
                continue;
            }
        }

        if (is_skip_line(line))
            continue;

        // skip leading whitespace before keyword check
        char *l = line;
        while (*l && isspace((unsigned char)*l)) ++l;

        if (starts_with_ci(l, "fixedstep")) {
            StepDecl decl;
            parse_kv_args(l, 9, decl, "fixedStep", lineno, path);
            if (!decl.has_chrom || !decl.has_start)
                not_wig("Malformed fixedStep line at %s:%lld - missing chrom or start", path, lineno);
            mode = MODE_FIXED;
            records.set_chrom(decl.chrom.c_str());
            cur_step = decl.step;
            cur_span = decl.span;
            cur_pos0 = decl.start - 1; // WIG uses 1-based starts
            continue;
        }
        if (starts_with_ci(l, "variablestep")) {
            StepDecl decl;
            parse_kv_args(l, 12, decl, "variableStep", lineno, path);
            if (!decl.has_chrom)
                not_wig("Malformed variableStep line at %s:%lld - missing chrom", path, lineno);
            mode = MODE_VAR;
            records.set_chrom(decl.chrom.c_str());
            cur_span = decl.span;
            continue;
        }

        // Data line. Split.
        char *toks[16];
        size_t ntok = split_ws(l, toks, 16);

        if (ntok > 4)
            not_wig("Invalid format of WIG file %s, line %lld: more than 4 fields", path, lineno);
        if (ntok == 4) {
            // BedGraph: chrom start end value. As in misha, a bedGraph line is one whatever
            // section it follows, and it ends that section.
            int64_t s_i = wig_coord(toks[1], 0, "BedGraph start", path, lineno);
            int64_t e_i = wig_coord(toks[2], 0, "BedGraph end", path, lineno);
            double v = parse_double(toks[3], &endp);
            if (*endp) not_wig("Cannot parse BedGraph value at %s:%lld - '%s'", path, lineno, toks[3]);
            records.set_chrom(toks[0]);
            records.add(s_i, e_i, v, false, lineno);
            mode = MODE_NONE;
            continue;
        }
        if (ntok == 1 && mode != MODE_FIXED)
            not_wig("Invalid format of WIG file %s, line %lld: value is not preceded by fixedStep header", path, lineno);
        if (ntok == 2 && mode != MODE_VAR)
            not_wig("Invalid format of WIG file %s, line %lld: value is not preceded by variableStep header", path, lineno);
        if (mode == MODE_FIXED && ntok == 1) {
            double v = strtod(toks[0], &endp);
            if (*endp) not_wig("Cannot parse WIG value at %s:%lld - '%s'", path, lineno, toks[0]);
            records.add(cur_pos0, add_capped(cur_pos0, cur_span), v, true, lineno);
            cur_pos0 = add_capped(cur_pos0, cur_step);
            continue;
        }
        if (mode == MODE_VAR && ntok >= 2) {
            int64_t pos0 = wig_coord(toks[0], 1, "variableStep position", path, lineno); // WIG 1-based
            double v = parse_double(toks[1], &endp);
            if (*endp) not_wig("Cannot parse variableStep value at %s:%lld - '%s'", path, lineno, toks[1]);
            records.add(pos0, add_capped(pos0, cur_span), v, true, lineno);
            continue;
        }
        not_wig("Cannot parse WIG/BedGraph line at %s:%lld - '%s'", path, lineno, l);
    }
}

void read_wig(PyObject *stream, const char *name, const GenomeChromKey &chromkey, RecordSink &sink, ImportReport &report)
{
    WigChecker records(name, chromkey, sink, report);

    try {
        parse_wig(stream, name, records);
        records.finish();
    } catch (const NotWig &e) {
        report.not_wig = e.msg;
    }
}

void read_bigwig(const char *path, const GenomeChromKey &chromkey, RecordSink &sink, ImportReport &report)
{
    BigWig bigwig;
    GIntervals data;

    bigwig.init(chromkey, path);
    report.unknown = bigwig.get_unknown_chroms();
    report.num_matched = bigwig.get_num_matched_chroms();
    for (int chromid = 0; chromid < (int)chromkey.get_num_chroms(); ++chromid) {
        // one data block at a time
        for (uint64_t iblock = 0; bigwig.get_data(chromid, iblock, data); ++iblock) {
            for (GIntervals::const_iterator irec = data.begin(); irec != data.end(); ++irec) {
                float v;
                memcpy(&v, &irec->udata, sizeof(v));
                sink.add(chromid, irec->start, irec->end, v);
            }
            check_interrupt();
        }
    }
    report.num_clipped = bigwig.get_num_clipped();
    report.num_dropped = bigwig.get_num_dropped();
    report.first_clipped = bigwig.get_first_clipped();
}

// pm_is_bigwig(path) -> bool: misha's test, the bigWig magic number or a .bw / .bigWig name.
PyObject *pm_is_bigwig(PyObject *self, PyObject *args)
{
    const char *path;
    if (!PyArg_ParseTuple(args, "s", &path))
        return nullptr;
    return PyBool_FromLong(BigWig::is_bigwig(path));
}

static PyObject *string_list(const std::vector<std::string> &strs)
{
    PyObject *list = PyList_New(strs.size());
    if (!list)
        return nullptr;
    for (size_t i = 0; i < strs.size(); ++i) {
        PyObject *s = PyUnicode_FromStringAndSize(strs[i].data(), strs[i].size());
        if (!s) {
            Py_DECREF(list);
            return nullptr;
        }
        PyList_SET_ITEM(list, i, s);
    }
    return list;
}

// The database names of the chromosomes of intervals, as a numpy object array: one string object
// per chromosome, shared by its rows. nullptr on error.
static PyObject *chrom_array(const GIntervals &intervals, const GenomeChromKey &chromkey)
{
    npy_intp n = (npy_intp)intervals.size();
    PMPY py_chrom(PyArray_SimpleNew(1, &n, NPY_OBJECT), true);
    if (!py_chrom)
        return nullptr;

    std::vector<PMPY> names(chromkey.get_num_chroms());
    PyObject **chrom_data = (PyObject **)PyArray_DATA((PyArrayObject *)*py_chrom);
    for (npy_intp i = 0; i < n; ++i) {
        PMPY &name = names[intervals[i].chromid];
        if (!name) {
            const string &s = chromkey.id2chrom(intervals[i].chromid);
            name.assign(PyUnicode_FromStringAndSize(s.data(), s.size()), true);
            if (!name)
                return nullptr;
        }
        Py_INCREF((PyObject *)name);
        chrom_data[i] = name;
    }
    py_chrom.to_be_stolen();
    return py_chrom;
}

bool report_to_dict(PyObject *result, const ImportReport &report)
{
    const UnknownChroms &unknown = report.unknown;
    PMPY py_unknown(string_list(unknown.names()), true);
    PMPY py_primary(string_list(unknown.primary_names()), true);
    PMPY py_num_unknown(PyLong_FromUnsignedLongLong(unknown.num()), true);
    PMPY py_truncated(PyBool_FromLong(unknown.truncated()), true);
    PMPY py_num_primary(PyLong_FromUnsignedLongLong(unknown.num_primary()), true);
    PMPY py_num_matched(PyLong_FromUnsignedLongLong(report.num_matched), true);
    PMPY py_num_clipped(PyLong_FromUnsignedLongLong(report.num_clipped), true);
    PMPY py_num_dropped(PyLong_FromUnsignedLongLong(report.num_dropped), true);
    PMPY py_first_clipped(PyUnicode_DecodeUTF8(report.first_clipped.data(), report.first_clipped.size(), "replace"), true);
    if (!py_unknown || !py_primary || !py_num_unknown || !py_truncated || !py_num_primary || !py_num_matched || !py_num_clipped ||
        !py_num_dropped || !py_first_clipped)
        return false;

    PyDict_SetItemString(result, "unknown", py_unknown);
    PyDict_SetItemString(result, "num_unknown", py_num_unknown);
    PyDict_SetItemString(result, "truncated", py_truncated);
    PyDict_SetItemString(result, "unknown_primary", py_primary);
    PyDict_SetItemString(result, "num_primary", py_num_primary);
    PyDict_SetItemString(result, "num_matched", py_num_matched);
    PyDict_SetItemString(result, "num_clipped", py_num_clipped);
    PyDict_SetItemString(result, "num_dropped", py_num_dropped);
    PyDict_SetItemString(result, "first_clipped", py_first_clipped);
    return true;
}

// Fills result with chrom, start and end of intervals and the reports of the reader (see
// pm_parse_bigwig). false on error.
static bool fill_result(PyObject *result, const GIntervals &intervals, const BigWig &reader, const GenomeChromKey &chromkey)
{
    npy_intp n = (npy_intp)intervals.size();
    PMPY py_chrom(chrom_array(intervals, chromkey), true);
    PMPY py_start(PyArray_SimpleNew(1, &n, NPY_INT64), true);
    PMPY py_end(PyArray_SimpleNew(1, &n, NPY_INT64), true);
    if (!py_chrom || !py_start || !py_end)
        return false;
    for (npy_intp i = 0; i < n; ++i) {
        ((int64_t *)PyArray_DATA((PyArrayObject *)*py_start))[i] = intervals[i].start;
        ((int64_t *)PyArray_DATA((PyArrayObject *)*py_end))[i] = intervals[i].end;
    }

    PyDict_SetItemString(result, "chrom", py_chrom);
    PyDict_SetItemString(result, "start", py_start);
    PyDict_SetItemString(result, "end", py_end);

    ImportReport report;
    report.unknown = reader.get_unknown_chroms();
    report.num_matched = reader.get_num_matched_chroms();
    report.num_clipped = reader.get_num_clipped();
    report.num_dropped = reader.get_num_dropped();
    report.first_clipped = reader.get_first_clipped();
    return report_to_dict(result, report);
}

/*
 * pm_parse_bigwig(path, intervals=None) -> dict
 *
 * Reads the full-resolution records of a bigWig with misha's reader (BigWig.cpp), with its checks:
 * records are sorted and non-overlapping, a record that runs past the end of its chromosome is
 * clipped to it (dropped if it starts at or past the end), zero-length records are skipped, a
 * truncated or corrupt file is an error. With intervals (the _intervals_to_cpp format), only the
 * records that overlap them are returned, each once and whole, and only the data blocks the index
 * places over them are read; only those records are counted as clipped or dropped.
 *
 * Returns: dict with keys
 *   - "chrom", "start", "end", "value": the records, sorted, chrom holding database chromosome names
 *   - "unknown": up to 5 names of bigWig chromosomes with data that the database lacks
 *   - "num_unknown": the number of such names
 *   - "truncated": whether num_unknown is a lower bound (see UnknownChroms)
 *   - "unknown_primary": up to 5 of them that look like a primary chromosome
 *   - "num_primary": the number of those
 *   - "num_matched": the number of database chromosomes the file has data for
 *   - "num_clipped", "num_dropped": the records past the end of their chromosome that were clipped,
 *     and dropped
 *   - "first_clipped": the first of those in the file, "(chrom, start, end), chromosome size N"
 *     ("" if none)
 */
PyObject *pm_parse_bigwig(PyObject *self, PyObject *args)
{
    const char *path;
    PyObject *py_intervals = Py_None;
    if (!PyArg_ParseTuple(args, "s|O", &path, &py_intervals))
        return nullptr;

    try {
        PyMisha pymisha(true);

        const GenomeChromKey &chromkey = g_pmdb->chromkey();
        bool all = py_intervals == Py_None;
        BigWig bigwig;
        GIntervals query, chrom_query, data, res;

        bigwig.init(chromkey, path);
        if (!all) {
            convert_py_intervals(py_intervals, query);
            intervals_sort(query);
            intervals_unify_overlaps(query, true);
        }

        GIntervals::const_iterator iquery = query.begin();
        for (int chromid = 0; chromid < (int)chromkey.get_num_chroms(); ++chromid) {
            if (all) {
                for (uint64_t iblock = 0; bigwig.get_data(chromid, iblock, data); ++iblock) {
                    res.insert(res.end(), data.begin(), data.end());
                    check_interrupt();
                }
            } else {
                chrom_query.clear();
                for (; iquery != query.end() && iquery->chromid == chromid; ++iquery)
                    chrom_query.push_back(*iquery);
                if (!chrom_query.empty()) {
                    bigwig.get_data(chromid, chrom_query, data);
                    res.insert(res.end(), data.begin(), data.end());
                }
            }
            check_interrupt();
        }

        npy_intp n = (npy_intp)res.size();
        PMPY py_value(PyArray_SimpleNew(1, &n, NPY_FLOAT32), true);
        PMPY result(PyDict_New(), true);
        if (!py_value || !result || !fill_result(result, res, bigwig, chromkey))
            return_err();
        for (npy_intp i = 0; i < n; ++i)
            memcpy((float *)PyArray_DATA((PyArrayObject *)*py_value) + i, &res[i].udata, sizeof(float));
        PyDict_SetItemString(result, "value", py_value);
        return_py(result);
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return_err();
    } catch (const std::bad_alloc &) {
        PyMisha::handle_error("Out of memory");
        return_err();
    }
}

/*
 * pm_parse_bigbed(path) -> dict
 *
 * Reads all the records of a bigBed with misha's reader (BigWig.cpp), in file order. Records on
 * chromosomes the database lacks are skipped, records past the end of their chromosome are clipped
 * or dropped as by pm_parse_bigwig.
 *
 * Returns: dict with the keys of pm_parse_bigwig except "value", and
 *   - "fields": the names of the fields past chrom, start and end, from the file's autoSql (or the
 *     BED standard names if it has none)
 *   - "columns": their values, one numpy array per field: float64 for a numeric autoSql type,
 *     object (str) otherwise
 */
PyObject *pm_parse_bigbed(PyObject *self, PyObject *args)
{
    const char *path;
    if (!PyArg_ParseTuple(args, "s", &path))
        return nullptr;

    try {
        PyMisha pymisha(true);

        const GenomeChromKey &chromkey = g_pmdb->chromkey();
        BigWig bigbed;
        BigWig::BedRecords records;

        bigbed.init(chromkey, path, true);
        bigbed.read_bed(records);

        const std::vector<BigWig::Field> &fields = bigbed.get_fields();
        npy_intp n = (npy_intp)records.intervals.size();
        std::vector<std::string> names;
        PMPY py_columns(PyList_New(fields.size()), true);
        PMPY result(PyDict_New(), true);
        if (!py_columns || !result || !fill_result(result, records.intervals, bigbed, chromkey))
            return_err();

        for (size_t ifield = 0; ifield < fields.size(); ++ifield) {
            PyObject *col;

            names.push_back(fields[ifield].name);
            if (fields[ifield].numeric) {
                col = PyArray_SimpleNew(1, &n, NPY_FLOAT64);
                if (col && n)
                    memcpy(PyArray_DATA((PyArrayObject *)col), records.values[ifield].data(), n * sizeof(double));
            } else {
                col = PyArray_SimpleNew(1, &n, NPY_OBJECT);
                if (col) {
                    PyObject **data = (PyObject **)PyArray_DATA((PyArrayObject *)col);
                    for (npy_intp i = 0; i < n; ++i) {
                        const std::string &str = records.texts[ifield][i];
                        data[i] = PyUnicode_DecodeUTF8(str.data(), str.size(), "replace");
                        if (!data[i]) {
                            Py_DECREF(col);
                            col = nullptr;
                            break;
                        }
                    }
                }
            }
            if (!col)
                return_err();
            PyList_SET_ITEM((PyObject *)py_columns, ifield, col);
            check_interrupt();
        }

        PMPY py_fields(string_list(names), true);
        if (!py_fields)
            return_err();
        PyDict_SetItemString(result, "fields", py_fields);
        PyDict_SetItemString(result, "columns", py_columns);
        return_py(result);
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return_err();
    } catch (const std::bad_alloc &) {
        PyMisha::handle_error("Out of memory");
        return_err();
    }
}
