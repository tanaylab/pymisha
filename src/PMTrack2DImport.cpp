// gtrack_2d_import, gtrack_2d_import_contacts and gtrack_2d_import_cool.
//
// Port of R misha's GTrack2DImport.cpp and GTrack2DImportContacts.cpp (5.12.1, the parallel
// import). Both run in three stages:
//   1. read the input files and split the records into intermediate binary files, one per
//      chromosome pair and kid;
//   2. split each chromosome pair whose quad tree has several subtrees (see pair_num_subtrees)
//      into one file per subtree, so that its memory can be estimated by its largest subtree;
//   3. build the quad tree of each chromosome pair from its intermediate or subtree files.
// With multitasking on, stage 1 runs in kids that each read a contiguous block of the input files,
// and stages 2 and 3 in kids that each take the next chromosome pair, one pair at a time. A pair's
// intermediate files are read back in kid order, which is input file order, so every quad tree gets
// its records in the same order as a serial run and the track files come out byte-identical,
// whichever kid splits or builds the pair.
//
// pymisha differences: the track directory is made by the caller; a pair file is written as
// PMTrack2DCreate.cpp writes it (signature, then the serializer); R's progress report and the
// memory throttle of the stage 1 and 2 kids are not ported. The entry points return the chromosome
// names of the input that the database does not have and leave the checks and the report of them
// (R's verify_chroms_matched and report_skipped_chroms) to the caller, which also says why nothing was
// imported when no chromosome pair got data. gtrack_2d_import_contacts also reads the .pairs files of the 4DN
// pairs format, which R misha does not, in parts that stage 1 kids read in parallel, and can place their contacts at
// restriction fragment ends (see ".pairs files" below).
//
// gtrack_2d_import_cool, which R misha does not have, reads the pixels of a cooler file in Python (cool.py), which
// is its stage 1; stages 2 and 3 are run here (see "pixels of a cooler file" below).

#include "CpuCount.h"
#include "pymisha.h"

#include <dirent.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "BufferedFile.h"
#include "GenomeTrack.h"
#include "HashFunc.h"
#include "PMDb.h"
#include "PMTrackExpression2DIterator.h"
#include "StatQuadTreeCached.h"
#include "StatQuadTreeCachedSerializer.h"
#include "TGLException.h"
#include "TextChunkReader.h"
#include "UnknownChroms.h"

using namespace std;

namespace {

// R misha's gtrack.chunk.size and gtrack.num.chunks defaults (ConfigurationDefaults.h)
const int64_t TRACK_CHUNK_SIZE = 100000;
const int64_t TRACK_NUM_CHUNKS = 0;

// GenomeTrack::FORMAT_SIGNATURES of RECTS and POINTS
const int32_t RECTS_SIGNATURE = -9;
const int32_t POINTS_SIGNATURE = -10;

// R misha's misha::config::MIN_RECORDS_PER_PROCESS and the gmax.processes2core that misha sets at load
const uint64_t MIN_RECORDS_PER_PROCESS = 1000;
const uint64_t MAX_PROCESSES2CORE = 2;

// GInterval2D::COL_NAMES
enum { CHROM1, START1, END1, CHROM2, START2, END2, NUM_2D_COLS };
const char *COL_NAMES_2D[NUM_2D_COLS] = { "chrom1", "start1", "end1", "chrom2", "start2", "end2" };

typedef pair<uint32_t, uint32_t> Chrom_pair;

struct PairFiles {
    int            chromid1;
    int            chromid2;
    int64_t        size;   // total size of the intermediate files in bytes
    vector<string> files;  // intermediate files ordered by kid
};

// The arguments of an import that every stage reads
struct ImportArgs {
    string                   dirname;
    vector<string>           files;
    uint64_t                 max_data_size;
    uint64_t                 max_mem_usage;  // bytes
    const GenomeChromKey    *chromkey;
};

// strutil.cpp split_line(BufferedFile &, ...): returns the number of lines read; fields is empty at EOF
int split_line(BufferedFile &in, vector<string> &fields, char delim)
{
    int num_lines = 0;
    fields.resize(1);
    fields[0].resize(0);
    vector<string>::iterator istr = fields.begin();
    while (1) {
        int c = in.getc();

        if (in.error()) {
            fields.clear();
            break;
        }

        if (c == '\r')
            continue;

        if (c == '\n' || in.eof()) {
            num_lines++;
            if (istr == fields.begin() && istr->empty()) {
                if (in.eof()) {
                    fields.clear();
                    break;
                }

                // eat up empty lines
                continue;
            }
            fields.resize(istr - fields.begin() + 1);
            break;
        }

        if (c == delim) {
            istr++;
            if (istr == fields.end()) {
                fields.push_back(string());
                istr = fields.begin() + fields.size() - 1;
            }
        } else
            istr->push_back(c);
    }
    return num_lines;
}

void open_chk(BufferedFile &file, const string &path, const char *mode)
{
    if (file.open(path.c_str(), mode))
        TGLError("Opening file %s: %s", path.c_str(), strerror(errno));
}

void write_signature(BufferedFile &file, const string &path, int32_t signature)
{
    open_chk(file, path, "wb");
    if (file.write(&signature, sizeof(signature)) != sizeof(signature))
        TGLError("Failed to write to file %s: %s", path.c_str(), strerror(errno));
}

void close_chk(BufferedFile &file)
{
    if (file.close())
        TGLError("Failed to write to file %s: %s", file.file_name().c_str(), strerror(errno));
}

vector<int64_t> get_files_sizes(const vector<string> &files)
{
    vector<int64_t> sizes;

    for (const string &fname : files) {
        struct stat st;

        if (stat(fname.c_str(), &st))
            verror("Accessing file %s: %s", fname.c_str(), strerror(errno));
        sizes.push_back(st.st_size);
    }
    return sizes;
}

//------------------------------- SHARED BY BOTH IMPORTS (GTrack2DImport.cpp) -------------------------

// Number of kids to split num_tasks tasks between: 1 when multitasking is off
int import_num_kids(uint64_t num_tasks)
{
    if (!g_pymisha->multitasking_avail())
        return 1;

    uint64_t num_cores = process_cpu_count();
    uint64_t max_kids = min(min(MAX_PROCESSES2CORE * num_cores, (uint64_t)g_pymisha->max_processes()), (uint64_t)MAX_KIDS);

    return (int)max(min(max_kids, num_tasks), (uint64_t)1);
}

// Splits the input files into at most num_kids contiguous blocks balanced by size.
// Block k is files [bounds[k], bounds[k + 1]); the number of blocks is bounds.size() - 1.
vector<int> split_files(const vector<int64_t> &sizes, int num_kids)
{
    int num_files = sizes.size();
    uint64_t total = 0;
    uint64_t cum = 0;
    vector<int> bounds(1, 0);

    // +1 per file: an empty file still costs an open
    for (int64_t size : sizes)
        total += size + 1;

    // A block ends once it reaches its share of the total, or when the files left are just enough
    // to give each remaining kid one.
    for (int i = 0; i < num_files - 1; ++i) {
        int num_blocks = bounds.size();

        cum += sizes[i] + 1;
        if (num_blocks < num_kids && (cum * num_kids >= total * num_blocks || num_files - 1 - i == num_kids - num_blocks))
            bounds.push_back(i + 1);
    }
    bounds.push_back(num_files);
    return bounds;
}

// Intermediate file of a chromosome pair written by a kid in stage 1
string pair_file_name(const string &dirname, int chromid1, int chromid2, int kid)
{
    char buf[100];

    snprintf(buf, sizeof(buf), "/.%d-%d.%d", chromid1, chromid2, kid);
    return dirname + buf;
}

// Collects the intermediate files that stage 1 left in dirname, ordered by chromosome pair
vector<PairFiles> list_pair_files(const string &dirname)
{
    map<Chrom_pair, map<int, string>> pair_kid_files;
    DIR *dir = opendir(dirname.c_str());
    struct dirent *dirp;

    if (!dir)
        verror("Failed to read directory %s: %s\n", dirname.c_str(), strerror(errno));

    while ((dirp = readdir(dir))) {
        int chromid1, chromid2, kid, len = 0;

        if (sscanf(dirp->d_name, ".%d-%d.%d%n", &chromid1, &chromid2, &kid, &len) == 3 && !dirp->d_name[len])
            pair_kid_files[Chrom_pair(chromid1, chromid2)][kid] = dirname + "/" + dirp->d_name;
    }
    closedir(dir);

    vector<PairFiles> pairs;

    for (const auto &ipair : pair_kid_files) {
        PairFiles pair_files;

        pair_files.chromid1 = ipair.first.first;
        pair_files.chromid2 = ipair.first.second;
        pair_files.size = 0;
        for (const auto &ifile : ipair.second) {
            pair_files.size += BufferedFile::file_size(ifile.second.c_str());
            pair_files.files.push_back(ifile.second);
        }
        pairs.push_back(pair_files);
    }
    return pairs;
}

// The chromosome names a kid of stage 1 read: the ids that matched, and the names that the database does not have
struct KidChroms {
    vector<char>   matched;  // by chromosome id
    set<string>    seen;
    vector<string> names;

    // Notes a chromosome name of the input and what it resolved to (a negative id if nothing)
    void note(int chromid, const string &chrom) {
        if (chromid < 0)
            record(chrom);
        else {
            if ((size_t)chromid >= matched.size())
                matched.resize(chromid + 1);
            matched[chromid] = 1;
        }
    }

    void record(const string &chrom) {
        if (seen.count(chrom) || (names.size() > (size_t)UnknownChroms::MAX_TRACKED && !UnknownChroms::is_primary_chrom_name(chrom)))
            return;
        seen.insert(chrom);
        names.push_back(chrom);
    }

    // The file holds a line of the matched chromosome ids, then a line per unresolved name
    void save(const string &dirname, int kid) const;
};

string unknown_chroms_file_name(const string &dirname, int kid)
{
    return dirname + "/.unknown_chroms." + to_string(kid);
}

void KidChroms::save(const string &dirname, int kid) const
{
    string filename = unknown_chroms_file_name(dirname, kid);
    FILE *fp = fopen(filename.c_str(), "w");

    if (!fp)
        verror("Writing an intermediate file %s: %s\n", filename.c_str(), strerror(errno));
    for (size_t chromid = 0; chromid < matched.size(); ++chromid) {
        if (matched[chromid])
            fprintf(fp, "%zu ", chromid);
    }
    fprintf(fp, "\n");
    for (const string &name : names)
        fprintf(fp, "%s\n", name.c_str());
    bool failed = ferror(fp);

    if (fclose(fp) || failed)
        verror("Writing an intermediate file %s: %s\n", filename.c_str(), strerror(errno));
}

// Merges what the kids of stage 1 saved into matched (chromosome ids) and unknown, and removes their files
void load_kid_chroms(const string &dirname, int num_kids, set<int> &matched, UnknownChroms &unknown)
{
    for (int kid = 0; kid < num_kids; ++kid) {
        string filename = unknown_chroms_file_name(dirname, kid);
        ifstream file(filename);
        string name;

        if (!file || !getline(file, name))
            verror("Reading an intermediate file %s: %s\n", filename.c_str(), strerror(errno));
        istringstream ids(name);
        for (int chromid; ids >> chromid; )
            matched.insert(chromid);
        while (getline(file, name))
            unknown.record(name);
        if (file.bad())
            verror("Reading an intermediate file %s: %s\n", filename.c_str(), strerror(errno));
        file.close();
        unlink(filename.c_str());
    }
}

// Number of distinct chromosomes in the chromosome pairs: those that got data
uint64_t pairs_num_chroms(const vector<PairFiles> &pairs)
{
    set<int> chromids;

    for (const PairFiles &pair_files : pairs) {
        chromids.insert(pair_files.chromid1);
        chromids.insert(pair_files.chromid2);
    }
    return chromids.size();
}

// What an import returns to the caller for its checks and its report: the names of the input that the database
// does not have (UnknownChroms), the number of chromosomes of the input that it has, the number of chromosomes that
// got data and the number of chromosome pairs written
PyObject *import_chroms_result(const UnknownChroms &unknown, uint64_t num_matched, const vector<PairFiles> &pairs)
{
    auto string_list = [](const vector<string> &strs) -> PyObject * {
        PyObject *list = PyList_New(strs.size());
        if (!list)
            return nullptr;
        for (size_t i = 0; i < strs.size(); ++i) {
            PyObject *s = PyUnicode_DecodeUTF8(strs[i].data(), strs[i].size(), "backslashreplace");
            if (!s) {
                Py_DECREF(list);
                return nullptr;
            }
            PyList_SET_ITEM(list, i, s);
        }
        return list;
    };

    PMPY result(PyDict_New(), true);
    PMPY py_unknown(string_list(unknown.names()), true);
    PMPY py_primary(string_list(unknown.primary_names()), true);
    PMPY py_num_unknown(PyLong_FromUnsignedLongLong(unknown.num()), true);
    PMPY py_num_primary(PyLong_FromUnsignedLongLong(unknown.num_primary()), true);
    PMPY py_truncated(PyBool_FromLong(unknown.truncated()), true);
    PMPY py_num_matched(PyLong_FromUnsignedLongLong(num_matched), true);
    PMPY py_num_data_chroms(PyLong_FromUnsignedLongLong(pairs_num_chroms(pairs)), true);
    PMPY py_num_pairs(PyLong_FromUnsignedLongLong(pairs.size()), true);

    if (!result || !py_unknown || !py_primary || !py_num_unknown || !py_num_primary || !py_truncated ||
        !py_num_matched || !py_num_data_chroms || !py_num_pairs)
        verror("Out of memory");

    PyDict_SetItemString(result, "unknown", py_unknown);
    PyDict_SetItemString(result, "num_unknown", py_num_unknown);
    PyDict_SetItemString(result, "truncated", py_truncated);
    PyDict_SetItemString(result, "unknown_primary", py_primary);
    PyDict_SetItemString(result, "num_primary", py_num_primary);
    PyDict_SetItemString(result, "num_matched", py_num_matched);
    PyDict_SetItemString(result, "num_data_chroms", py_num_data_chroms);
    PyDict_SetItemString(result, "num_pairs", py_num_pairs);
    result.to_be_stolen();
    return result;
}

// Anonymous shared memory, zeroed, that forked kids inherit. Unmapped by the parent when it goes out of scope
// (a kid ends without unwinding).
struct SharedMem {
    void  *addr;
    size_t size;

    SharedMem(size_t _size) : size(_size) {
        addr = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        if (addr == MAP_FAILED)
            verror("Failed to allocate shared memory: %s", strerror(errno));
    }

    ~SharedMem() { munmap(addr, size); }
};

// Runs work(kid) for each kid - in forked kids when num_kids > 1, in this process otherwise - and returns the
// byte each work() returned. An error in a kid ends it and is raised in the parent by wait_for_kids().
vector<char> run_kids(int num_kids, const function<char(int)> &work)
{
    vector<char> res(num_kids);

    if (num_kids == 1) {
        res[0] = work(0);
        return res;
    }

    SharedMem shm(num_kids);
    char *kids_res = (char *)shm.addr;

    PyMisha::prepare4multitasking(num_kids);

    for (int kid = 0; kid < num_kids; ++kid) {
        if (!PyMisha::launch_process()) {
            kids_res[kid] = work(kid);
            _exit(0);
        }
    }

    while (PyMisha::wait_for_kids(1))
        ;

    for (int kid = 0; kid < num_kids; ++kid)
        res[kid] = kids_res[kid];
    return res;
}

// Memory of building a pair beyond its records: file buffers and the serializer (measured at 3.1 - 3.4 MB)
const uint64_t PAIR_MEM_OVERHEAD = 4 << 20;

// How long a stage 3 kid waits before it looks again for a pair that fits into the memory budget
const int64_t PAIR_WAIT_MSEC = 20;

// Estimated peak memory in bytes of building a chromosome pair whose largest subtree holds num_records records,
// bytes_per_record each. The serializer holds one subtree at a time.
uint64_t pair_mem(uint64_t num_records, uint64_t bytes_per_record)
{
    return PAIR_MEM_OVERHEAD + num_records * bytes_per_record;
}

// Number of subtrees of the quad tree of a chromosome pair of num_records records: num_records / gmax.data.size
// rounded down to a power of 4, at least 1; a gmax.data.size below 1 counts as 1.
int64_t pair_num_subtrees(const ImportArgs &args, int64_t num_records)
{
    int64_t num_subtrees = max(num_records / max((int64_t)args.max_data_size, (int64_t)1), (int64_t)1);

    return (int64_t)1 << (2 * (int)(log2(num_subtrees) / 2));  // round the number of subtrees to the lowest power of 4
}

// Name of the file that holds the records of subtree isubtree of a chromosome pair (stage 2)
string subtree_file_name(const string &dirname, int chromid1, int chromid2, int64_t isubtree)
{
    char buf[FILENAME_MAX];

    snprintf(buf, sizeof(buf), "%s/.%d-%d.s%ld", dirname.c_str(), chromid1, chromid2, (long)isubtree);
    return buf;
}

// Stage 2: runs split(pair) for every pair in num_kids kids (see run_kids), largest first, and returns what
// each call returned, in the order of pairs
vector<uint64_t> split_pairs(const vector<PairFiles> &pairs, int num_kids, const function<uint64_t(const PairFiles &)> &split)
{
    int num_pairs = pairs.size();
    vector<int> order(num_pairs);

    iota(order.begin(), order.end(), 0);
    stable_sort(order.begin(), order.end(), [&](int a, int b) { return pairs[a].size > pairs[b].size; });

    // int64_t next; uint64_t res[num_pairs]
    SharedMem shm((1 + num_pairs) * sizeof(int64_t));
    int64_t *next = (int64_t *)shm.addr;
    uint64_t *res = (uint64_t *)(next + 1);

    run_kids(num_kids, [&](int) {
        for (int64_t i; (i = __atomic_fetch_add(next, 1, __ATOMIC_RELAXED)) < num_pairs; )
            res[order[i]] = split(pairs[order[i]]);
        return (char)0;
    });

    return vector<uint64_t>(res, res + num_pairs);
}

// Stage 3 state that the kids share, in shared memory, read and written under lock.
// Pairs are numbered in build order: by estimated memory, largest first.
struct PairQueue {
    char     lock;
    uint64_t reserved;      // estimated memory of the pairs being built
    // followed by int next[num_pairs + 1]: next[i] == i if pair i is not taken yet, otherwise a pair to look at
    // after it; next[num_pairs] == num_pairs
};

void lock_queue(PairQueue *queue)
{
    while (__atomic_test_and_set(&queue->lock, __ATOMIC_ACQUIRE))
        sched_yield();
}

void unlock_queue(PairQueue *queue)
{
    __atomic_clear(&queue->lock, __ATOMIC_RELEASE);
}

// Returns the first pair at or after i that is not taken yet, or num_pairs
int first_untaken(int *next, int i)
{
    while (next[i] != i) {
        next[i] = next[next[i]];
        i = next[i];
    }
    return i;
}

// Stage 3: runs build(pair) for every pair in num_kids kids (see run_kids). Each kid takes the next pair,
// largest first, and a pair starts only when its estimated memory mem[pair] fits into gmax.mem.usage
// together with the estimates of the pairs being built. A smaller pair that fits may start while a larger
// one waits. A pair whose estimate exceeds gmax.mem.usage is built alone.
void build_pairs(const ImportArgs &args, const vector<PairFiles> &pairs, const vector<uint64_t> &mem, int num_kids,
                 const function<void(const PairFiles &)> &build)
{
    int num_pairs = pairs.size();
    uint64_t budget = max(args.max_mem_usage, (uint64_t)1);
    vector<int> order(num_pairs);
    vector<uint64_t> cost(num_pairs);   // estimated memory in build order, capped at the budget

    iota(order.begin(), order.end(), 0);
    stable_sort(order.begin(), order.end(), [&](int a, int b) { return mem[a] > mem[b]; });
    for (int i = 0; i < num_pairs; ++i)
        cost[i] = min(mem[order[i]], budget);

    // shared memory starts zeroed: the lock is free and nothing is reserved
    SharedMem shm(sizeof(PairQueue) + (num_pairs + 1) * sizeof(int));
    PairQueue *queue = (PairQueue *)shm.addr;
    int *next = (int *)(queue + 1);

    iota(next, next + num_pairs + 1, 0);

    run_kids(num_kids, [&](int) {
        while (1) {
            bool all_taken;
            int ipair;

            // Take the first pair in build order that fits into what the running pairs leave of the budget.
            // cost is sorted from high to low, so these are the pairs from lower_bound on. A pair above the
            // budget costs the whole budget and so fits only when nothing is running.
            lock_queue(queue);
            ipair = lower_bound(cost.begin(), cost.end(), budget - queue->reserved, greater<uint64_t>()) - cost.begin();
            ipair = first_untaken(next, ipair);
            all_taken = first_untaken(next, 0) == num_pairs;
            if (ipair < num_pairs) {
                next[ipair] = ipair + 1;
                queue->reserved += cost[ipair];
            }
            unlock_queue(queue);

            if (all_taken)
                break;

            if (ipair == num_pairs) {
                // nothing fits now: wait for a running pair to end
                struct timespec req;

                set_rel_timeout(PAIR_WAIT_MSEC, req);
                nanosleep(&req, NULL);
                check_interrupt();
                continue;
            }

            build(pairs[order[ipair]]);

            lock_queue(queue);
            queue->reserved -= cost[ipair];
            unlock_queue(queue);
        }
        return (char)0;
    });
}

// Opens an input file for stage 1 and reads its header: the first 6 columns must be named as GInterval2D's,
// followed by the value. Returns false for an empty file.
bool open_intervals_file(BufferedFile &infile, const string &fname, vector<string> &fields, long &lineno)
{
    if (infile.open(fname.c_str(), "r"))
        verror("Failed to open file %s: %s", fname.c_str(), strerror(errno));

    lineno += split_line(infile, fields, '\t');

    if (fields.empty())
        return false;

    if (fields.size() < NUM_2D_COLS + 1)
        verror("File %s, line %ld: invalid format", infile.file_name().c_str(), lineno);

    for (int i = 0; i < NUM_2D_COLS; ++i) {
        if (fields[i] != COL_NAMES_2D[i])
            verror("File %s, line %ld: invalid format", infile.file_name().c_str(), lineno);
    }
    return true;
}

// Reads the next interval of an input file and notes its chromosome names in chroms. Returns 0 at EOF, -1 for a
// line on a chromosome the database does not have (skipped, as R skips it), 1 otherwise.
int read_interval_line(const ImportArgs &args, BufferedFile &infile, vector<string> &fields, long &lineno, KidChroms &chroms,
                       int &chromid1, int &chromid2, int64_t &start1, int64_t &end1, int64_t &start2, int64_t &end2, float &val)
{
    char *endptr;

    lineno += split_line(infile, fields, '\t');
    check_interrupt();

    if (fields.empty())
        return 0;

    if (fields.size() < NUM_2D_COLS + 1)
        verror("File %s, line %ld: invalid format", infile.file_name().c_str(), lineno);

    // there might be unrecognized chromosomes: skip them, and report them once the track is written
    chromid1 = args.chromkey->find_chromid(fields[CHROM1]);
    chromid2 = args.chromkey->find_chromid(fields[CHROM2]);
    chroms.note(chromid1, fields[CHROM1]);
    chroms.note(chromid2, fields[CHROM2]);
    if (chromid1 < 0 || chromid2 < 0)
        return -1;

    start1 = strtoll(fields[START1].c_str(), &endptr, 10);
    if (*endptr || start1 < 0)
        verror("File %s, line %ld: invalid format of start1 coordinate", infile.file_name().c_str(), lineno);

    end1 = strtoll(fields[END1].c_str(), &endptr, 10);
    if (*endptr || end1 < 0)
        verror("File %s, line %ld: invalid format of end1 coordinate", infile.file_name().c_str(), lineno);

    if (start1 >= end1)
        verror("File %s, line %ld: start1 coordinate exceeds or equals the end1 coordinate", infile.file_name().c_str(), lineno);

    if ((uint64_t)end1 > args.chromkey->get_chrom_size(chromid1))
        verror("File %s, line %ld: end1 coordinate exceeds chromosome's size", infile.file_name().c_str(), lineno);

    start2 = strtoll(fields[START2].c_str(), &endptr, 10);
    if (*endptr || start2 < 0)
        verror("File %s, line %ld: invalid format of start2 coordinate", infile.file_name().c_str(), lineno);

    end2 = strtoll(fields[END2].c_str(), &endptr, 10);
    if (*endptr || end2 < 0)
        verror("File %s, line %ld: invalid format of end2 coordinate", infile.file_name().c_str(), lineno);

    if (start2 >= end2)
        verror("File %s, line %ld: start2 coordinate exceeds or equals the end2 coordinate", infile.file_name().c_str(), lineno);

    if ((uint64_t)end2 > args.chromkey->get_chrom_size(chromid2))
        verror("File %s, line %ld: end2 coordinate exceeds chromosome's size", infile.file_name().c_str(), lineno);

    val = strtod(fields[NUM_2D_COLS].c_str(), &endptr);
    if (*endptr)
        verror("File %s, line %ld: invalid value", infile.file_name().c_str(), lineno);

    return 1;
}

// Intermediate files of a kid in stage 1, one per chromosome pair
class PairOutFiles : public unordered_map<Chrom_pair, BufferedFile *> {
public:
    ~PairOutFiles() {
        for (iterator ifile = begin(); ifile != end(); ++ifile)
            delete ifile->second;
    }

    BufferedFile &get(const string &dirname, int chromid1, int chromid2, int kid) {
        iterator ifile = find(Chrom_pair(chromid1, chromid2));

        if (ifile == end()) {
            string filename = pair_file_name(dirname, chromid1, chromid2, kid);

            ifile = insert(make_pair(Chrom_pair(chromid1, chromid2), new BufferedFile())).first;
            if (ifile->second->open(filename.c_str(), "wb"))
                verror("Writing an intermediate file %s: %s\n", filename.c_str(), strerror(errno));
        }
        return *ifile->second;
    }

    // Closes the files and checks: a kid ends without unwinding, and the last buffered writes can still fail.
    // It also keeps the number of open files low for the next stage.
    void close() {
        for (iterator ifile = begin(); ifile != end(); ++ifile) {
            if (ifile->second->close())
                verror("Writing an intermediate file %s: %s\n", ifile->second->file_name().c_str(), strerror(errno));
        }
    }
};

//------------------------------- gtrack_2d_import (GTrack2DImport.cpp) -------------------------------

const int64_t INTERVAL_RECORD_SIZE = 4 * sizeof(int64_t) + sizeof(float);

// Peak memory of building a chromosome pair, in bytes per record (see pair_mem): the quad tree's objects
// (24 bytes a point, 40 a rectangle), object pointers and nodes, as the vectors holding them grow. Measured by R
// misha as the peak RSS of a serial import of one pair of 2M - 40M Hi-C-like records: at most 74.8 bytes a point
// and 98.4 a rectangle. Rounded up to a multiple of 8.
const uint64_t POINT_MEM = 80;
const uint64_t RECT_MEM = 104;

bool read_interval(BufferedFile &f, int64_t &start1, int64_t &end1, int64_t &start2, int64_t &end2, float &val)
{
    f.read(&start1, sizeof(start1));
    f.read(&end1, sizeof(end1));
    f.read(&start2, sizeof(start2));
    f.read(&end2, sizeof(end2));
    f.read(&val, sizeof(val));

    if (f.eof())
        return false;

    if (f.error())
        verror("Reading file %s: %s\n", f.file_name().c_str(), strerror(errno));

    return true;
}

void write_interval(BufferedFile &f, int64_t start1, int64_t end1, int64_t start2, int64_t end2, float val)
{
    f.write(&start1, sizeof(start1));
    f.write(&end1, sizeof(end1));
    f.write(&start2, sizeof(start2));
    f.write(&end2, sizeof(end2));
    f.write(&val, sizeof(val));
    if (f.error())
        verror("Writing file %s: %s\n", f.file_name().c_str(), strerror(errno));
}

// Calls f on every interval of the intermediate files, in order, and deletes each file once it is read
template <typename F>
void for_each_interval(const vector<string> &files, F f)
{
    int64_t start1, end1, start2, end2;
    float val;

    for (const string &fname : files) {
        BufferedFile file;

        if (file.open(fname.c_str(), "r"))
            verror("Opening an intermediate file %s: %s\n", fname.c_str(), strerror(errno));

        while (read_interval(file, start1, end1, start2, end2, val)) {
            f(start1, end1, start2, end2, val);
            check_interrupt();
        }
        file.close();
        unlink(fname.c_str());
    }
}

// STAGE 1 of one kid: reads files [fbegin, fend) into the kid's intermediate files, one per chromosome pair.
// Returns true if all the intervals are points.
bool read_input_files(const ImportArgs &args, int fbegin, int fend, int kid)
{
    PairOutFiles out_files;
    KidChroms chroms;
    bool are_all_points = true;
    int64_t start1, start2, end1, end2;
    float val;

    for (int ifile = fbegin; ifile < fend; ++ifile) {
        vector<string> fields;
        long lineno = 0;
        BufferedFile infile;
        int chromid1, chromid2, res;

        if (!open_intervals_file(infile, args.files[ifile], fields, lineno))
            continue;

        while ((res = read_interval_line(args, infile, fields, lineno, chroms, chromid1, chromid2, start1, end1, start2, end2, val))) {
            if (res < 0)
                continue;

            are_all_points &= start1 == end1 - 1 && start2 == end2 - 1;
            write_interval(out_files.get(args.dirname, chromid1, chromid2, kid), start1, end1, start2, end2, val);
        }
    }

    out_files.close();
    chroms.save(args.dirname, kid);
    return are_all_points;
}

// STAGE 2 for a chromosome pair whose quad tree has several subtrees: splits its intermediate files into one
// file per subtree. Returns the number of records of the largest subtree plus the number of rectangles that cross
// a subtree border, which the serializer keeps until the pair ends: what its memory is estimated by.
uint64_t split_pair(const ImportArgs &args, const PairFiles &pair_files)
{
    int chromid1 = pair_files.chromid1;
    int chromid2 = pair_files.chromid2;
    int64_t num_subtrees = pair_num_subtrees(args, pair_files.size / INTERVAL_RECORD_SIZE);
    Rectangles subarenas = RectsQuadTreeCachedSerializer::split_arena(0, 0, args.chromkey->get_chrom_size(chromid1),
                                                                       args.chromkey->get_chrom_size(chromid2), num_subtrees);
    BufferedFiles subtrees_files(num_subtrees);
    vector<uint64_t> num_records(num_subtrees, 0);
    uint64_t num_border = 0;

    for (uint64_t i = 0; i < subtrees_files.size(); ++i) {
        string fname = subtree_file_name(args.dirname, chromid1, chromid2, i);

        subtrees_files[i] = new BufferedFile();
        if (subtrees_files[i]->open(fname.c_str(), "w"))
            verror("Opening an intermediate file %s: %s\n", fname.c_str(), strerror(errno));
    }

    for_each_interval(pair_files.files, [&](int64_t start1, int64_t end1, int64_t start2, int64_t end2, float val) {
        Rectangle rect(start1, start2, end1, end2);
        for (Rectangles::const_iterator isubarena = subarenas.begin(); isubarena != subarenas.end(); ++isubarena) {
            if (rect.do_intersect(*isubarena)) {
                write_interval(*subtrees_files[isubarena - subarenas.begin()], start1, end1, start2, end2, val);
                num_records[isubarena - subarenas.begin()]++;
                num_border += !rect.is_inside(*isubarena);
                break;
            }
        }
    });

    for (uint64_t i = 0; i < subtrees_files.size(); ++i) {
        if (subtrees_files[i]->close())
            verror("Writing an intermediate file %s: %s\n", subtrees_files[i]->file_name().c_str(), strerror(errno));
    }

    return *max_element(num_records.begin(), num_records.end()) + num_border;
}

// The files to read for each subtree of a pair: its intermediate files, or its subtree files if split_pair split it
vector<vector<string>> subtree_sources(const ImportArgs &args, const PairFiles &pair_files, int64_t num_subtrees)
{
    vector<vector<string>> subtree_srcs(1, pair_files.files);

    if (num_subtrees > 1) {
        subtree_srcs.clear();
        for (int64_t i = 0; i < num_subtrees; ++i)
            subtree_srcs.push_back(vector<string>(1, subtree_file_name(args.dirname, pair_files.chromid1, pair_files.chromid2, i)));
    }
    return subtree_srcs;
}

string pair_track_file(const ImportArgs &args, int chromid1, int chromid2)
{
    return args.dirname + "/" + GenomeTrack::get_2d_filename(*args.chromkey, chromid1, chromid2);
}

// STAGE 3 for one chromosome pair: builds its quad tree from its intermediate files, or from its subtree files
// if split_pair split it.
void write_pair(const ImportArgs &args, const PairFiles &pair_files, bool are_all_points)
{
    int chromid1 = pair_files.chromid1;
    int chromid2 = pair_files.chromid2;
    int64_t size1 = args.chromkey->get_chrom_size(chromid1);
    int64_t size2 = args.chromkey->get_chrom_size(chromid2);
    int64_t num_subtrees = pair_num_subtrees(args, pair_files.size / INTERVAL_RECORD_SIZE);
    PointsQuadTreeCachedSerializer points_serializer;
    RectsQuadTreeCachedSerializer rects_serializer;
    BufferedFile file;
    string filename = pair_track_file(args, chromid1, chromid2);

    if (are_all_points) {
        write_signature(file, filename, POINTS_SIGNATURE);
        points_serializer.begin(file, 0, 0, size1, size2, (unsigned)num_subtrees, true, TRACK_CHUNK_SIZE, TRACK_NUM_CHUNKS);
    } else {
        write_signature(file, filename, RECTS_SIGNATURE);
        rects_serializer.begin(file, 0, 0, size1, size2, (unsigned)num_subtrees, true, TRACK_CHUNK_SIZE, TRACK_NUM_CHUNKS);
    }

    // Read the records of a subtree and insert them to StatQuadTreeCachedSerializer.
    for (const vector<string> &srcs : subtree_sources(args, pair_files, num_subtrees)) {
        for_each_interval(srcs, [&](int64_t start1, int64_t end1, int64_t start2, int64_t end2, float val) {
            if (are_all_points)
                points_serializer.insert(PointsQuadTree::ValueType(start1, start2, val));
            else
                rects_serializer.insert(RectsQuadTree::ValueType(start1, start2, end1, end2, val));
        });
    }

    if (are_all_points)
        points_serializer.end();
    else
        rects_serializer.end();
    close_chk(file);
}

//------------------------------- gtrack_2d_import_contacts (GTrack2DImportContacts.cpp) -------------

const int64_t CONTACT_RECORD_SIZE = 2 * sizeof(int64_t) + sizeof(float);

// Peak memory of building a chromosome pair, in bytes per contact (see pair_mem): the sorted vector of the
// records that sums the duplicates plus the quad trees, which hold every contact twice (mirrored in a cis pair,
// one tree per orientation in a trans pair). Measured by R misha (5.15.1) as the peak RSS of a serial import of
// one pair of 2M - 40M Hi-C-like contacts: at most 167.3 bytes a contact (cis, no duplicates; trans and
// duplicates need less). Rounded up to a multiple of 8.
const uint64_t CONTACT_MEM = 168;

unsigned read_header(BufferedFile &file, const char *fname, const char *ftype, const char *colnames[], int num_cols, vector<int> &fcol_idx)
{
    vector<string> fields;

    if (file.open(fname, "r"))
        verror("Failed to open %s file %s: %s", ftype, fname, strerror(errno));

    fcol_idx.resize(num_cols, -1);

    split_line(file, fields, '\t');
    if (fields.empty())
        verror("Invalid format of %s file %s", ftype, fname);

    if (file.error())
        verror("Error while reading %s file %s: %s", ftype, fname, strerror(errno));

    for (int i = 0; i < num_cols; ++i) {
        for (vector<string>::const_iterator ifield = fields.begin(); ifield != fields.end(); ++ifield) {
            if (*ifield == colnames[i]) {
                if (fcol_idx[i] == -1)
                    fcol_idx[i] = ifield - fields.begin();
                else
                    verror("Invalid format of %s file %s: column %s appears more than once", ftype, fname, colnames[i]);
            }
        }

        if (fcol_idx[i] < 0)
            verror("Invalid format of %s file %s: column %s was not found", ftype, fname, colnames[i]);
    }

    return fields.size();
}

void write_contact(BufferedFile &file, int64_t coord1, int64_t coord2, float value)
{
    file.write(&coord1, sizeof(coord1));
    file.write(&coord2, sizeof(coord2));
    file.write(&value, sizeof(value));
    if (file.error())
        verror("Writing file %s: %s\n", file.file_name().c_str(), strerror(errno));
}

// Calls f on every contact of the intermediate files, in order, and deletes each file once it is read
template <typename F>
void for_each_contact(const vector<string> &files, F f)
{
    int64_t coord1, coord2;
    float value;

    for (const string &fname : files) {
        BufferedFile file;

        if (file.open(fname.c_str(), "r"))
            verror("Opening an intermediate file %s: %s\n", fname.c_str(), strerror(errno));

        while (1) {
            file.read(&coord1, sizeof(coord1));
            file.read(&coord2, sizeof(coord2));
            file.read(&value, sizeof(value));

            if (file.eof())
                break;

            if (file.error())
                verror("Reading file %s: %s\n", file.file_name().c_str(), strerror(errno));

            f(coord1, coord2, value);
            check_interrupt();
        }
        file.close();
        unlink(fname.c_str());
    }
}

//------------------------------- .pairs files (4DN pairs format) ------------------------------------
//
// The .pairs format of the 4DN consortium (pairs_format_specification.md of 4dn-dcic/pairix): a header of
// lines that start with '#', the first of them "## pairs format v1.0", then a line per read pair, tab-separated.
// The columns are named by the "#columns:" header line; the first seven are readID, chr1, pos1, chr2, pos2,
// strand1, strand2 (pairtools calls them chrom1 and chrom2). pos1 and pos2 are 1-based and give the 5' end of
// each read, so the strands are not needed to place a contact. Each line is a contact of value 1 at
// (pos1 - 1, pos2 - 1): the midpoints of the 1 bp intervals [pos - 1, pos) of the "intervals-value" format.
// A line whose pair_type column is "DD" is a duplicate that "pairtools dedup --mark-dups" kept in the file: it is
// not a contact. With a fends file the strands are read too, and a contact is placed at the fragment ends of its
// two reads (see Fragments).

enum { PAIRS_CHROM1, PAIRS_POS1, PAIRS_CHROM2, PAIRS_POS2, PAIRS_MAPQ1, PAIRS_MAPQ2, PAIRS_STRAND1, PAIRS_STRAND2, PAIRS_TYPE,
       NUM_PAIRS_COLS };
const char *PAIRS_COL_NAMES[NUM_PAIRS_COLS] = { "chrom1", "pos1", "chrom2", "pos2", "mapq1", "mapq2", "strand1", "strand2",
                                                "pair_type" };

// What the parent learns from the header of a .pairs file for the kids that read it
struct PairsFile {
    TextChunkReader::Compression compression;
    int                          col[NUM_PAIRS_COLS];  // the index of each column, -1 if the file has none
    int                          num_cols;             // the columns a line must have
    int64_t                      data_offset;          // the header lies before this offset in the file
    map<int, uint64_t>           header_sizes;         // chromid -> size in a #chromsize line that differs from the database's
};

// A part of an input file that a kid reads: a whole "intervals-value" file, or a part of a .pairs file
struct InputPart {
    int     ifile;
    int64_t begin;
    int64_t end;
    bool    pairs;
};

// The number of lines of .pairs files by what became of them. duplicates, unassigned, same_fragment: the lines that
// were skipped because they are marked as duplicates, because a read has no fragment end, and because both reads
// are in one fragment; low_mapq: because of their MAPQ.
struct PairsCounts {
    uint64_t contacts;
    uint64_t duplicates;
    uint64_t low_mapq;
    uint64_t unassigned;
    uint64_t same_fragment;
};

// The restriction fragments of the genome, and the fragment that a read belongs to by the rule of sampair2adj.pl and
// ReDB.pm of the schic2 pipeline (map3c), so that a track made here goes together with the tracks made from
// their fend1/fend2/count files. Each fragment of at least MIN_FRAGMENT bp has a marked bin of BIN bp at each of its
// ends, BIN bp inside it. The read belongs to the fragment of the marked bin that is nearest to the bin of a base
// READ_OFFSET bp into the read, if there is one less than MAX_BINS bins away; of two bins at the same distance, to
// the one at the higher coordinate. The old scripts compare 1-based positions with 0-based fragments, and so does this.
class Fragments {
public:
    struct Fragment {
        uint32_t start;
        uint32_t end;
    };

    explicit Fragments(size_t num_chroms) : m_frags(num_chroms) {}

    void add(int chromid, int64_t start, int64_t end)
    {
        if (end > (int64_t)UINT32_MAX)
            verror("Restriction fragments beyond position %lld are not supported", (long long)UINT32_MAX);
        m_frags[chromid].push_back(Fragment{ (uint32_t)start, (uint32_t)end });
    }

    // Called once all the fragments are added. fname is their file, for the error messages.
    void finalize(const GenomeChromKey &chromkey, const char *fname)
    {
        for (size_t chromid = 0; chromid < m_frags.size(); ++chromid) {
            vector<Fragment> &frags = m_frags[chromid];
            auto before = [](const Fragment &a, const Fragment &b) { return a.start < b.start; };

            if (!is_sorted(frags.begin(), frags.end(), before))
                sort(frags.begin(), frags.end(), before);
            for (size_t i = 1; i < frags.size(); ++i) {
                if (frags[i].start < frags[i - 1].end)
                    verror("Fragment ends file %s: the fragments [%u, %u) and [%u, %u) of %s overlap", fname, frags[i - 1].start,
                           frags[i - 1].end, frags[i].start, frags[i].end, chromkey.id2chrom(chromid).c_str());
            }
            frags.erase(remove_if(frags.begin(), frags.end(), [](const Fragment &f) { return f.end - f.start < MIN_FRAGMENT; }),
                        frags.end());
        }
    }

    // The fragment of a read whose 5' end is at pos (1-based), nullptr if it has none
    const Fragment *find(int chromid, int64_t pos, bool forward) const
    {
        const vector<Fragment> &frags = m_frags[chromid];
        // pos + 1 is the end of a reverse read: its start in the SAM file plus its length
        const int64_t bin = (forward ? pos + READ_OFFSET : pos + 1 - READ_OFFSET) / BIN;

        // the marked bins increase from a fragment to the next one
        auto ifrag = partition_point(frags.begin(), frags.end(), [&](const Fragment &f) { return last_bin(f) < bin; });
        int64_t dist = MAX_BINS;
        const Fragment *res = nullptr;

        if (ifrag != frags.end()) {
            dist = first_bin(*ifrag) >= bin ? first_bin(*ifrag) - bin : min(bin - first_bin(*ifrag), last_bin(*ifrag) - bin);
            res = &*ifrag;
        }
        if (ifrag != frags.begin() && bin - last_bin(ifrag[-1]) < dist) {
            dist = bin - last_bin(ifrag[-1]);
            res = &ifrag[-1];
        }
        return dist < MAX_BINS ? res : nullptr;
    }

private:
    static constexpr int64_t  BIN = 10;
    static constexpr int64_t  MAX_BINS = 500;
    static constexpr int64_t  READ_OFFSET = 20;
    static constexpr uint32_t MIN_FRAGMENT = 15;

    vector<vector<Fragment>> m_frags;   // by chromid

    static int64_t start_bin(const Fragment &f) { return ((int64_t)f.start + BIN) / BIN; }
    static int64_t end_bin(const Fragment &f) { return ((int64_t)f.end - BIN) / BIN; }
    // in a fragment shorter than 2 bins the bin of the end can come first
    static int64_t first_bin(const Fragment &f) { return min(start_bin(f), end_bin(f)); }
    static int64_t last_bin(const Fragment &f) { return max(start_bin(f), end_bin(f)); }
};

bool starts_with(const char *s, size_t len, const char *prefix)
{
    size_t n = strlen(prefix);
    return len >= n && !memcmp(s, prefix, n);
}

// The value of a decimal number of 1 - 18 digits, -1 if s is not one
int64_t parse_count(const char *s, size_t len)
{
    if (!len || len > 18)
        return -1;

    int64_t v = 0;

    for (size_t i = 0; i < len; ++i) {
        if (s[i] < '0' || s[i] > '9')
            return -1;
        v = v * 10 + (s[i] - '0');
    }
    return v;
}

// The whitespace-separated words of s
vector<string> split_words(const string &s)
{
    istringstream in(s);
    vector<string> words;

    for (string word; in >> word; )
        words.push_back(word);
    return words;
}

// True if fname is a .pairs file: a regular file whose first line starts with "## pairs format"
bool is_pairs_file(const string &fname)
{
    struct stat st;

    if (stat(fname.c_str(), &st) || !S_ISREG(st.st_mode) || !st.st_size)
        return false;

    TextChunkReader reader;
    const char *line;
    size_t len;

    reader.open(fname, TextChunkReader::compression(fname), 0, st.st_size);
    return reader.next(line, len) && starts_with(line, len, "## pairs format");
}

// Reads the header of a .pairs file. min_mapq > 0 needs the mapq1 and mapq2 columns, and strands the strand1 and
// strand2 columns. mismatches receives a line for each chromosome whose size in a #chromsize line differs from the
// database's.
void read_pairs_header(const ImportArgs &args, const string &fname, int64_t min_mapq, bool strands, PairsFile &pf,
                       vector<string> &mismatches)
{
    TextChunkReader reader;
    const char *line;
    size_t len;
    vector<string> colnames;
    bool has_columns = false;
    long lineno = 0;

    pf.compression = TextChunkReader::compression(fname);
    reader.open(fname, pf.compression, 0, BufferedFile::file_size(fname.c_str()));

    while (reader.next(line, len)) {
        ++lineno;
        if (!len)
            continue;
        if (line[0] != '#')
            break;

        string hline(line, len);

        if (starts_with(line, len, "#columns:")) {
            if (has_columns)
                verror("File %s, line %ld: a second #columns line", fname.c_str(), lineno);
            has_columns = true;
            colnames = split_words(hline.substr(strlen("#columns:")));
        } else if (starts_with(line, len, "#chromsize:")) {
            vector<string> words = split_words(hline.substr(strlen("#chromsize:")));
            int64_t size = words.size() == 2 ? parse_count(words[1].c_str(), words[1].size()) : -1;
            int chromid = size >= 0 ? args.chromkey->find_chromid(words[0]) : -1;

            if (chromid >= 0 && (uint64_t)size != args.chromkey->get_chrom_size(chromid) && !pf.header_sizes.count(chromid)) {
                pf.header_sizes[chromid] = size;
                mismatches.push_back(words[0] + " (" + words[1] + " bp in the file, " +
                                     to_string(args.chromkey->get_chrom_size(chromid)) + " in the database)");
            }
        }
    }
    pf.data_offset = reader.read_offset();

    for (int c = 0; c < NUM_PAIRS_COLS; ++c)
        pf.col[c] = -1;

    if (has_columns) {
        for (size_t i = 0; i < colnames.size(); ++i) {
            const string &name = colnames[i];
            int c = -1;

            if (name == "chrom1" || name == "chr1")
                c = PAIRS_CHROM1;
            else if (name == "chrom2" || name == "chr2")
                c = PAIRS_CHROM2;
            else {
                for (int ic = 0; ic < NUM_PAIRS_COLS; ++ic) {
                    if (name == PAIRS_COL_NAMES[ic])
                        c = ic;
                }
                if (!strands && (c == PAIRS_STRAND1 || c == PAIRS_STRAND2))
                    c = -1;
            }

            if (c >= 0) {
                if (pf.col[c] >= 0)
                    verror("File %s: column %s appears more than once in its #columns line", fname.c_str(), name.c_str());
                pf.col[c] = i;
            }
        }

        for (int c = PAIRS_CHROM1; c <= PAIRS_POS2; ++c) {
            if (pf.col[c] < 0)
                verror("File %s: its #columns line has no %s column%s", fname.c_str(), PAIRS_COL_NAMES[c],
                       c == PAIRS_CHROM1 ? " (or chr1)" : c == PAIRS_CHROM2 ? " (or chr2)" : "");
        }
        for (int c = PAIRS_STRAND1; strands && c <= PAIRS_STRAND2; ++c) {
            if (pf.col[c] < 0)
                verror("File %s: its #columns line has no %s column: the strands of the reads are needed to assign them "
                       "to fragment ends (fends)", fname.c_str(), PAIRS_COL_NAMES[c]);
        }
    } else {
        // the columns that the specification reserves
        pf.col[PAIRS_CHROM1] = 1;
        pf.col[PAIRS_POS1] = 2;
        pf.col[PAIRS_CHROM2] = 3;
        pf.col[PAIRS_POS2] = 4;
        if (strands) {
            pf.col[PAIRS_STRAND1] = 5;
            pf.col[PAIRS_STRAND2] = 6;
        }
    }

    if (min_mapq > 0 && (pf.col[PAIRS_MAPQ1] < 0 || pf.col[PAIRS_MAPQ2] < 0))
        verror("File %s has no mapq1 and mapq2 columns, which min_mapq filters by", fname.c_str());

    pf.num_cols = 0;
    for (int c = 0; c < NUM_PAIRS_COLS; ++c) {
        // pair_type is read when a line has it
        if (c < PAIRS_MAPQ1 || (min_mapq > 0 && c <= PAIRS_MAPQ2) || (strands && (c == PAIRS_STRAND1 || c == PAIRS_STRAND2)))
            pf.num_cols = max(pf.num_cols, pf.col[c] + 1);
    }
}

// Cuts a .pairs file into parts of about part_size bytes, after its header. A gzipped file that is not bgzipped
// is one part.
void split_pairs_file(int ifile, const PairsFile &pf, int64_t size, int64_t part_size, vector<InputPart> &parts)
{
    int64_t data_size = size - pf.data_offset;

    if (pf.compression == TextChunkReader::GZIP || data_size <= part_size) {
        parts.push_back(InputPart{ ifile, 0, size, true });
        return;
    }

    int64_t num_parts = (data_size + part_size - 1) / part_size;
    int64_t begin = 0;

    for (int64_t i = 1; i <= num_parts; ++i) {
        int64_t end = i == num_parts ? size : pf.data_offset + (int64_t)((__int128)data_size * i / num_parts);

        parts.push_back(InputPart{ ifile, begin, end, true });
        begin = end;
    }
}

[[noreturn]] void pairs_line_error(const string &fname, long lineno, const char *line, size_t len, const char *what)
{
    if (lineno > 0)
        verror("File %s, line %ld: %s", fname.c_str(), lineno, what);
    verror("File %s, line \"%.*s%s\": %s", fname.c_str(), (int)min(len, (size_t)200), line, len > 200 ? "..." : "", what);
}

// Reads the contacts of a part of a .pairs file into the kid's intermediate files: a contact of value 1 per line,
// unless a chromosome is "!" (an unmapped read in pairtools' files), the database does not have a chromosome
// (noted in chroms), or a MAPQ is below min_mapq. With fragments (nullptr if there are none) the contact is placed at
// the ends of the fragments of its two reads, that of a read being the end its strand points to, and is skipped if a
// read has no fragment or both have the same one. The lines that are marked as duplicates (pair_type "DD") are skipped
// before anything else in them is looked at. Adds the lines of the part to counts.
void read_pairs_part(const ImportArgs &args, const string &fname, const PairsFile &pf, const InputPart &part,
                     int64_t min_mapq, const Fragments *fragments, PairOutFiles &out_files, KidChroms &chroms, int kid,
                     PairsCounts &counts)
{
    struct ChromCache {
        string name;
        int    chromid{-2};
    };

    TextChunkReader reader;
    const char *line;
    size_t len;
    const char *field[NUM_PAIRS_COLS];
    size_t field_len[NUM_PAIRS_COLS];
    const int num_read_cols = max(pf.num_cols, pf.col[PAIRS_TYPE] + 1);
    vector<int> col2field(num_read_cols, -1);
    unordered_map<string, int> chromids;
    ChromCache cache[2];
    bool in_header = part.begin == 0;   // the part that starts the file starts with the header
    bool lineno_known = part.begin == 0;
    long lineno = 0;
    char msg[200];

    for (int c = 0; c < NUM_PAIRS_COLS; ++c) {
        if (pf.col[c] >= 0 && pf.col[c] < num_read_cols)
            col2field[pf.col[c]] = c;
    }

    auto chromid = [&](ChromCache &cc, const char *name, size_t n) {
        if (cc.chromid == -2 || cc.name.size() != n || memcmp(cc.name.data(), name, n)) {
            cc.name.assign(name, n);

            auto ichromid = chromids.find(cc.name);

            if (ichromid == chromids.end()) {
                int id = args.chromkey->find_chromid(cc.name);

                chroms.note(id, cc.name);
                ichromid = chromids.emplace(cc.name, id).first;
            }
            cc.chromid = ichromid->second;
        }
        return cc.chromid;
    };

    reader.open(fname, pf.compression, part.begin, part.end);

    while (reader.next(line, len)) {
        ++lineno;
        if (!(lineno & 4095))
            check_interrupt();

        long where = lineno_known ? lineno : 0;

        if (!len)
            continue;

        if (line[0] == '#') {
            if (in_header)
                continue;
            pairs_line_error(fname, where, line, len, "a header line after the data lines");
        }
        in_header = false;

        const char *p = line;
        const char *end = line + len;
        int icol = 0;

        field_len[PAIRS_TYPE] = 0;
        while (icol < num_read_cols) {
            const char *tab = (const char *)memchr(p, '\t', end - p);
            const char *field_end = tab ? tab : end;

            if (col2field[icol] >= 0) {
                field[col2field[icol]] = p;
                field_len[col2field[icol]] = field_end - p;
            }
            ++icol;
            if (!tab)
                break;
            p = tab + 1;
        }

        if (icol < pf.num_cols) {
            snprintf(msg, sizeof(msg), "%d columns, fewer than the %d the import reads", icol, pf.num_cols);
            pairs_line_error(fname, where, line, len, msg);
        }

        if (field_len[PAIRS_TYPE] == 2 && !memcmp(field[PAIRS_TYPE], "DD", 2)) {
            ++counts.duplicates;
            continue;
        }

        // pairtools writes the side of an unmapped read as chromosome "!"
        if ((field_len[PAIRS_CHROM1] == 1 && *field[PAIRS_CHROM1] == '!') || (field_len[PAIRS_CHROM2] == 1 && *field[PAIRS_CHROM2] == '!'))
            continue;

        int chromid1 = chromid(cache[0], field[PAIRS_CHROM1], field_len[PAIRS_CHROM1]);
        int chromid2 = chromid(cache[1], field[PAIRS_CHROM2], field_len[PAIRS_CHROM2]);

        if (chromid1 < 0 || chromid2 < 0)
            continue;

        if (min_mapq > 0) {
            int64_t mapq1 = parse_count(field[PAIRS_MAPQ1], field_len[PAIRS_MAPQ1]);
            int64_t mapq2 = parse_count(field[PAIRS_MAPQ2], field_len[PAIRS_MAPQ2]);

            if (mapq1 < 0)
                pairs_line_error(fname, where, line, len, "invalid mapq1");
            if (mapq2 < 0)
                pairs_line_error(fname, where, line, len, "invalid mapq2");
            if (mapq1 < min_mapq || mapq2 < min_mapq) {
                ++counts.low_mapq;
                continue;
            }
        }

        int64_t coord[2];
        const int chromids_of_side[2] = { chromid1, chromid2 };

        for (int side = 0; side < 2; ++side) {
            int c = side ? PAIRS_POS2 : PAIRS_POS1;
            int64_t pos = parse_count(field[c], field_len[c]);
            uint64_t chrom_size = args.chromkey->get_chrom_size(chromids_of_side[side]);

            if (pos < 0) {
                snprintf(msg, sizeof(msg), "invalid %s", PAIRS_COL_NAMES[c]);
                pairs_line_error(fname, where, line, len, msg);
            }

            if (pos < 1 || (uint64_t)pos > chrom_size) {
                auto iheader_size = pf.header_sizes.find(chromids_of_side[side]);
                string header_size = iheader_size == pf.header_sizes.end() ? string() :
                    ", " + to_string(iheader_size->second) + " in the file's #chromsize line";

                snprintf(msg, sizeof(msg), "%s %lld is outside %s (1 - %llu in the database%s)", PAIRS_COL_NAMES[c],
                         (long long)pos, args.chromkey->id2chrom(chromids_of_side[side]).c_str(),
                         (unsigned long long)chrom_size, header_size.c_str());
                pairs_line_error(fname, where, line, len, msg);
            }
            coord[side] = pos - 1;
        }

        if (fragments) {
            const Fragments::Fragment *frag[2];

            for (int side = 0; side < 2; ++side) {
                int c = side ? PAIRS_STRAND2 : PAIRS_STRAND1;
                char strand = field_len[c] == 1 ? *field[c] : 0;

                if (strand != '+' && strand != '-') {
                    snprintf(msg, sizeof(msg), "invalid %s: + or - is needed", PAIRS_COL_NAMES[c]);
                    pairs_line_error(fname, where, line, len, msg);
                }
                frag[side] = fragments->find(chromids_of_side[side], coord[side] + 1, strand == '+');
                if (frag[side])
                    coord[side] = strand == '+' ? (int64_t)frag[side]->end - 1 : (int64_t)frag[side]->start;
            }
            if (!frag[0] || !frag[1]) {
                ++counts.unassigned;
                continue;
            }
            if (frag[0] == frag[1]) {
                ++counts.same_fragment;
                continue;
            }
        }

        int64_t coord1 = coord[0];
        int64_t coord2 = coord[1];

        if (chromid1 > chromid2 || (chromid1 == chromid2 && coord1 > coord2)) {
            swap(chromid1, chromid2);
            swap(coord1, coord2);
        }

        write_contact(out_files.get(args.dirname, chromid1, chromid2, kid), coord1, coord2, 1.);
        ++counts.contacts;
    }
}

// STAGE 1, intervals-value format: each kid reads a contiguous block of the parts of the files, in order. A
// contacts file in "intervals-value" format is one part, a .pairs file is cut into parts of about part_size bytes
// (see split_pairs_file). unknown receives the chromosome names of the files that the database does not have, and
// mismatches the chromosomes whose sizes in the #chromsize lines of a .pairs file differ from the database's: the
// file and the chromosomes. counts receives the numbers of lines of the .pairs files. With fragments (nullptr if there
// are none) every file is a .pairs file. Returns the number of chromosome names of the files that the database has.
uint64_t process_contacts_as_intervals(const ImportArgs &args, int64_t min_mapq, int64_t part_size, const Fragments *fragments,
                                       UnknownChroms &unknown, vector<pair<string, string>> &mismatches, PairsCounts &counts)
{
    vector<int64_t> sizes = get_files_sizes(args.files);
    vector<PairsFile> pairs_files(args.files.size());
    vector<InputPart> parts;
    vector<int64_t> part_sizes;

    for (int ifile = 0; ifile < (int)args.files.size(); ++ifile) {
        const string &fname = args.files[ifile];

        if (!is_pairs_file(fname)) {
            if (min_mapq > 0)
                verror("File %s is not a .pairs file: min_mapq filters the contacts of .pairs files only", fname.c_str());
            parts.push_back(InputPart{ ifile, 0, sizes[ifile], false });
            continue;
        }

        vector<string> file_mismatches;

        read_pairs_header(args, fname, min_mapq, fragments != nullptr, pairs_files[ifile], file_mismatches);
        if (!file_mismatches.empty()) {
            string chroms;

            for (size_t i = 0; i < file_mismatches.size(); ++i)
                chroms += (i ? ", " : "") + file_mismatches[i];
            mismatches.emplace_back(fname, chroms);
        }
        split_pairs_file(ifile, pairs_files[ifile], sizes[ifile], part_size, parts);
    }

    for (const InputPart &part : parts)
        part_sizes.push_back(part.end - part.begin);

    vector<int> bounds = split_files(part_sizes, import_num_kids(part_sizes.size()));

    SharedMem counts_shm((bounds.size() - 1) * sizeof(PairsCounts));
    PairsCounts *kids_counts = (PairsCounts *)counts_shm.addr;

    run_kids(bounds.size() - 1, [&](int kid) {
        PairOutFiles out_files;
        KidChroms chroms;
        int64_t start1, start2, end1, end2;
        float val;

        for (int ipart = bounds[kid]; ipart < bounds[kid + 1]; ++ipart) {
            const InputPart &part = parts[ipart];

            if (part.pairs) {
                read_pairs_part(args, args.files[part.ifile], pairs_files[part.ifile], part, min_mapq, fragments, out_files,
                                chroms, kid, kids_counts[kid]);
                continue;
            }

            vector<string> fields;
            long lineno = 0;
            BufferedFile infile;
            int chromid1, chromid2, res;

            if (!open_intervals_file(infile, args.files[part.ifile], fields, lineno))
                continue;

            while ((res = read_interval_line(args, infile, fields, lineno, chroms, chromid1, chromid2, start1, end1, start2, end2, val))) {
                if (res < 0)
                    continue;

                int64_t coord1 = (start1 + end1) / 2;
                int64_t coord2 = (start2 + end2) / 2;

                if (chromid1 > chromid2 || (chromid1 == chromid2 && coord1 > coord2)) {
                    swap(chromid1, chromid2);
                    swap(coord1, coord2);
                }

                write_contact(out_files.get(args.dirname, chromid1, chromid2, kid), coord1, coord2, val);
            }
        }
        out_files.close();
        chroms.save(args.dirname, kid);
        return (char)0;
    });
    for (size_t kid = 0; kid + 1 < bounds.size(); ++kid) {
        counts.contacts += kids_counts[kid].contacts;
        counts.duplicates += kids_counts[kid].duplicates;
        counts.low_mapq += kids_counts[kid].low_mapq;
        counts.unassigned += kids_counts[kid].unassigned;
        counts.same_fragment += kids_counts[kid].same_fragment;
    }

    set<int> matched;
    load_kid_chroms(args.dirname, bounds.size() - 1, matched, unknown);
    return matched.size();
}

// The largest fend id accepted
const int64_t MAX_FEND_ID = INT32_MAX;

// R misha's FendIndex (GTrack2DImportContacts.cpp). The chromosome and coordinate of each fend, by fend
// id. Held in arrays indexed by the id (12 bytes an id) while the ids are dense enough, as real fends
// files number their fends 1..N; once an id would make the arrays too sparse for the number of fends
// (ids near 1e9 would take 12 GB), in a hash table, and back in arrays as soon as the fends added since
// make the ids dense again (a file not sorted by id can start with large ids). The two thresholds differ
// by a factor of 2, so that the number of fends at least doubles between two switches: each switch
// copies every fend.
class FendIndex {
public:
    enum { NOT_LISTED = -2, UNKNOWN_CHROM = -1 };

    // Adds a fend; returns false if the id is already there
    bool add(int64_t id, int chromid, int64_t coord)
    {
        ++m_num_fends;
        m_max_id = max(m_max_id, id);
        if (m_sparse) {
            bool added = m_map.emplace(id, Fend{ chromid, coord }).second;
            if ((uint64_t)m_max_id < max(MIN_DENSE_IDS, DENSE_IDS_PER_FEND * m_num_fends))
                to_dense();
            return added;
        }

        if ((uint64_t)id >= m_chromids.size()) {
            if ((uint64_t)id >= max(MIN_DENSE_IDS, MAX_IDS_PER_FEND * m_num_fends)) {
                to_sparse();
                return m_map.emplace(id, Fend{ chromid, coord }).second;
            }
            // grow only: the ids need not be sorted, and shrinking would drop the fends read so far
            m_chromids.resize(id + 1, NOT_LISTED);
            m_coords.resize(id + 1);
        }
        if (m_chromids[id] != NOT_LISTED)
            return false;
        m_chromids[id] = chromid;
        m_coords[id] = coord;
        return true;
    }

    // The chromosome of the fend (NOT_LISTED if the file does not list it) and its coordinate
    int chromid(int64_t id) const
    {
        if (m_sparse) {
            auto it = m_map.find(id);
            return it == m_map.end() ? NOT_LISTED : it->second.chromid;
        }
        return id >= 0 && (uint64_t)id < m_chromids.size() ? m_chromids[id] : NOT_LISTED;
    }

    int64_t coord(int64_t id) const { return m_sparse ? m_map.find(id)->second.coord : m_coords[id]; }

    // Calls f(id) on every fend, in no particular order
    template <typename F>
    void for_each(F f) const
    {
        for (const auto &fend : m_map)
            f(fend.first);
        for (size_t id = 0; id < m_chromids.size(); ++id) {
            if (m_chromids[id] != NOT_LISTED)
                f((int64_t)id);
        }
    }

private:
    struct Fend {
        int     chromid;
        int64_t coord;
    };

    // Arrays of MIN_DENSE_IDS ids are kept whatever the number of fends. Past that, an id of
    // MAX_IDS_PER_FEND ids a fend or more moves the fends to the hash table, and they move back once the
    // largest id is below DENSE_IDS_PER_FEND ids a fend.
    static constexpr uint64_t MIN_DENSE_IDS = 1 << 24;
    static constexpr uint64_t MAX_IDS_PER_FEND = 8;
    static constexpr uint64_t DENSE_IDS_PER_FEND = 4;

    bool                              m_sparse{false};
    uint64_t                          m_num_fends{0};
    int64_t                           m_max_id{-1};
    vector<int>                       m_chromids;
    vector<int64_t>                   m_coords;
    unordered_map<int64_t, Fend>      m_map;

    void to_sparse()
    {
        m_map.reserve(m_num_fends);
        for (size_t id = 0; id < m_chromids.size(); ++id) {
            if (m_chromids[id] != NOT_LISTED)
                m_map.emplace(id, Fend{ m_chromids[id], m_coords[id] });
        }
        vector<int>().swap(m_chromids);
        vector<int64_t>().swap(m_coords);
        m_sparse = true;
    }

    void to_dense()
    {
        m_chromids.assign(m_max_id + 1, NOT_LISTED);
        m_coords.assign(m_max_id + 1, 0);
        for (const auto &fend : m_map) {
            m_chromids[fend.first] = fend.second.chromid;
            m_coords[fend.first] = fend.second.coord;
        }
        unordered_map<int64_t, Fend>().swap(m_map);
        m_sparse = false;
    }
};

// Reads a fends file. unknown receives its chromosome names that the database does not have. Returns the number of
// its chromosomes that the database has.
uint64_t read_fends_file(const ImportArgs &args, const char *fends_fname, FendIndex &fends, UnknownChroms &unknown)
{
    enum { COL_FEND, COL_CHR, COL_COORD, NUM_FENDS_COLS };
    const char *FENDS_COLS[] = { "fend", "chr", "coord" };
    vector<int> fends_col_idx;
    unsigned fends_cols_total;
    vector<string> fields;
    BufferedFile fends_file;

    fends_cols_total = read_header(fends_file, fends_fname, "fragment ends", FENDS_COLS, NUM_FENDS_COLS, fends_col_idx);

    // chromid of a fend: FendIndex::NOT_LISTED, FendIndex::UNKNOWN_CHROM, or the chromosome of the fend
    set<int> matched_chromids;
    int64_t lineno;
    char *endptr;
    int64_t fendid;
    int64_t coord;

    lineno = 1;
    while (1) {
        lineno++;
        split_line(fends_file, fields, '\t');
        if (fields.empty())
            break;

        if (fields.size() != fends_cols_total)
            verror("Error reading fragment ends file %s, line %ld: invalid file format", fends_fname, (long)lineno);

        const char *fendid_str = fields[fends_col_idx[COL_FEND]].c_str();
        const char *chr_str = fields[fends_col_idx[COL_CHR]].c_str();
        const char *coord_str = fields[fends_col_idx[COL_COORD]].c_str();

        errno = 0;
        fendid = strtoll(fendid_str, &endptr, 10);
        if (*endptr || endptr == fendid_str)
            verror("Error reading fragment ends file %s, line %ld: invalid %s", fends_fname, (long)lineno, FENDS_COLS[COL_FEND]);

        if (fendid < 0 || errno == ERANGE || fendid > MAX_FEND_ID)
            verror("Error reading fragment ends file %s, line %ld: %s %s is out of range (0 - %lld)", fends_fname, (long)lineno,
                   FENDS_COLS[COL_FEND], fendid_str, (long long)MAX_FEND_ID);

        if (fends.chromid(fendid) != FendIndex::NOT_LISTED)
            verror("Error reading fragment ends file %s, line %ld: %s %lld appears more than once", fends_fname, (long)lineno,
                   FENDS_COLS[COL_FEND], (long long)fendid);

        // Use chromosome name as-is (no forced chr prefix)
        int chromid = args.chromkey->find_chromid(chr_str);
        if (chromid < 0)
            chromid = FendIndex::UNKNOWN_CHROM;

        coord = strtoll(coord_str, &endptr, 10);
        if (*endptr)
            verror("Error reading fragment ends file %s, line %ld: invalid %s", fends_fname, (long)lineno, FENDS_COLS[COL_COORD]);

        if (chromid == FendIndex::UNKNOWN_CHROM)
            unknown.record(chr_str);
        else if (coord < 0 || coord >= (int64_t)args.chromkey->get_chrom_size(chromid))
            verror("Error reading fragment ends file %s, line %ld: %s is out of range", fends_fname, (long)lineno, FENDS_COLS[COL_COORD]);
        else
            matched_chromids.insert(chromid);

        fends.add(fendid, chromid, coord);
        check_interrupt();
    }
    fends_file.close();
    return matched_chromids.size();
}

// The fragments of a fends file, on the chromosomes that the database has: fends 2f and 2f + 1 are the first and the
// last base of fragment f, as gdb_install_redb and the scripts of the schic2 / umi4cPackage pipelines number them.
void fends_to_fragments(const GenomeChromKey &chromkey, const char *fends_fname, const FendIndex &fends, Fragments &fragments)
{
    fends.for_each([&](int64_t id) {
        const int64_t partner = id ^ 1;
        const int chromid = fends.chromid(id);
        const int partner_chromid = fends.chromid(partner);

        if (partner_chromid == FendIndex::NOT_LISTED)
            verror("Fragment ends file %s: fend %lld is listed without fend %lld, the other end of its fragment", fends_fname,
                   (long long)id, (long long)partner);
        if (chromid != partner_chromid)
            verror("Fragment ends file %s: fends %lld and %lld are the two ends of a fragment but lie on different chromosomes",
                   fends_fname, (long long)(id & ~1LL), (long long)(id | 1));
        if (chromid < 0 || (id & 1))
            return;

        const int64_t start = fends.coord(id);
        const int64_t end = fends.coord(partner) + 1;

        if (end <= start)
            verror("Fragment ends file %s: fend %lld, the end of a fragment, lies before fend %lld, its start", fends_fname,
                   (long long)partner, (long long)id);
        fragments.add(chromid, start, end);
        check_interrupt();
    });
    fragments.finalize(chromkey, fends_fname);
}

// STAGE 1, fends-value format: the fends file is read here, then each kid reads a contiguous block of the
// contacts files. unknown receives the chromosome names of the fends file that the database does not have; the
// contacts of their fends are skipped. Returns the number of chromosomes of the fends file that the database has.
uint64_t process_contacts_as_fends(const ImportArgs &args, const char *fends_fname, UnknownChroms &unknown)
{
    enum { COL_FEND1, COL_FEND2, COL_COUNT, NUM_CONTACTS_COLS };
    const char *CONTACTS_COLS[] = { "fend1", "fend2", "count" };

    vector<int64_t> sizes = get_files_sizes(args.files);
    FendIndex fends;
    uint64_t num_matched = read_fends_file(args, fends_fname, fends, unknown);
    vector<int> bounds = split_files(sizes, import_num_kids(sizes.size()));

    run_kids(bounds.size() - 1, [&](int kid) {
        PairOutFiles out_files;
        vector<string> fields;
        int64_t lineno;
        char *endptr;
        float value;

        for (int icontact_file = bounds[kid]; icontact_file < bounds[kid + 1]; ++icontact_file) {
            int64_t fend1, fend2;
            const char *contacts_fname = args.files[icontact_file].c_str();
            vector<int> contacts_col_idx;
            unsigned contacts_cols_total;
            BufferedFile contacts_file;

            contacts_cols_total = read_header(contacts_file, contacts_fname, "contacts", CONTACTS_COLS, NUM_CONTACTS_COLS, contacts_col_idx);

            lineno = 1;
            while (1) {
                lineno++;
                split_line(contacts_file, fields, '\t');
                if (fields.empty())
                    break;

                if (fields.size() != contacts_cols_total)
                    verror("Error reading contacts ends file %s, line %ld: invalid file format", contacts_fname, (long)lineno);

                const char *fend1_str = fields[contacts_col_idx[COL_FEND1]].c_str();
                const char *fend2_str = fields[contacts_col_idx[COL_FEND2]].c_str();
                const char *value_str = fields[contacts_col_idx[COL_COUNT]].c_str();

                fend1 = strtoll(fend1_str, &endptr, 10);
                if (*endptr)
                    verror("Error reading contacts file %s, line %ld: invalid %s", contacts_fname, (long)lineno, CONTACTS_COLS[COL_FEND1]);
                int chromid1 = fends.chromid(fend1);
                if (chromid1 < 0)
                    continue;

                fend2 = strtoll(fend2_str, &endptr, 10);
                if (*endptr)
                    verror("Error reading contacts file %s, line %ld: invalid %s", contacts_fname, (long)lineno, CONTACTS_COLS[COL_FEND2]);
                int chromid2 = fends.chromid(fend2);
                if (chromid2 < 0)
                    continue;

                value = strtod(value_str, &endptr);
                if (*endptr)
                    verror("Error reading contacts file %s, line %ld: invalid %s", contacts_fname, (long)lineno, CONTACTS_COLS[COL_COUNT]);

                int64_t coord1 = fends.coord(fend1);
                int64_t coord2 = fends.coord(fend2);
                if (chromid1 > chromid2 || (chromid1 == chromid2 && coord1 > coord2)) {
                    swap(chromid1, chromid2);
                    swap(coord1, coord2);
                }

                write_contact(out_files.get(args.dirname, chromid1, chromid2, kid), coord1, coord2, value);
                check_interrupt();
            }
        }
        out_files.close();
        return (char)0;
    });
    return num_matched;
}

// The number of subtrees of a pair's quad trees: a cis pair holds every contact twice, mirrored around the diagonal
int64_t contacts_num_subtrees(const ImportArgs &args, const PairFiles &pair_files)
{
    int64_t num_contacts = pair_files.size / CONTACT_RECORD_SIZE;

    return pair_num_subtrees(args, pair_files.chromid1 == pair_files.chromid2 ? 2 * num_contacts : num_contacts);
}

// STAGE 2 for a chromosome pair whose quad trees have several subtrees: splits its contacts into one file per
// subtree, mirrored around the diagonal in a cis pair. Returns the number of contacts of the largest subtree,
// which the memory of the pair is estimated by.
uint64_t split_contacts_pair(const ImportArgs &args, const PairFiles &pair_files)
{
    int chromid1 = pair_files.chromid1;
    int chromid2 = pair_files.chromid2;
    int64_t num_subtrees = contacts_num_subtrees(args, pair_files);
    Rectangles subarenas = PointsQuadTreeCachedSerializer::split_arena(0, 0, args.chromkey->get_chrom_size(chromid1),
                                                                        args.chromkey->get_chrom_size(chromid2), num_subtrees);
    BufferedFiles subtrees_files(num_subtrees);
    vector<uint64_t> num_contacts(num_subtrees, 0);

    for (uint64_t i = 0; i < subtrees_files.size(); ++i) {
        string fname = subtree_file_name(args.dirname, chromid1, chromid2, i);

        subtrees_files[i] = new BufferedFile();
        if (subtrees_files[i]->open(fname.c_str(), "w"))
            verror("Opening an intermediate file %s: %s\n", fname.c_str(), strerror(errno));
    }

    auto write_to_subtree = [&](int64_t coord1, int64_t coord2, float value) {
        Point point(coord1, coord2);
        for (Rectangles::const_iterator isubarena = subarenas.begin(); isubarena != subarenas.end(); ++isubarena) {
            if (point.do_intersect(*isubarena)) {
                write_contact(*subtrees_files[isubarena - subarenas.begin()], coord1, coord2, value);
                num_contacts[isubarena - subarenas.begin()]++;
                break;
            }
        }
    };

    for_each_contact(pair_files.files, [&](int64_t coord1, int64_t coord2, float value) {
        write_to_subtree(coord1, coord2, value);

        // if it's a pair of identical chromosomes, mirror the contact around the diagonal
        if (chromid1 == chromid2 && coord1 != coord2)
            write_to_subtree(coord2, coord1, value);
    });

    for (uint64_t i = 0; i < subtrees_files.size(); ++i) {
        if (subtrees_files[i]->close())
            verror("Writing an intermediate file %s: %s\n", subtrees_files[i]->file_name().c_str(), strerror(errno));
    }

    return *max_element(num_contacts.begin(), num_contacts.end());
}

// STAGE 3 for one chromosome pair: builds its quad trees from its intermediate files, or from its subtree files
// if split_contacts_pair split it.
void write_contacts_pair(const ImportArgs &args, const PairFiles &pair_files, bool allow_duplicates)
{
    int chromid1 = pair_files.chromid1;
    int chromid2 = pair_files.chromid2;
    int64_t size1 = args.chromkey->get_chrom_size(chromid1);
    int64_t size2 = args.chromkey->get_chrom_size(chromid2);
    int64_t num_subtrees = contacts_num_subtrees(args, pair_files);
    BufferedFile file1, file2;
    PointsQuadTreeCachedSerializer qtree_serializer1, qtree_serializer2;

    write_signature(file1, pair_track_file(args, chromid1, chromid2), POINTS_SIGNATURE);
    qtree_serializer1.begin(file1, 0, 0, size1, size2, (unsigned)num_subtrees, false, TRACK_CHUNK_SIZE, TRACK_NUM_CHUNKS);

    if (chromid1 != chromid2) {
        write_signature(file2, pair_track_file(args, chromid2, chromid1), POINTS_SIGNATURE);
        qtree_serializer2.begin(file2, 0, 0, size2, size1, (unsigned)num_subtrees, false, TRACK_CHUNK_SIZE, TRACK_NUM_CHUNKS);
    }

    struct Contact {
        uint64_t coord1;
        uint64_t coord2;
        float value;
    };

    // Read the contacts of a subtree, sum up the duplicates and insert them to StatQuadTreeCachedSerializer
    // in coordinate order, as R misha 5.15.1 does. A hash map used to sum them, and its iteration order, which
    // depends on the C++ library, decided the bytes of the track files. Sorting needs less memory than the map did.
    for (const vector<string> &srcs : subtree_sources(args, pair_files, num_subtrees)) {
        uint64_t num_records = 0;

        for (const string &fname : srcs) {
            struct stat st;

            if (stat(fname.c_str(), &st))
                verror("Accessing an intermediate file %s: %s\n", fname.c_str(), strerror(errno));
            num_records += st.st_size / CONTACT_RECORD_SIZE;
        }

        vector<Contact> contacts;
        contacts.reserve(num_records);
        for_each_contact(srcs, [&](int64_t coord1, int64_t coord2, float value) {
            contacts.push_back(Contact{(uint64_t)coord1, (uint64_t)coord2, value});
        });

        // stable: the duplicates of a contact are summed in the order they were read
        stable_sort(contacts.begin(), contacts.end(), [](const Contact &a, const Contact &b) {
            return a.coord1 < b.coord1 || (a.coord1 == b.coord1 && a.coord2 < b.coord2);
        });

        for (size_t i = 0; i < contacts.size(); ) {
            int64_t coord1 = contacts[i].coord1;
            int64_t coord2 = contacts[i].coord2;
            double sum = contacts[i].value;
            size_t j = i + 1;

            for (; j < contacts.size() && contacts[j].coord1 == contacts[i].coord1 && contacts[j].coord2 == contacts[i].coord2; ++j)
                sum += contacts[j].value;

            if (j - i > 1 && !allow_duplicates)
                verror("Duplicated contact (%s, %ld)-(%s, %ld)", args.chromkey->id2chrom(chromid1).c_str(), (long)coord1,
                       args.chromkey->id2chrom(chromid2).c_str(), (long)coord2);

            float value = sum;

            qtree_serializer1.insert(PointsQuadTree::ValueType(coord1, coord2, value));

            if (chromid1 != chromid2)
                qtree_serializer2.insert(PointsQuadTree::ValueType(coord2, coord1, value));
            else if (num_subtrees == 1 && coord1 != coord2)
                qtree_serializer1.insert(PointsQuadTree::ValueType(coord2, coord1, value));

            i = j;
            check_interrupt();
        }

        check_interrupt();
    }

    qtree_serializer1.end();
    close_chk(file1);

    if (chromid1 != chromid2) {
        qtree_serializer2.end();
        close_chk(file2);
    }
}

//------------------------------- gtrack_2d_import_cool: pixels of a cooler file ---------------------
//
// cool.py writes the intermediate file of each chromosome pair: a record per pixel, the ids of its two bins in the
// arrays of the bins' coordinates and its value. Each pixel is a rectangle, its first bin on the pair's first
// chromosome. With a symmetric matrix the file holds one triangle of it: a pixel off the diagonal is also written
// mirrored, in the same quad tree in a cis pair and in the quad tree of the opposite pair in a trans pair.

struct PixelRecord {
    uint32_t bin1;
    uint32_t bin2;
    float    val;
};

// Peak memory of building a chromosome pair, in bytes per pixel (see pair_mem): two rectangles, the pixel and its
// mirror image, in one quad tree or in two
const uint64_t PIXEL_MEM = 2 * RECT_MEM;
static_assert(sizeof(PixelRecord) == 12, "cool.py writes records of 12 bytes");

struct CoolBins {
    const int64_t *start;
    const int64_t *end;
    size_t         num;
    bool           symmetric;
};

// Number of rectangles in the (larger) quad tree of a pixel
int64_t pixel_num_rects(const CoolBins &bins, const PairFiles &pair_files)
{
    return bins.symmetric && pair_files.chromid1 == pair_files.chromid2 ? 2 : 1;
}

int64_t pixels_num_subtrees(const ImportArgs &args, const CoolBins &bins, const PairFiles &pair_files)
{
    return pair_num_subtrees(args, pair_files.size / (int64_t)sizeof(PixelRecord) * pixel_num_rects(bins, pair_files));
}

// Calls f(rectangle, value) on every pixel of the intermediate files, in order, and deletes each file once it is read
template <typename F>
void for_each_pixel(const ImportArgs &args, const CoolBins &bins, const PairFiles &pair_files, F f)
{
    const int64_t size1 = args.chromkey->get_chrom_size(pair_files.chromid1);
    const int64_t size2 = args.chromkey->get_chrom_size(pair_files.chromid2);

    auto check_bin = [&](uint32_t bin, int chromid, int64_t size) {
        if (bin >= bins.num)
            verror("Invalid bin %u in an intermediate file", bin);
        if (bins.end[bin] > size)
            verror("The bin (%s, %ld, %ld) of the cooler file exceeds the chromosome's size in the database, %ld",
                   args.chromkey->id2chrom(chromid).c_str(), (long)bins.start[bin], (long)bins.end[bin], (long)size);
    };

    for (const string &fname : pair_files.files) {
        BufferedFile file;
        PixelRecord rec;

        if (file.open(fname.c_str(), "r"))
            verror("Opening an intermediate file %s: %s\n", fname.c_str(), strerror(errno));

        while (file.read(&rec, sizeof(rec)) == sizeof(rec)) {
            check_bin(rec.bin1, pair_files.chromid1, size1);
            check_bin(rec.bin2, pair_files.chromid2, size2);
            f(Rectangle(bins.start[rec.bin1], bins.start[rec.bin2], bins.end[rec.bin1], bins.end[rec.bin2]), rec.val);
            check_interrupt();
        }
        if (file.error())
            verror("Reading file %s: %s\n", fname.c_str(), strerror(errno));
        file.close();
        unlink(fname.c_str());
    }
}

// Calls f on the rectangle, and on its mirror image if a cis pair holds it too
template <typename F>
void with_mirror(const CoolBins &bins, const PairFiles &pair_files, const Rectangle &rect, F f)
{
    f(rect);
    if (pixel_num_rects(bins, pair_files) == 2 && !(rect.x1 == rect.y1 && rect.x2 == rect.y2))
        f(Rectangle(rect.y1, rect.x1, rect.y2, rect.x2));
}

// STAGE 2 for a chromosome pair whose quad tree has several subtrees: as split_pair. The subtree files hold
// intervals, mirrored in a cis pair. Returns the number of pixels that the memory of the pair is estimated by.
uint64_t split_pixels_pair(const ImportArgs &args, const CoolBins &bins, const PairFiles &pair_files)
{
    int chromid1 = pair_files.chromid1;
    int chromid2 = pair_files.chromid2;
    int64_t num_subtrees = pixels_num_subtrees(args, bins, pair_files);
    Rectangles subarenas = RectsQuadTreeCachedSerializer::split_arena(0, 0, args.chromkey->get_chrom_size(chromid1),
                                                                       args.chromkey->get_chrom_size(chromid2), num_subtrees);
    BufferedFiles subtrees_files(num_subtrees);
    vector<uint64_t> num_records(num_subtrees, 0);
    uint64_t num_border = 0;

    for (uint64_t i = 0; i < subtrees_files.size(); ++i) {
        string fname = subtree_file_name(args.dirname, chromid1, chromid2, i);

        subtrees_files[i] = new BufferedFile();
        if (subtrees_files[i]->open(fname.c_str(), "w"))
            verror("Opening an intermediate file %s: %s\n", fname.c_str(), strerror(errno));
    }

    for_each_pixel(args, bins, pair_files, [&](const Rectangle &pixel, float val) {
        with_mirror(bins, pair_files, pixel, [&](const Rectangle &rect) {
            for (size_t i = 0; i < subarenas.size(); ++i) {
                if (rect.do_intersect(subarenas[i])) {
                    write_interval(*subtrees_files[i], rect.x1, rect.x2, rect.y1, rect.y2, val);
                    num_records[i]++;
                    num_border += !rect.is_inside(subarenas[i]);
                    break;
                }
            }
        });
    });

    for (uint64_t i = 0; i < subtrees_files.size(); ++i) {
        if (subtrees_files[i]->close())
            verror("Writing an intermediate file %s: %s\n", subtrees_files[i]->file_name().c_str(), strerror(errno));
    }

    uint64_t num_rects = *max_element(num_records.begin(), num_records.end()) + num_border;
    return num_rects / pixel_num_rects(bins, pair_files) + 1;
}

// STAGE 3 for one chromosome pair: builds its quad tree, and that of the opposite pair in a trans pair of a
// symmetric matrix, from its intermediate files, or from its subtree files if split_pixels_pair split it.
void write_pixels_pair(const ImportArgs &args, const CoolBins &bins, const PairFiles &pair_files)
{
    int chromid1 = pair_files.chromid1;
    int chromid2 = pair_files.chromid2;
    int64_t size1 = args.chromkey->get_chrom_size(chromid1);
    int64_t size2 = args.chromkey->get_chrom_size(chromid2);
    int64_t num_subtrees = pixels_num_subtrees(args, bins, pair_files);
    bool both_pairs = bins.symmetric && chromid1 != chromid2;
    BufferedFile file1, file2;
    RectsQuadTreeCachedSerializer serializer1, serializer2;

    write_signature(file1, pair_track_file(args, chromid1, chromid2), RECTS_SIGNATURE);
    serializer1.begin(file1, 0, 0, size1, size2, (unsigned)num_subtrees, true, TRACK_CHUNK_SIZE, TRACK_NUM_CHUNKS);

    if (both_pairs) {
        write_signature(file2, pair_track_file(args, chromid2, chromid1), RECTS_SIGNATURE);
        serializer2.begin(file2, 0, 0, size2, size1, (unsigned)num_subtrees, true, TRACK_CHUNK_SIZE, TRACK_NUM_CHUNKS);
    }

    auto insert = [&](const Rectangle &rect, float val) {
        serializer1.insert(RectsQuadTree::ValueType(rect.x1, rect.y1, rect.x2, rect.y2, val));
        if (both_pairs)
            serializer2.insert(RectsQuadTree::ValueType(rect.y1, rect.x1, rect.y2, rect.x2, val));
    };

    if (num_subtrees > 1) {
        for (const vector<string> &srcs : subtree_sources(args, pair_files, num_subtrees))
            for_each_interval(srcs, [&](int64_t start1, int64_t end1, int64_t start2, int64_t end2, float val) {
                insert(Rectangle(start1, start2, end1, end2), val);
            });
    } else {
        for_each_pixel(args, bins, pair_files, [&](const Rectangle &pixel, float val) {
            with_mirror(bins, pair_files, pixel, [&](const Rectangle &rect) { insert(rect, val); });
        });
    }

    serializer1.end();
    close_chk(file1);

    if (both_pairs) {
        serializer2.end();
        close_chk(file2);
    }
}

// Stages 2 and 3 of the imports: split the pairs of several subtrees, then build the pairs.
// num_subtrees(pair), split(pair) and build(pair) are the import's; bytes_per_record its memory estimate.
void split_and_build(const ImportArgs &args, const vector<PairFiles> &pairs, int64_t record_size,
                     const function<int64_t(const PairFiles &)> &num_subtrees,
                     const function<uint64_t(const PairFiles &)> &split, uint64_t bytes_per_record,
                     const function<void(const PairFiles &)> &build)
{
    // the records that the memory estimate of each pair counts: all of them, or those of its largest subtree
    vector<uint64_t> part_records;

    // STAGE 2: split the pairs of several subtrees into one file per subtree. Each stage has its own PyMisha:
    // the multitasking state (shared memory, kid bookkeeping) is set up once per PyMisha.
    {
        PyMisha pymisha(true);
        vector<PairFiles> split_list;
        vector<int> split_idx;
        uint64_t num_split_records = 0;

        for (size_t ipair = 0; ipair < pairs.size(); ++ipair) {
            int64_t num_records = pairs[ipair].size / record_size;

            part_records.push_back(num_records);
            if (num_subtrees(pairs[ipair]) > 1) {
                split_list.push_back(pairs[ipair]);
                split_idx.push_back(ipair);
                num_split_records += num_records;
            }
        }

        if (!split_list.empty()) {
            int num_kids = import_num_kids(min((uint64_t)split_list.size(), num_split_records / MIN_RECORDS_PER_PROCESS));
            vector<uint64_t> res = split_pairs(split_list, num_kids, split);

            for (size_t i = 0; i < split_list.size(); ++i)
                part_records[split_idx[i]] = res[i];
        }
        check_interrupt();
    }

    // STAGE 3: build the quad trees
    {
        PyMisha pymisha(true);
        uint64_t num_records = 0;

        for (const PairFiles &pair_files : pairs)
            num_records += pair_files.size / record_size;

        int num_kids = import_num_kids(min((uint64_t)pairs.size(), num_records / MIN_RECORDS_PER_PROCESS));
        vector<uint64_t> mem;

        for (uint64_t num_part_records : part_records)
            mem.push_back(pair_mem(num_part_records, bytes_per_record));

        build_pairs(args, pairs, mem, num_kids, build);
    }
}

// Sets the arguments that every import has
void set_import_args(ImportArgs &args, const char *dir_str, long long max_data_size, long long max_mem_usage_kb)
{
    if (!g_pmdb || !g_pmdb->is_initialized())
        verror("Database not initialized. Call gdb_init() first.");

    args.dirname = dir_str;
    args.max_data_size = max_data_size < 0 ? 0 : (uint64_t)max_data_size;
    // gmax.mem.usage is in KB
    args.max_mem_usage = max_mem_usage_kb < 0 ? (uint64_t)-1 : (uint64_t)max_mem_usage_kb * 1000;
    args.chromkey = &g_pmdb->chromkey();
}

// Reads the arguments shared by the imports of text files
void read_import_args(ImportArgs &args, const char *dir_str, PyObject *files_obj, long long max_data_size, long long max_mem_usage_kb)
{
    set_import_args(args, dir_str, max_data_size, max_mem_usage_kb);

    PMPY seq(PySequence_Fast(files_obj, "files must be a sequence of strings"), true);
    if (!seq)
        verror("files must be a sequence of strings");
    for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(*seq); ++i) {
        const char *s = PyUnicode_AsUTF8(PySequence_Fast_GET_ITEM(*seq, i));
        if (!s)
            verror("files must be a sequence of strings");
        args.files.emplace_back(s);
    }
    if (args.files.empty())
        verror("Files argument is not a vector of strings");
}

} // namespace

// pm_track_2d_import_files(track_dir, files, max_data_size, max_mem_usage_kb) -> dict
//
// gtrack_2d_import: reads the files (header chrom1 .. end2, then the value) and writes the pair files of the
// track into track_dir, which exists. A POINTS track if every interval is 1 x 1, a RECTS track otherwise.
// Intervals on a chromosome the database does not have are skipped. Returns the import_chroms_result; nothing
// is written when no chromosome pair got data.
PyObject *pm_track_2d_import_files(PyObject *self, PyObject *args)
{
    (void)self;
    try {
        const char *dir_str;
        PyObject *files_obj;
        long long max_data_size, max_mem_usage_kb;
        ImportArgs import_args;
        vector<PairFiles> pairs;
        UnknownChroms unknown;
        uint64_t num_matched;
        bool are_all_points = true;

        if (!PyArg_ParseTuple(args, "sOLL", &dir_str, &files_obj, &max_data_size, &max_mem_usage_kb))
            return nullptr;

        // STAGE 1: read the input files and split them into binary files each holding the intervals of a
        // chromosome pair. Each kid reads a contiguous block of the files.
        {
            PyMisha pymisha(true);

            read_import_args(import_args, dir_str, files_obj, max_data_size, max_mem_usage_kb);

            vector<int64_t> sizes = get_files_sizes(import_args.files);
            vector<int> bounds = split_files(sizes, import_num_kids(sizes.size()));
            vector<char> kids_all_points = run_kids(bounds.size() - 1, [&](int kid) {
                    return (char)read_input_files(import_args, bounds[kid], bounds[kid + 1], kid);
                });

            for (char kid_all_points : kids_all_points)
                are_all_points &= (bool)kid_all_points;

            set<int> matched;
            load_kid_chroms(import_args.dirname, bounds.size() - 1, matched, unknown);
            num_matched = matched.size();
            pairs = list_pair_files(import_args.dirname);
            check_interrupt();
        }

        if (!pairs.empty())
            split_and_build(import_args, pairs, INTERVAL_RECORD_SIZE,
                [&](const PairFiles &pair_files) { return pair_num_subtrees(import_args, pair_files.size / INTERVAL_RECORD_SIZE); },
                [&](const PairFiles &pair_files) { return split_pair(import_args, pair_files); },
                are_all_points ? POINT_MEM : RECT_MEM,
                [&](const PairFiles &pair_files) { write_pair(import_args, pair_files, are_all_points); });

        return import_chroms_result(unknown, num_matched, pairs);
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return nullptr;
    } catch (const std::bad_alloc &) {
        PyMisha::handle_error("Out of memory");
        return nullptr;
    }
}

// pm_track_2d_import_contacts_files(track_dir, contacts, fends, allow_duplicates, max_data_size, max_mem_usage_kb,
//                                   min_mapq=0, pairs_part_size=32 MB) -> dict
//
// gtrack_import_contacts: reads the contacts files ("intervals-value" format or .pairs files if fends is None,
// "fends-value" or .pairs files otherwise) and writes the pair files of a POINTS track into track_dir, which exists.
// Contacts on a chromosome the database does not have are skipped, and so are the contacts of a .pairs file with a
// MAPQ below min_mapq, those marked as duplicates (pair_type DD) and, with fends, those that have no two fragment
// ends to be placed at (see read_pairs_part). min_mapq > 0 requires every file to be a .pairs file with mapq1 and
// mapq2 columns. A .pairs file is read in parts of about pairs_part_size bytes. Returns the import_chroms_result, the
// chromosome names those of the fends file if the files are in "fends-value" format, and besides
//   "chromsize_mismatches"  a (file, chromosomes) tuple for each .pairs file whose #chromsize lines give other sizes
//                           than the database's
//   "num_contacts", "num_duplicates", "num_low_mapq", "num_unassigned", "num_same_fragment"
//                           the PairsCounts of the .pairs files
//   "fends_chroms"          the import_chroms_result of the fends file, None unless .pairs files are read with fends
// Nothing is written when no chromosome pair got data.
PyObject *pm_track_2d_import_contacts_files(PyObject *self, PyObject *args)
{
    (void)self;
    try {
        const char *dir_str;
        PyObject *files_obj, *fends_obj;
        int allow_duplicates;
        long long max_data_size, max_mem_usage_kb;
        long long min_mapq = 0, pairs_part_size = 32 << 20;
        ImportArgs import_args;
        vector<PairFiles> pairs;
        UnknownChroms unknown;
        uint64_t num_matched;
        uint64_t num_fends_matched = 0;
        bool pairs_with_fends = false;
        UnknownChroms unknown_fends;
        PairsCounts counts{};
        vector<pair<string, string>> mismatches;

        if (!PyArg_ParseTuple(args, "sOOpLL|LL", &dir_str, &files_obj, &fends_obj, &allow_duplicates, &max_data_size, &max_mem_usage_kb,
                              &min_mapq, &pairs_part_size))
            return nullptr;

        if (min_mapq < 0)
            verror("min_mapq cannot be negative");
        pairs_part_size = max(pairs_part_size, 1LL);

        string fends;
        if (fends_obj != Py_None) {
            const char *s = PyUnicode_AsUTF8(fends_obj);
            if (!s)
                return nullptr;
            fends = s;
        }

        // STAGE 1: read the contacts and split them into binary files each holding the contacts of a pair of
        // chromosomes
        {
            PyMisha pymisha(true);

            read_import_args(import_args, dir_str, files_obj, max_data_size, max_mem_usage_kb);
            if (fends_obj != Py_None) {
                const string *pairs_file = nullptr, *other_file = nullptr;

                for (const string &fname : import_args.files)
                    (is_pairs_file(fname) ? pairs_file : other_file) = &fname;
                if (other_file && min_mapq > 0)
                    verror("File %s is not a .pairs file: min_mapq filters the contacts of .pairs files only", other_file->c_str());
                if (pairs_file && other_file)
                    verror("File %s is a .pairs file and file %s is not: with fends the files must be all .pairs files or all of "
                           "fend1, fend2 and count", pairs_file->c_str(), other_file->c_str());
                pairs_with_fends = pairs_file != nullptr;
            }

            if (fends_obj == Py_None)
                num_matched = process_contacts_as_intervals(import_args, min_mapq, pairs_part_size, nullptr, unknown, mismatches, counts);
            else if (pairs_with_fends) {
                Fragments fragments(import_args.chromkey->get_num_chroms());
                {
                    FendIndex fend_index;
                    num_fends_matched = read_fends_file(import_args, fends.c_str(), fend_index, unknown_fends);
                    fends_to_fragments(*import_args.chromkey, fends.c_str(), fend_index, fragments);
                }
                num_matched = process_contacts_as_intervals(import_args, min_mapq, pairs_part_size, &fragments, unknown, mismatches,
                                                            counts);
            } else
                num_matched = process_contacts_as_fends(import_args, fends.c_str(), unknown);

            pairs = list_pair_files(import_args.dirname);
            check_interrupt();
        }

        if (!pairs.empty())
            split_and_build(import_args, pairs, CONTACT_RECORD_SIZE,
                [&](const PairFiles &pair_files) { return contacts_num_subtrees(import_args, pair_files); },
                [&](const PairFiles &pair_files) { return split_contacts_pair(import_args, pair_files); },
                CONTACT_MEM,
                [&](const PairFiles &pair_files) { write_contacts_pair(import_args, pair_files, allow_duplicates); });

        PMPY result(import_chroms_result(unknown, num_matched, pairs), true);
        PMPY py_mismatches(PyList_New(mismatches.size()), true);

        if (!result || !py_mismatches)
            verror("Out of memory");
        for (size_t i = 0; i < mismatches.size(); ++i) {
            const string &fname = mismatches[i].first;
            const string &chroms = mismatches[i].second;
            PyObject *item = Py_BuildValue("(NN)", PyUnicode_DecodeUTF8(fname.data(), fname.size(), "backslashreplace"),
                                           PyUnicode_DecodeUTF8(chroms.data(), chroms.size(), "backslashreplace"));

            if (!item)
                verror("Out of memory");
            PyList_SET_ITEM(*py_mismatches, i, item);
        }
        PyDict_SetItemString(result, "chromsize_mismatches", py_mismatches);

        const pair<const char *, uint64_t> nums[] = { { "num_contacts", counts.contacts }, { "num_duplicates", counts.duplicates },
            { "num_low_mapq", counts.low_mapq }, { "num_unassigned", counts.unassigned }, { "num_same_fragment", counts.same_fragment } };
        for (const auto &num : nums) {
            PMPY py_num(PyLong_FromUnsignedLongLong(num.second), true);

            if (!py_num)
                verror("Out of memory");
            PyDict_SetItemString(result, num.first, py_num);
        }

        if (pairs_with_fends) {
            PMPY fends_chroms(import_chroms_result(unknown_fends, num_fends_matched, pairs), true);

            if (!fends_chroms)
                verror("Out of memory");
            PyDict_SetItemString(result, "fends_chroms", fends_chroms);
        } else
            PyDict_SetItemString(result, "fends_chroms", Py_None);
        result.to_be_stolen();
        return result;
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return nullptr;
    } catch (const std::bad_alloc &) {
        PyMisha::handle_error("Out of memory");
        return nullptr;
    }
}

// pm_track_2d_import_cool_pixels(track_dir, bin_starts, bin_ends, symmetric, max_data_size, max_mem_usage_kb) -> int
//
// gtrack_2d_import_cool: writes the pair files of a RECTS track into track_dir from the intermediate files that
// cool.py left there, ".<chromid1>-<chromid2>.0", of PixelRecord. bin_starts and bin_ends (int64) are the
// coordinates of the bins that the records name. symmetric: each pixel is written mirrored too, and there is no
// intermediate file with chromid1 > chromid2. Returns the number of intermediate files, which are removed.
PyObject *pm_track_2d_import_cool_pixels(PyObject *self, PyObject *args)
{
    (void)self;
    try {
        const char *dir_str;
        PyObject *py_starts, *py_ends;
        int symmetric;
        long long max_data_size, max_mem_usage_kb;
        ImportArgs import_args;
        CoolBins bins;
        PMPY starts, ends;
        vector<PairFiles> pairs;

        if (!PyArg_ParseTuple(args, "sOOpLL", &dir_str, &py_starts, &py_ends, &symmetric, &max_data_size, &max_mem_usage_kb))
            return nullptr;

        {
            PyMisha pymisha(true);

            set_import_args(import_args, dir_str, max_data_size, max_mem_usage_kb);
            starts.assign(PyArray_FROM_OTF(py_starts, NPY_INT64, NPY_ARRAY_IN_ARRAY), true);
            ends.assign(PyArray_FROM_OTF(py_ends, NPY_INT64, NPY_ARRAY_IN_ARRAY), true);
            if (!PMIS1D(starts) || !PMIS1D(ends) || PMLEN(starts) != PMLEN(ends))
                verror("Invalid bins of a cooler file");
            bins = CoolBins{ (const int64_t *)PyArray_DATA((PyArrayObject *)*starts),
                             (const int64_t *)PyArray_DATA((PyArrayObject *)*ends), (size_t)PMLEN(starts), (bool)symmetric };
            pairs = list_pair_files(import_args.dirname);
        }

        if (!pairs.empty())
            split_and_build(import_args, pairs, sizeof(PixelRecord),
                [&](const PairFiles &pair_files) { return pixels_num_subtrees(import_args, bins, pair_files); },
                [&](const PairFiles &pair_files) { return split_pixels_pair(import_args, bins, pair_files); },
                PIXEL_MEM,
                [&](const PairFiles &pair_files) { write_pixels_pair(import_args, bins, pair_files); });

        return PyLong_FromSize_t(pairs.size());
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
        return nullptr;
    } catch (const std::bad_alloc &) {
        PyMisha::handle_error("Out of memory");
        return nullptr;
    }
}
