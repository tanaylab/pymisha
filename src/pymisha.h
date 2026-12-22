#ifndef PYMISHA_H_
#define PYMISHA_H_

// This must be defined before in all the files that use numpy before "#include <numpy/arrayobject.h>"
#define NO_IMPORT_ARRAY
#define PY_ARRAY_UNIQUE_SYMBOL pymisha_ARRAY_API

#include <string>
#include <set>
#include <vector>
#include <pthread.h>
#include <semaphore.h>
#include <signal.h>
#include <time.h>
#include <unistd.h>
#include <numpy/arrayobject.h>
#include <numpy/npy_math.h>

#include "PMObject.h"
#include "TGLException.h"

#ifndef PYPYMISHA
    #define PYPYMISHA
#endif

using namespace std;

// Throws exception if the command is interrupted.
inline void check_interrupt();

// The bytes of a Python str holding a sequence, as R's C code reads a string's
// bytes: one byte per character (Latin-1) when every character is at most
// U+00FF, as gseq_extract returns a .seq byte above 127; otherwise the UTF-8
// bytes, as R reads a UTF-8 string. nullptr (with a Python error) on failure.
inline const char *py_seq_bytes(PyObject *str, Py_ssize_t *len)
{
    if (PyUnicode_KIND(str) == PyUnicode_1BYTE_KIND) {
        *len = PyUnicode_GET_LENGTH(str);
        return (const char *)PyUnicode_1BYTE_DATA(str);
    }
    return PyUnicode_AsUTF8AndSize(str, len);
}

// A chromosome name of a text import as a Python str. A name that is not UTF-8 text is an
// unknown chromosome: its bytes as backslash escapes followed by a space, which no database
// chromosome name holds, so that it matches none (pymisha's _import_chrom). nullptr (with a
// Python error) on failure.
inline PyObject *import_chrom_name(const std::string &name)
{
    PyObject *s = PyUnicode_DecodeUTF8(name.data(), name.size(), nullptr);
    if (s || !PyErr_ExceptionMatches(PyExc_UnicodeDecodeError))
        return s;
    PyErr_Clear();
    PyObject *escaped = PyUnicode_DecodeUTF8(name.data(), name.size(), "backslashreplace");
    if (!escaped)
        return nullptr;
    s = PyUnicode_FromFormat("%U ", escaped);
    Py_DECREF(escaped);
    return s;
}

// adds timeout to the time that is already in req
void set_abs_timeout(int64_t delay_msec, struct timespec &req);

// sets timeout to req
void set_rel_timeout(int64_t delay_msec, struct timespec &req);

// returns true if current time exceeds start_time + delay
bool is_time_elapsed(int64_t delay_msec, const struct timespec &start_time);

void vmsg(const char *fmt, ...);
void vemsg(const char *fmt, ...);

// Never returns. In a kid it reports through shared memory and _exit(1)s; in the
// parent it throws TGLException, which every registered entry point catches and
// converts to a Python exception. It used to return when s_ref_count was 0 - the
// caller then kept running with a Python error set and invalid state, which is how
// pm_interv_register() before gdb_init() reached a null g_pmdb and segfaulted.
[[noreturn]] void verror(const char *fmt, ...);

void vwarning(const char *fmt, ...);

void vdebug(const char *fmt, ...);

// Calls progress_cb(done, total, pct), with None for a total of 0; an exception it raises is an error
void call_progress_cb(PyObject *progress_cb, uint64_t done, uint64_t total, int pct);

// The progress callback of the calling thread's call (pymisha._shared._progress_state.cb), or NULL;
// a borrowed reference, held by the thread's _progress_context while the call runs
PyObject *thread_progress_cb();

#define DBGHERE vemsg("%s, line %d\n", __FILE__, __LINE__);

inline bool is_py_var_char(char c) { return isalnum(c) || c == '_' || c == '.'; }

template<typename T> void pack_data(void *&ptr, const T &data, size_t n) {
        size_t size = sizeof(data) * n;
        memcpy(ptr, &data, size);
        ptr = (char *)ptr + size;
}

template<typename T> void unpack_data(void *&ptr, T &data, size_t n) {
        size_t size = sizeof(data) * n;
        memcpy(&data, ptr, size);
        ptr = (char *)ptr + size;
}


#define MAX_KIDS 1000

// returning PMPY object
// Note: Use _exit() instead of exit() in child processes to avoid running
// Python/C++ destructors which can corrupt ZMQ sockets in Jupyter notebooks
#define return_py(retv) {     \
    if (PyMisha::is_kid())    \
        _exit(0);             \
    PMPY obj = retv;          \
    obj.to_be_stolen();       \
    return (PyObject *)obj;   \
}

// returning no value
#define return_none() {       \
    if (PyMisha::is_kid())    \
        _exit(0);             \
    Py_INCREF(Py_None);       \
    return Py_None;           \
}

// returning whilst error
#define return_err() {        \
    if (PyMisha::is_kid())    \
        _exit(0);             \
    return NULL;              \
}

inline double     PMDOUBLE(const PMPY &obj, size_t i) { return *(double *)PyArray_GETPTR1((PyArrayObject *)*obj, i); }
inline long       PMLONG(const PMPY &obj, size_t i) { return *(long *)PyArray_GETPTR1((PyArrayObject *)*obj, i); }
inline bool       PMBOOL(const PMPY &obj, size_t i) { return *(bool *)PyArray_GETPTR1((PyArrayObject *)*obj, i); }
inline PyObject  *PMOBJ(const PMPY &obj, size_t i) { return *(PyObject **)PyArray_GETPTR1((PyArrayObject *)*obj, i); }

inline double    &PMDOUBLE(PMPY &obj, size_t i) { return *(double *)PyArray_GETPTR1((PyArrayObject *)*obj, i); }
inline long      &PMLONG(PMPY &obj, size_t i) { return *(long *)PyArray_GETPTR1((PyArrayObject *)*obj, i); }
inline bool      &PMBOOL(PMPY &obj, size_t i) { return *(bool *)PyArray_GETPTR1((PyArrayObject *)*obj, i); }
inline PyObject *&PMOBJ(PMPY &obj, size_t i) { return *(PyObject **)PyArray_GETPTR1((PyArrayObject *)*obj, i); }

inline bool       PMIS1D(const PMPY &obj) { return *obj && PyArray_Check((PyArrayObject *)*obj) && PyArray_NDIM((PyArrayObject *)*obj) == 1; }
inline size_t     PMLEN(const PMPY &obj) { return PyArray_DIM((PyArrayObject *)*obj, 0); }

inline bool       PMISSTRLIST(const PMPY &obj) {
    if (!obj || !PyList_Check(obj) || !PyList_Size(obj))
        return false;
    for (int i = 0; i < PyList_Size(obj); ++i) {
        if (!PyUnicode_Check(PyList_GetItem(obj, i)))
            return false;
    }
    return true;
}

// Define PyMisha instance in your main function that is called by Python.
// PyMisha should be defined inside "try-catch" statement that catches TGLException.
// PyMisha performs the following actions:
//   1. Installs a new SIGINT handler. ONE MUST CALL check_interrupt()
//   2. Installs out-of-memory handler.
//   3. Supresses the default error report behaviour.
//   4. Makes sure all file descriptors are closed on exit / error / interrupt.
//   5. Makes sure all objects are destructed on exit / error / interrupt.

class PyMisha {
public:
    PyMisha(bool check_db = true);
    ~PyMisha();

    const PMPY &gdict() const { return m_gdict; }
    const PMPY &c_module_dict() const { return m_c_module_dict; }
    const PMPY &py_module_dict() const { return m_py_module_dict; }

    // Verifies that the data size, a number of records, does not exceed the maximum allowed.
    // unit: what the error message calls the records ("rows" for a result frame).
    void verify_max_data_size(uint64_t data_size, const char *data_name = "Result", const char *unit = "records");

    // true if debug prints are allowed
    bool debug() const { return m_debug; }

    // Returns true if multitasking option is switched on
    bool multitasking_avail() const { return m_multitasking_avail; }

    // Returns the maximal number of processes
    int max_processes() const { return m_max_processes; }

    // max_data_size() of no limit (CONFIG['max_data_size'] of None or inf; pymisha._shared._NO_LIMIT)
    static const uint64_t MAX_DATA_SIZE_NO_LIMIT = (uint64_t)1 << 53;

    // Returns the upper limit for data size
    uint64_t max_data_size() const { return m_max_data_size; }

    // CONFIG['max_mem_usage'] in bytes (it is set in KB, as R's gmax.mem.usage)
    uint64_t max_mem_usage() const { return m_max_mem_usage; }

    // The floors of a multitasking call's plan (plan_kids() in PMStubs.cpp)
    uint64_t min_scope4process() const { return m_min_scope4process; }

    // Returns buffer size of the numpy arrays used within PyEval_EvalCode
    int eval_buf_size() const { return m_eval_buf_size; }

    // Whether the call may report progress as text on stderr ("N%...") where no callback reports it,
    // and the interval (ms) of progress reports (_shared._config_progress_text and
    // _shared._PROGRESS_INTERVAL_MS, read by load_options)
    bool progress_text() const { return m_progress_text; }
    int progress_interval() const { return m_progress_interval; }

    void set_dicts4regression_tests(PyObject *gdict, PyObject *c_dict, PyObject *py_dict);

    static void handle_error(const char *msg);
    // Sets a pymisha.error with msg, decoded as UTF-8; a message that is not (one naming a file
    // whose name is not) is decoded as os.fsdecode does, so it never becomes a UnicodeDecodeError.
    static void set_error(const char *msg);

    // In a process forked while another thread was in a call: forgets that call (its thread does
    // not exist here), so that the next call starts afresh
    static void drop_call_after_fork();

    static void set_alarm(int msecs);   // time is given in milliseconds
    static void reset_alarm();
    static int alarm_fired() { return s_sigalrm_fired; }

    // Called by the parent before it forks num_kids processes for a call; warns once per
    // session when the forks will be slow (warn_if_forks_are_slow).
    static void prepare4multitasking(unsigned num_kids);

    // As above, and maps the shared memory the kids hand their results over in, as R misha's
    // distribute_task(): a kid's result takes res_const_size bytes plus res_record_size bytes per
    // record, and the records of all the kids together are at most max_records (0 or more than
    // CONFIG['max_data_size']: max_data_size). Where that much cannot be mapped (no limit, or more
    // than the RAM and swap), half the RAM is mapped, at most CONFIG['max_mem_usage']. False if not
    // even that can be mapped: the call then runs in one process. Otherwise the kids must be
    // forked right after, and all of them waited for before their results are read.
    // num_results: the records are those of this many results (gcor's pairs), each of which
    // CONFIG['max_data_size'] limits on its own, as in one process; the arena holds num_results
    // times the limit, and the kids' records together are checked against that. The caller checks
    // each result once the kids are done.
    static bool prepare4multitasking(unsigned num_kids, uint64_t res_const_size, uint64_t res_record_size,
                                     uint64_t max_records = 0, unsigned num_results = 1);
    // In a kid: the memory for its result of num_records records (an error if it does not fit)
    static void *allocate_res(uint64_t num_records);
    // In the parent, once wait_for_kids() returned false: the result of kid i (0-based, in the order
    // the kids were forked) and its number of records
    static void *get_kid_res(int kid);
    static uint64_t get_kid_res_size(int kid);
    // In a kid, called as each record is added: the number of records of its result so far. While it
    // waits for the kids, the parent checks their sum against CONFIG['max_data_size'], as R misha
    // does. It is written at every 65536th record only: the kids' counts share cache lines, and a
    // write per record made a kid's scan slower than one process's. The kid checks its own count
    // at every record, and allocate_res() writes its final count, which the parent checks before
    // the results are read.
    static void update_res_data_size(uint64_t num_records)
    {
        if (!(num_records & 0xFFFF))
            s_shm->kid_res_num_records[s_kid_index] = num_records;
    }
    // Half the RAM, at most CONFIG['max_mem_usage'] (R misha's get_ram_shm_size())
    static uint64_t ram_shm_size();
    // The size in records of a fixed-size buffer each of num_kids kids hands over in the shared
    // memory (a quantiles sample), as R misha's get_kid_buf_size(): max_data_size / num_kids, or
    // with no limit, a share of ram_shm_size()
    static uint64_t kid_buf_size(unsigned num_kids, uint64_t record_size);

    static pid_t launch_process();

    // returns false if all the child processes have ended or true if the timeout has elapsed
    static bool wait_for_kids(int millisecs);

    // Waits for all the kids and reports their progress as R misha does: every 3 s
    // (progress_interval()) the mean of the percentages they reported (update_progress), to
    // progress_cb(pct, 100, pct) or, without one, as text on stderr, as a scan in one process reports
    // (where the call may report text, progress_text()); and 100% once they are done. With Py_None
    // for progress_cb, nothing is reported.
    static void wait_for_kids_reporting(PyObject *progress_cb);

    // In a kid: its progress in percent, for its parent to report (R misha's kid_progress)
    static void update_progress(int progress)
    {
        if (s_is_kid)
            s_shm->kid_progress[s_kid_index] = (unsigned char)progress;
    }

    static bool is_kid() { return s_is_kid; }

    static int num_kids() { return s_kid_index; }

    // Database path accessors (static so they persist across PyMisha instances)
    static const string &groot() { return s_groot; }
    static const string &uroot() { return s_uroot; }
    static void set_db_paths(const string &groot, const string &uroot) {
        s_groot = groot;
        s_uroot = uroot;
    }

protected:
    struct Shm {
        char          error_msg[10000];
        unsigned char kid_progress[MAX_KIDS];     // a kid's progress, in percent
        unsigned      num_kids;                   // the kids of the step that maps the result arena
        uint64_t      res_offset;                 // the first free byte of the result arena
        uint64_t      kid_res_offset[MAX_KIDS];   // where a kid's result starts (NO_RES: not allocated)
        uint64_t      kid_res_num_records[MAX_KIDS];
    };
    static const uint64_t NO_RES = ~(uint64_t)0;

    struct SigBlocker {
        SigBlocker() {
            sigemptyset(&sigset);
            sigaddset(&sigset, SIGCHLD);
            sigaddset(&sigset, SIGINT);
            sigprocmask(SIG_BLOCK, &sigset, &oldsigset);
        }

        ~SigBlocker() { sigprocmask(SIG_UNBLOCK, &sigset, NULL); }

        sigset_t sigset;
        sigset_t oldsigset;
    };

    static struct sigaction     s_old_sigint_act;
    static struct sigaction     s_old_sigalrm_act;
    static struct sigaction     s_old_sigchld_act;
    static int                  s_ref_count;
    static int                  s_sigint_fired;
    static bool                 s_sigalrm_fired;

    static bool                 s_is_kid;
    static pid_t                s_parent_pid;
    static sem_t               *s_shm_sem;
    static int                  s_kid_index;
    static vector<pid_t>        s_running_pids;
    static Shm                 *s_shm;
    static char                *s_res;               // the result arena (MAP_FAILED: none)
    static uint64_t             s_res_size;
    static uint64_t             s_res_const_size;
    static uint64_t             s_res_record_size;
    static unsigned             s_res_num_results;
    static bool                 s_res_size_from_ram;

    PMPY                        m_gdict;
    PMPY                        m_c_module_dict;
    PMPY                        m_py_module_dict;
    mode_t                      m_old_umask;
    // The call that was starting when this one started (a signal handler or other Python code run
    // by its start called pymisha), or NULL; it is the current call again when this one ends
    PyMisha                    *m_starting_call = NULL;
    TGLException::Error_handler m_old_error_handler;

    bool                        m_debug{false};
    bool                        m_multitasking_avail{false};
    int                         m_max_processes{1};
    uint64_t                    m_max_data_size{10000000};
    uint64_t                    m_max_mem_usage{~(uint64_t)0};
    // CONFIG['min_scope4process'] (see plan_kids())
    uint64_t                    m_min_scope4process{10000};
    int                         m_eval_buf_size{1000};
    bool                        m_progress_text{true};
    int                         m_progress_interval{3000};
    static bool                 s_multitasking_stdout;

    // Database paths (static so they persist across PyMisha instances)
    static string               s_groot;
    static string               s_uroot;

    void load_options();

    static string  get_shm_sem_name();
    static void    sigint_handler(int);
    static void    sigalrm_handler(int);
    static void    sigchld_handler(int);
    static void    check_kids_state(bool ignore_errors);
    // The kids' records together, num_records, against CONFIG['max_data_size'] (see num_results)
    static void    verify_kids_records(uint64_t num_records);

    friend void check_interrupt();
    // No [[noreturn]] here: clang rejects an attribute list on a friend
    // declaration ("an attribute list cannot appear here") while gcc accepts it,
    // so this built on Linux and broke every macOS build. The attribute belongs
    // on the declaration above, which is what callers see; this line only grants
    // access to private members.
    friend void verror(const char *fmt, ...);
};

extern PyMisha    *g_pymisha;
extern PyObject *g_module;


// ------------------------------- IMPLEMENTATION --------------------------------

inline void check_interrupt()
{
    // A kid's scan does not call into Python. On an interrupt the parent stops, and kills its kids.
    if (PyMisha::is_kid())
        return;
    if (PyErr_CheckSignals() == -1)
        TGLError("Command interrupted!");
}

inline void set_abs_timeout(int64_t delay_msec, struct timespec &req)
{
        req.tv_nsec += delay_msec * 1000000L;
        req.tv_sec += req.tv_nsec / 1000000000L;
        req.tv_nsec %= 1000000000L;
}

inline void set_rel_timeout(int64_t delay_msec, struct timespec &req)
{
        req.tv_sec = delay_msec / 1000;
        req.tv_nsec = (delay_msec - req.tv_sec * 1000) * 1000000L;
}

inline bool is_time_elapsed(int64_t delay_msec, const struct timespec &start_time)
{
        struct timespec t1 = start_time;
        struct timespec t2;
        set_abs_timeout(delay_msec, t1);
        clock_gettime(CLOCK_REALTIME, &t2);
        return t2.tv_sec > t1.tv_sec || (t2.tv_sec == t1.tv_sec && t2.tv_nsec > t1.tv_nsec);
}

#endif
