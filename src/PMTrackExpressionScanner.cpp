/*
 * PMTrackExpressionScanner.cpp
 *
 * Track expression scanner for pymisha with batched NumPy evaluation
 */

#include <sys/time.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <string>
#include <vector>

#include "PMTrackExpressionScanner.h"
#include "ReadAhead.h"
#include "TGLException.h"

namespace {

// numpy's error state set to "ignore" while the object lives: expressions evaluate without numpy
// warnings (NaN and inf as in C++ and in R), and the caller's numpy error state and warning
// filters are left as they were. The state is read before it is changed and put back with
// numpy.seterr: numpy.errstate loses its way back when a signal handler raises inside its
// __enter__, which left the caller's state at "ignore" after Ctrl-C.
class NumpyErrstateIgnore {
public:
    NumpyErrstateIgnore()
    {
        static PyObject *geterr = NULL, *seterr = NULL;     // kept for the life of the process
        if (!seterr) {
            PyObject *numpy = PyImport_ImportModule("numpy");
            if (numpy) {
                geterr = PyObject_GetAttrString(numpy, "geterr");
                seterr = PyObject_GetAttrString(numpy, "seterr");
                Py_DECREF(numpy);
            }
        }
        if (geterr && seterr) {
            m_seterr = seterr;
            m_old = PyObject_CallNoArgs(geterr);
        }
        if (m_old) {
            PyObject *r = PyObject_CallFunction(m_seterr, "s", "ignore");
            if (r)
                Py_DECREF(r);
            else {
                restore();     // a signal handler raised inside seterr, maybe after it set the state
                Py_CLEAR(m_old);
            }
        }
        // a Python signal handler runs inside numpy's code: its exception (KeyboardInterrupt
        // included) stays pending and stops the scan, as in check_interrupt()
        if (!m_old && PyErr_Occurred())
            TGLError("Command interrupted!");
    }

    // Restores the error state; an exception raised meanwhile (by a signal handler) stays pending
    // and stops the scan
    void close()
    {
        if (!m_old)
            return;
        bool ok = restore();
        Py_CLEAR(m_old);
        if (!ok)
            TGLError("Command interrupted!");
    }

    // on an error of the scan: its pending exception, if any, is kept over one the restore raises
    ~NumpyErrstateIgnore()
    {
        if (!m_old)
            return;
        restore();
        Py_DECREF(m_old);
    }

    NumpyErrstateIgnore(const NumpyErrstateIgnore &) = delete;
    NumpyErrstateIgnore &operator=(const NumpyErrstateIgnore &) = delete;

private:
    // numpy.seterr(**m_old), run again if a signal handler raised before it took effect. A
    // pending exception stays pending. Returns false if there is one at the end.
    bool restore()
    {
        PyObject *type, *value, *traceback;
        PyErr_Fetch(&type, &value, &traceback);
        PyObject *args = PyTuple_New(0);
        for (int i = 0; args && i < 4; ++i) {
            PyObject *r = PyObject_Call(m_seterr, args, m_old);
            if (r) {
                Py_DECREF(r);
                break;
            }
            if (!type)
                PyErr_Fetch(&type, &value, &traceback);     // the handler's exception
            else
                PyErr_Clear();
        }
        Py_XDECREF(args);
        if (type)
            PyErr_Restore(type, value, traceback);
        return !type;
    }

    PyObject *m_seterr = NULL;     // borrowed
    PyObject *m_old = NULL;        // the caller's numpy.geterr()
};

// Reparenthesize & and | to R operator precedence before Python compilation.
// In R these bind looser than comparisons (and & tighter than |), so
// "track > a & track < b" means "(track > a) & (track < b)". Python binds
// &/| tighter than comparisons, which mis-parses the expression (and raises a
// bitwise ufunc error on floats). Track expressions are R, so wrap the operands
// of top-level | then & in parentheses to restore R precedence.
std::vector<std::string> split_top_level(const std::string &s, char op)
{
    std::vector<std::string> parts;
    int depth = 0;
    char instr = 0;
    size_t last = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        char c = s[i];
        if (instr) {
            if (c == instr)
                instr = 0;
        } else if (c == '"' || c == '\'') {
            instr = c;
        } else if (c == '(' || c == '[' || c == '{') {
            ++depth;
        } else if (c == ')' || c == ']' || c == '}') {
            --depth;
        } else if (depth == 0 && c == op) {
            parts.push_back(s.substr(last, i - last));
            last = i + 1;
        }
    }
    parts.push_back(s.substr(last));
    return parts;
}

std::string strip_ws(const std::string &s)
{
    size_t a = s.find_first_not_of(" \t\n");
    if (a == std::string::npos)
        return std::string();
    size_t b = s.find_last_not_of(" \t\n");
    return s.substr(a, b - a + 1);
}

std::string reassociate_logical(const std::string &expr);

// Recurse into top-level parenthesized groups of an atom (a sub-expression with
// no top-level & or |), reassociating &/| inside each group so user-written
// parentheses like "(a > x & b < y)" are also fixed.
std::string recurse_into_parens(const std::string &atom)
{
    std::string res;
    char instr = 0;
    for (size_t i = 0; i < atom.size();) {
        char c = atom[i];
        if (instr) {
            res += c;
            if (c == instr)
                instr = 0;
            ++i;
        } else if (c == '"' || c == '\'') {
            instr = c;
            res += c;
            ++i;
        } else if (c == '(') {
            int depth = 1;
            size_t j = i + 1;
            for (; j < atom.size() && depth; ++j) {
                if (atom[j] == '(')
                    ++depth;
                else if (atom[j] == ')')
                    --depth;
            }
            // inner spans (i+1 .. j-2); j points just past the matching ')'
            std::string inner = atom.substr(i + 1, (j - 1) - (i + 1));
            res += "(" + reassociate_logical(inner) + ")";
            i = j;
        } else {
            res += c;
            ++i;
        }
    }
    return res;
}

std::string reassociate_part(const std::string &expr);

// Reassociate &/| in each top-level comma-separated part of expr (the arguments of a call, the
// elements of a tuple): an operand never extends across a comma.
std::string reassociate_logical(const std::string &expr)
{
    std::vector<std::string> parts = split_top_level(strip_ws(expr), ',');
    if (parts.size() == 1)
        return reassociate_part(expr);
    std::string res;
    for (size_t k = 0; k < parts.size(); ++k) {
        const std::string &p = parts[k];
        if (k)
            res += ",";
        size_t a = p.find_first_not_of(" \t\n");
        if (a == std::string::npos) {
            res += p;
            continue;
        }
        size_t b = p.find_last_not_of(" \t\n");
        res += p.substr(0, a) + reassociate_part(p) + p.substr(b + 1);
    }
    return res;
}

std::string reassociate_part(const std::string &expr)
{
    std::vector<std::string> out_or;
    for (const std::string &or_part : split_top_level(expr, '|')) {
        std::vector<std::string> ands = split_top_level(or_part, '&');
        if (ands.size() == 1) {
            out_or.push_back(recurse_into_parens(strip_ws(or_part)));
        } else {
            std::string joined;
            for (size_t k = 0; k < ands.size(); ++k) {
                if (k)
                    joined += " & ";
                joined += "(" + recurse_into_parens(strip_ws(ands[k])) + ")";
            }
            out_or.push_back(joined);
        }
    }
    if (out_or.size() == 1)
        return out_or[0];
    std::string res;
    for (size_t k = 0; k < out_or.size(); ++k) {
        if (k)
            res += " | ";
        res += "(" + out_or[k] + ")";
    }
    return res;
}

std::string normalize_logical_precedence(const std::string &expr)
{
    if (expr.find('&') == std::string::npos && expr.find('|') == std::string::npos)
        return expr;

    // Collapse R's scalar && / || to & / | so the single-char split applies.
    std::string e;
    e.reserve(expr.size());
    for (size_t i = 0; i < expr.size(); ++i) {
        if (i + 1 < expr.size() &&
            ((expr[i] == '&' && expr[i + 1] == '&') || (expr[i] == '|' && expr[i + 1] == '|'))) {
            e += expr[i];
            ++i;
        } else {
            e += expr[i];
        }
    }
    return reassociate_logical(e);
}

}  // namespace

// Sets other_names if code, or a code object nested in it (a lambda, a comprehension), reads a
// name that is not in ldict, and nested_code if there is a nested code object
static void scan_code_names(PyObject *code, PyObject *ldict, bool &other_names, bool &nested_code)
{
    PMPY names(PyObject_GetAttrString(code, "co_names"), true);
    for (Py_ssize_t i = 0; !other_names && names && i < PyTuple_Size(names); ++i) {
        if (!PyDict_Contains(ldict, PyTuple_GetItem(names, i)))
            other_names = true;
    }
    PMPY consts(PyObject_GetAttrString(code, "co_consts"), true);
    for (Py_ssize_t i = 0; consts && i < PyTuple_Size(consts); ++i) {
        PyObject *c = PyTuple_GetItem(consts, i);
        if (PyCode_Check(c)) {
            nested_code = true;
            scan_code_names(c, ldict, other_names, nested_code);
        }
    }
    PyErr_Clear();
}

// An expression Python evaluates with numpy, which a forked kid evaluates in C++ instead (a kid's
// scan does not call into Python): numbers, the names of track and virtual track variables, parentheses,
// unary - and +, + - * / and the comparisons of numbers, and & | of comparisons, with Python's
// precedence (the expression is the one compiled for Python, its & and | operands already in
// parentheses). The results are numpy's: the same IEEE operations, a comparison false where a
// value is NaN (!= true), and a comparison or & | result a boolean. Any other expression (a
// function, CHROM, a chained comparison, arithmetic on booleans, ...) is not taken: parse() fails.
// A kid does not give numpy's floating point warnings (overflow, division by zero).
struct PMTrackExprScanner::CppExpr {
    struct Node {
        char op;             // 'n' number, 'v' variable, 'm' unary -, 'p' unary +, an operator ('l' <=, 'g' >=, '=' ==, '!' !=)
        double num;
        const double *var;
        int a, b;
        bool is_bool;
    };
    std::vector<Node> nodes;
    int root{-1};

    // false if expr is not of the form above or names a variable var_values does not know
    template <typename F>
    bool parse(const std::string &expr, F &&var_values)
    {
        m_s = expr.c_str();
        m_pos = 0;
        root = parse_cmp(var_values);
        skip_ws();
        return root >= 0 && !m_s[m_pos] && m_has_var;
    }

    bool is_bool() const { return nodes[root].is_bool; }

    void eval(unsigned n, double *out) const { eval_node(root, n, out); }

private:
    const char *m_s{nullptr};
    size_t m_pos{0};
    bool m_has_var{false};

    void skip_ws() { while (m_s[m_pos] == ' ' || m_s[m_pos] == '\t' || m_s[m_pos] == '\n') ++m_pos; }

    int add(char op, int a, int b, bool is_bool, double num = 0, const double *var = nullptr)
    {
        nodes.push_back({op, num, var, a, b, is_bool});
        return (int)nodes.size() - 1;
    }

    // a binary operator on operands both of type is_bool, giving a result of type res_bool
    int binary(char op, int a, int b, bool operands_bool, bool res_bool)
    {
        if (a < 0 || b < 0 || nodes[a].is_bool != operands_bool || nodes[b].is_bool != operands_bool)
            return -1;
        return add(op, a, b, res_bool);
    }

    template <typename F>
    int parse_cmp(F &var_values)
    {
        int a = parse_or(var_values);
        skip_ws();
        char op = 0;
        const char *c = m_s + m_pos;
        if (c[0] == '<' && c[1] == '=') op = 'l';
        else if (c[0] == '>' && c[1] == '=') op = 'g';
        else if (c[0] == '=' && c[1] == '=') op = '=';
        else if (c[0] == '!' && c[1] == '=') op = '!';
        else if (c[0] == '<') op = '<';
        else if (c[0] == '>') op = '>';
        if (!op)
            return a;
        m_pos += op == '<' || op == '>' ? 1 : 2;
        int res = binary(op, a, parse_or(var_values), false, true);
        skip_ws();
        // a chained comparison is not taken
        const char *d = m_s + m_pos;
        if (*d == '<' || *d == '>' || (*d == '=' && d[1] == '=') || (*d == '!' && d[1] == '='))
            return -1;
        return res;
    }

    template <typename F>
    int parse_or(F &var_values)
    {
        int a = parse_and(var_values);
        for (skip_ws(); a >= 0 && m_s[m_pos] == '|'; skip_ws()) {
            ++m_pos;
            a = binary('|', a, parse_and(var_values), true, true);
        }
        return a;
    }

    template <typename F>
    int parse_and(F &var_values)
    {
        int a = parse_arith(var_values);
        for (skip_ws(); a >= 0 && m_s[m_pos] == '&'; skip_ws()) {
            ++m_pos;
            a = binary('&', a, parse_arith(var_values), true, true);
        }
        return a;
    }

    template <typename F>
    int parse_arith(F &var_values)
    {
        int a = parse_term(var_values);
        for (skip_ws(); a >= 0 && (m_s[m_pos] == '+' || m_s[m_pos] == '-'); skip_ws()) {
            char op = m_s[m_pos++];
            a = binary(op, a, parse_term(var_values), false, false);
        }
        return a;
    }

    template <typename F>
    int parse_term(F &var_values)
    {
        int a = parse_unary(var_values);
        for (skip_ws(); a >= 0 && (m_s[m_pos] == '*' || m_s[m_pos] == '/'); skip_ws()) {
            char op = m_s[m_pos++];
            a = binary(op, a, parse_unary(var_values), false, false);
        }
        return a;
    }

    template <typename F>
    int parse_unary(F &var_values)
    {
        skip_ws();
        if (m_s[m_pos] == '-' || m_s[m_pos] == '+') {
            char op = m_s[m_pos++] == '-' ? 'm' : 'p';
            int a = parse_unary(var_values);
            return a < 0 || nodes[a].is_bool ? -1 : add(op, a, -1, false);
        }
        return parse_primary(var_values);
    }

    template <typename F>
    int parse_primary(F &var_values)
    {
        skip_ws();
        const char *c = m_s + m_pos;
        if (*c == '(') {
            ++m_pos;
            int a = parse_cmp(var_values);
            skip_ws();
            if (a < 0 || m_s[m_pos] != ')')
                return -1;
            ++m_pos;
            return a;
        }
        if (isdigit((unsigned char)*c) || (*c == '.' && isdigit((unsigned char)c[1]))) {
            // a Python number: digits, a point, an exponent (no 0x, _, j or leading zeros)
            size_t i = 0;
            while (isdigit((unsigned char)c[i]))
                ++i;
            bool is_float = c[i] == '.';
            if (is_float)
                for (++i; isdigit((unsigned char)c[i]); ++i)
                    ;
            if (c[i] == 'e' || c[i] == 'E') {
                size_t j = i + 1 + (c[i + 1] == '+' || c[i + 1] == '-');
                if (!isdigit((unsigned char)c[j]))
                    return -1;
                for (i = j; isdigit((unsigned char)c[i]); ++i)
                    ;
                is_float = true;
            }
            if (isalnum((unsigned char)c[i]) || c[i] == '_' || c[i] == '.' || (!is_float && c[0] == '0' && i > 1))
                return -1;
            double num = strtod(std::string(c, i).c_str(), nullptr);
            m_pos += i;
            return add('n', -1, -1, false, num);
        }
        if (isalpha((unsigned char)*c) || *c == '_') {
            size_t i = 0;
            while (isalnum((unsigned char)c[i]) || c[i] == '_')
                ++i;
            const double *values = var_values(std::string(c, i));
            m_pos += i;
            skip_ws();
            // a function call or an attribute (np.log, ...) is not taken
            if (!values || m_s[m_pos] == '(' || m_s[m_pos] == '.' || m_s[m_pos] == '[')
                return -1;
            m_has_var = true;
            return add('v', -1, -1, false, 0, values);
        }
        return -1;
    }

    void eval_node(int i, unsigned n, double *out) const
    {
        const Node &nd = nodes[i];
        if (nd.op == 'n') {
            std::fill(out, out + n, nd.num);
            return;
        }
        if (nd.op == 'v') {
            std::copy(nd.var, nd.var + n, out);
            return;
        }
        eval_node(nd.a, n, out);
        if (nd.op == 'm') {
            for (unsigned k = 0; k < n; ++k)
                out[k] = -out[k];
            return;
        }
        if (nd.op == 'p')
            return;

        std::vector<double> rhs(n);
        eval_node(nd.b, n, rhs.data());
        const double *r = rhs.data();
        switch (nd.op) {
        case '+': for (unsigned k = 0; k < n; ++k) out[k] = out[k] + r[k]; break;
        case '-': for (unsigned k = 0; k < n; ++k) out[k] = out[k] - r[k]; break;
        case '*': for (unsigned k = 0; k < n; ++k) out[k] = out[k] * r[k]; break;
        case '/': for (unsigned k = 0; k < n; ++k) out[k] = out[k] / r[k]; break;
        case '<': for (unsigned k = 0; k < n; ++k) out[k] = out[k] < r[k]; break;
        case '>': for (unsigned k = 0; k < n; ++k) out[k] = out[k] > r[k]; break;
        case 'l': for (unsigned k = 0; k < n; ++k) out[k] = out[k] <= r[k]; break;
        case 'g': for (unsigned k = 0; k < n; ++k) out[k] = out[k] >= r[k]; break;
        case '=': for (unsigned k = 0; k < n; ++k) out[k] = out[k] == r[k]; break;
        case '!': for (unsigned k = 0; k < n; ++k) out[k] = out[k] != r[k]; break;
        case '&': for (unsigned k = 0; k < n; ++k) out[k] = out[k] != 0 && r[k] != 0; break;
        case '|': for (unsigned k = 0; k < n; ++k) out[k] = out[k] != 0 || r[k] != 0; break;
        }
    }
};

const int PMTrackExprScanner::INIT_REPORT_STEP = 10000;
const int PMTrackExprScanner::REPORT_INTERVAL = 3000;
const int PMTrackExprScanner::MIN_REPORT_INTERVAL = 1000;

static uint64_t get_cur_clock()
{
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec * 1000 + tv.tv_usec / 1000;
}

PMTrackExprScanner::PMTrackExprScanner()
    : m_valtype(REAL_T),
      m_chrom_array(nullptr),
      m_start_array(nullptr),
      m_end_array(nullptr),
      m_eval_buf_idx(0),
      m_eval_buf_limit(0),
      m_eval_buf_size(0),
      m_do_report_progress(true),
      m_last_progress_reported(-1),
      m_num_evals(0),
      m_report_step(INIT_REPORT_STEP),
      m_last_report_clock(0),
      m_isend(true),
      m_use_python(true)
{
}

PMTrackExprScanner::~PMTrackExprScanner()
{
    for (auto &pair : m_chrom_str_cache) {
        Py_XDECREF(pair.second);
    }
    m_chrom_str_cache.clear();
    Py_XDECREF(m_empty_chrom_str);
}

std::unique_ptr<PMTrackExpressionIterator> PMTrackExprScanner::create_expr_iterator(
    const std::vector<GInterval> &intervals, int64_t iterator_policy)
{
    if (iterator_policy > 0) {
        // Positive integer = fixed bin size
        return std::make_unique<PMFixedBinIterator>(intervals, iterator_policy);
    } else if (iterator_policy == 0) {
        // 0 = infer iterator from track type
        if (m_expr_vars.has_mixed_track_types()) {
            // Dense + sparse in one expression: there is no single natural
            // iterator. Match R misha, which refuses to guess here.
            TGLError("Cannot implicitly determine iterator policy:\n"
                     "track expression contains tracks in different formats.\n"
                     "Supply an explicit iterator (e.g. iterator=<bin size> or a track/intervals).");
        }
        if (m_expr_vars.has_common_track_type() &&
            m_expr_vars.get_common_track_type() == GenomeTrack::SPARSE) {
            return std::make_unique<PMSparseIterator>(intervals, m_expr_vars.first_track_path());
        }
        if (m_expr_vars.has_common_track_type() &&
            m_expr_vars.get_common_track_type() == GenomeTrack::ARRAYS) {
            return std::make_unique<PMArrayIterator>(intervals, m_expr_vars.first_track_path());
        }

        if (m_expr_vars.has_mixed_bin_sizes()) {
            // R misha's message
            if (m_track_exprs.size() == 1)
                TGLError("Cannot implicitly determine iterator policy:\n"
                         "track expression \"%s\" contains tracks with different bin sizes.",
                         m_track_exprs[0].c_str());
            TGLError("Cannot implicitly determine iterator policy: track expressions contain tracks with "
                     "different bin sizes.");
        }

        int64_t bin_size = m_expr_vars.get_bin_size();
        if (bin_size > 0) {
            return std::make_unique<PMFixedBinIterator>(intervals, bin_size);
        }

        if (m_expr_vars.has_sequence_vtracks())
            TGLError("Cannot implicitly determine iterator policy:\n"
                     "track expression \"%s\" contains a sequence-based virtual track "
                     "(pwm, potts, kmer or masked) or tracks in different formats.",
                     m_track_exprs.empty() ? "" : m_track_exprs[0].c_str());

        return std::make_unique<PMIntervalsIterator>(intervals);
    } else {
        // -1 or less = intervals iterator
        return std::make_unique<PMIntervalsIterator>(intervals);
    }
}

int64_t PMTrackExprScanner::implicit_iterator(std::string &track_path)
{
    std::unique_ptr<PMTrackExpressionIterator> it = create_expr_iterator(std::vector<GInterval>(), 0);
    if (const PMFixedBinIterator *fixed = dynamic_cast<const PMFixedBinIterator *>(it.get()))
        return fixed->get_bin_size();
    if (dynamic_cast<const PMIntervalsIterator *>(it.get()))
        return -1;
    track_path = m_expr_vars.first_track_path();
    return 0;
}

void PMTrackExprScanner::check(const std::vector<std::string> &exprs, ValType valtype, PyObject *py_vtracks)
{
    m_track_exprs = exprs;
    m_valtype = valtype;

    // Parse expressions to find track variables (and vtrack variables if provided)
    std::vector<std::string> &exprs4compile = m_exprs4compile;
    m_expr_vars.parse_exprs(m_track_exprs, exprs4compile, py_vtracks);

    // The iterator is created over the scope by start(); one over no interval here reports an
    // iterator that cannot be determined before a kid is forked, and its bin size
    std::unique_ptr<PMTrackExpressionIterator> probe = create_expr_iterator(std::vector<GInterval>(), m_iterator_policy);
    const PMFixedBinIterator *fixed = dynamic_cast<const PMFixedBinIterator *>(probe.get());
    m_fixed_bin_size = fixed ? fixed->get_bin_size() : 0;

    // Compile expressions
    m_py_compiled_exprs.resize(m_track_exprs.size());
    m_py_eval_bufs.resize(m_track_exprs.size());
    m_eval_doubles.resize(m_track_exprs.size(), nullptr);
    m_eval_bools.resize(m_track_exprs.size(), nullptr);

    for (size_t iexpr = 0; iexpr < m_track_exprs.size(); ++iexpr) {
        // Check if expression is just a track or vtrack variable name
        const PMTrackExpressionVars::TrackVar *var = m_expr_vars.var(m_track_exprs[iexpr].c_str());
        const PMTrackExpressionVars::VTrackVar *vvar = m_expr_vars.vtrack_var(m_track_exprs[iexpr].c_str());
        // The values of a track or a virtual track are numbers; read as logical (gscreen) they left
        // the logical buffer unset, and the scan crashed. R misha's error.
        if ((var || vvar) && valtype == LOGICAL_T)
            TGLError("Expression \"%s\" does not produce a logical result", m_track_exprs[iexpr].c_str());
        if (!var && !vvar) {
            // Need to compile: not a simple track name
            m_py_compiled_exprs[iexpr].assign(
                Py_CompileString(normalize_logical_precedence(exprs4compile[iexpr]).c_str(),
                                 "<string>", Py_eval_input),
                true);

            if (!m_py_compiled_exprs[iexpr]) {
                PyObject *py_type, *py_value, *py_traceback;
                PyErr_Fetch(&py_type, &py_value, &py_traceback);
                std::string err_msg = "Error while compiling expression '";
                err_msg += m_track_exprs[iexpr];
                err_msg += "'";
                if (py_value) {
                    PMPY str(PyObject_Str(py_value), true);
                    if (str) {
                        err_msg += ": ";
                        err_msg += PyUnicode_AsUTF8(str);
                    }
                }
                Py_XDECREF(py_type);
                Py_XDECREF(py_value);
                Py_XDECREF(py_traceback);
                TGLError("%s", err_msg.c_str());
            }
        }
    }

    // Check if we can bypass Python evaluation
    m_use_python = false;
    for (const auto &compiled : m_py_compiled_exprs) {
        if (compiled) {
            m_use_python = true;
            break;
        }
    }
    
    if (g_pymisha && g_pymisha->debug()) {
        vdebug("PMTrackExprScanner: use_python=%s\n", m_use_python ? "true" : "false");
    }
}

void PMTrackExprScanner::define_py_vars(unsigned eval_buf_limit)
{
    m_eval_buf_limit = eval_buf_limit;
    m_expr_itr_intervals.resize(eval_buf_limit);
    m_expr_itr_interval_ids.resize(eval_buf_limit, 0);

    if (m_use_python) {
        // Create local dictionary for evaluation
        m_py_ldict.assign(PyDict_New(), true);

        // Add numpy to local dict so expressions can use np.log2, np.sqrt, etc.
        PMPY np_module(PyImport_ImportModule("numpy"), true);
        if (np_module) {
            PyDict_SetItemString(m_py_ldict, "np", np_module);
            PyDict_SetItemString(m_py_ldict, "numpy", np_module);
        }
    }

    // Define track variables
    m_expr_vars.define_py_vars(eval_buf_limit, m_py_ldict, m_use_python);

    if (m_use_python) {
        // Create CHROM, START, END arrays
        npy_intp dims[1] = {(npy_intp)eval_buf_limit};

        m_py_chrom_array.assign(PyArray_SimpleNew(1, dims, NPY_OBJECT), true);
        m_py_start_array.assign(PyArray_SimpleNew(1, dims, NPY_INT64), true);
        m_py_end_array.assign(PyArray_SimpleNew(1, dims, NPY_INT64), true);

        m_chrom_array = (PyObject **)PyArray_DATA((PyArrayObject *)*m_py_chrom_array);
        m_start_array = (int64_t *)PyArray_DATA((PyArrayObject *)*m_py_start_array);
        m_end_array = (int64_t *)PyArray_DATA((PyArrayObject *)*m_py_end_array);

        // Initialize with safe defaults
        for (unsigned i = 0; i < eval_buf_limit; ++i) {
            Py_INCREF(Py_None);
            m_chrom_array[i] = Py_None;
            m_start_array[i] = 0;
            m_end_array[i] = 0;
        }

        PyDict_SetItemString(m_py_ldict, "CHROM", m_py_chrom_array);
        PyDict_SetItemString(m_py_ldict, "START", m_py_start_array);
        PyDict_SetItemString(m_py_ldict, "END", m_py_end_array);

        // abs, min, max, round, float, int and bool are Python's, whatever the caller names so
        // (as on pymisha's other paths), unless a track has the name
        static const char *const expr_builtins[] = {"abs", "min", "max", "round", "float", "int", "bool"};
        PyObject *builtins = PyEval_GetBuiltins();
        for (const char *name : expr_builtins) {
            PyObject *f = PyDict_GetItemString(builtins, name);
            if (f && !PyDict_GetItemString(m_py_ldict, name))
                PyDict_SetItemString(m_py_ldict, name, f);
        }

        // The other names of an expression, also those in the body of a lambda or a comprehension
        // in it, are read from the namespace of the user's calling frame (pymisha's
        // _scan_namespace), asked for only when an expression has such a name
        m_py_gdict.assign(g_pymisha->gdict());
        bool other_names = false;
        bool nested_code = false;
        for (size_t iexpr = 0; iexpr < m_py_compiled_exprs.size(); ++iexpr) {
            if (m_py_compiled_exprs[iexpr])
                scan_code_names(m_py_compiled_exprs[iexpr], m_py_ldict, other_names, nested_code);
        }
        if (other_names && m_caller_names) {
            PMPY py_scan_namespace(PyDict_GetItemString(g_pymisha->py_module_dict(), "_scan_namespace"));
            if (py_scan_namespace) {
                // (globals, locals or None): the locals go to the local dictionary, below its names
                PMPY ns(PyObject_CallNoArgs(py_scan_namespace), true);
                PyObject *globals = ns && PyTuple_Check(ns) && PyTuple_Size(ns) == 2 ? PyTuple_GetItem(ns, 0) : NULL;
                PyObject *locals = globals ? PyTuple_GetItem(ns, 1) : NULL;
                if (!globals || !PyDict_Check(globals) || (locals != Py_None && !PyDict_Check(locals)) ||
                    (locals != Py_None && PyDict_Merge(m_py_ldict, locals, 0)) ||
                    (nested_code && PyDict_Merge(m_py_ldict, globals, 0))) {
                    PyErr_Clear();
                    TGLError("Failed to read the caller's namespace");
                }
                Py_INCREF(globals);
                m_py_gdict.assign(globals, true);
            }
        }
        // A lambda or a comprehension body reads names from the globals only: make the local
        // dictionary (with the caller's names merged in above, if any) the globals. With no caller
        // names the globals hold nothing else either.
        if (nested_code || !m_caller_names) {
            if (!PyDict_GetItemString(m_py_ldict, "__builtins__"))
                PyDict_SetItemString(m_py_ldict, "__builtins__", PyEval_GetBuiltins());
            m_py_gdict.assign(m_py_ldict);
        }

        // Scan expressions to determine which coordinate arrays are actually referenced
        m_need_chrom = m_need_start = m_need_end = false;
        for (const auto &expr : m_track_exprs) {
            if (expr.find("CHROM") != std::string::npos) m_need_chrom = true;
            if (expr.find("START") != std::string::npos) m_need_start = true;
            if (expr.find("END") != std::string::npos) m_need_end = true;
        }
    }

    // Pre-allocate persistent output arrays for compiled expression results.
    // This avoids re-allocating output buffers every batch — we memcpy eval
    // results into these stable arrays instead.
    if (m_use_python) {
        npy_intp dims[1] = {(npy_intp)eval_buf_limit};
        m_py_eval_out_double.resize(m_track_exprs.size());
        m_py_eval_out_bool.resize(m_track_exprs.size());

        for (size_t iexpr = 0; iexpr < m_track_exprs.size(); ++iexpr) {
            if (m_py_compiled_exprs[iexpr]) {
                if (m_valtype == LOGICAL_T) {
                    // a logical result only (a number is an error, as in R misha)
                    m_py_eval_out_bool[iexpr].assign(
                        PyArray_SimpleNew(1, dims, NPY_BOOL), true);
                } else {
                    // REAL_T: only need double output
                    m_py_eval_out_double[iexpr].assign(
                        PyArray_SimpleNew(1, dims, NPY_DOUBLE), true);
                }
            }
        }
    }

    // For expressions that are just track/vtrack variable references, point directly to the array
    // Note: Only do this for REAL_T mode. For LOGICAL_T, we need to go through
    // the compilation path to get proper boolean conversion.
    for (size_t iexpr = 0; iexpr < m_track_exprs.size(); ++iexpr) {
        const PMTrackExpressionVars::TrackVar *var = m_expr_vars.var(m_track_exprs[iexpr].c_str());
        if (var && m_valtype == REAL_T) {
            m_eval_doubles[iexpr] = var->values;
        } else {
            const PMTrackExpressionVars::VTrackVar *vvar = m_expr_vars.vtrack_var(m_track_exprs[iexpr].c_str());
            if (vvar && m_valtype == REAL_T) {
                m_eval_doubles[iexpr] = vvar->values;
            }
        }
    }
}

bool PMTrackExprScanner::begin(const std::vector<std::string> &exprs, ValType valtype,
                               const std::vector<GInterval> &intervals, int64_t iterator_policy,
                               PyObject *py_vtracks)
{
    vdebug("PMTrackExprScanner::begin with %lu expressions, %lu intervals\n",
           exprs.size(), intervals.size());

    prepare(exprs, valtype, iterator_policy, py_vtracks);
    return start(intervals);
}

void PMTrackExprScanner::prepare(const std::vector<std::string> &exprs, ValType valtype, int64_t iterator_policy,
                                 PyObject *py_vtracks)
{
    m_iterator_policy = iterator_policy;
    check(exprs, valtype, py_vtracks);

    // Define Python variables with buffer size from config
    unsigned buf_size = g_pymisha ? g_pymisha->eval_buf_size() : 1000;
    define_py_vars(buf_size);

    // What a kid evaluates in C++ instead (CppExpr); not an expression that reads CHROM, START or
    // END, whose arrays hold Python objects
    m_kid_can_scan = !m_use_python || !(m_need_chrom || m_need_start || m_need_end);
    m_python_scan_reason = m_kid_can_scan ? "" : "an expression reads CHROM, START or END, which Python evaluates";
    m_cpp_exprs.clear();
    m_cpp_exprs.resize(m_track_exprs.size());
    m_cpp_out.assign(m_track_exprs.size(), std::vector<double>());
    m_cpp_out_bool.assign(m_track_exprs.size(), std::vector<char>());
    for (size_t iexpr = 0; iexpr < m_track_exprs.size() && m_kid_can_scan; ++iexpr) {
        if (!m_py_compiled_exprs[iexpr])
            continue;
        m_cpp_exprs[iexpr] = std::make_unique<CppExpr>();
        if (!m_cpp_exprs[iexpr]->parse(normalize_logical_precedence(m_exprs4compile[iexpr]),
                                       [this](const std::string &name) { return m_expr_vars.values_of(name); })) {
            m_kid_can_scan = false;
            m_python_scan_reason = "Python evaluates the expression '" + m_track_exprs[iexpr] + "'";
            break;
        }
        m_cpp_out[iexpr].resize(m_eval_buf_limit);
        if (m_valtype == LOGICAL_T && m_cpp_exprs[iexpr]->is_bool())
            m_cpp_out_bool[iexpr].resize(m_eval_buf_limit);
    }
}

bool PMTrackExprScanner::start(const std::vector<GInterval> &intervals)
{
    m_itr = create_expr_iterator(intervals, m_iterator_policy);

    // Pre-populate chrom string cache with all unique chromids from scope
    // to avoid per-element PyUnicode_FromString + hash lookup misses in the hot path
    if (m_use_python && m_need_chrom) {
        prepopulate_chrom_cache(intervals);
    }

    // Initialize iteration state
    m_num_evals = 0;
    m_last_progress_reported = -1;
    m_report_step = INIT_REPORT_STEP;
    m_last_report_clock = get_cur_clock();

    m_isend = false;
    m_eval_buf_idx = m_eval_buf_limit;  // Force refill on first next()
    m_eval_buf_size = 0;

    m_itr->begin();
    m_bulk_bins = can_fill_bins_bulk();
    m_bulk_intervals = can_fill_intervals_bulk();

    return next();
}

void PMTrackExprScanner::prepopulate_chrom_cache(const std::vector<GInterval> &intervals)
{
    // Collect unique chromids from scope intervals
    std::unordered_map<int, bool> seen;
    for (const auto &interval : intervals) {
        if (seen.find(interval.chromid) == seen.end()) {
            seen[interval.chromid] = true;
            // Pre-create and cache the PyUnicode string if not already cached
            if (m_chrom_str_cache.find(interval.chromid) == m_chrom_str_cache.end()) {
                const std::string &chrom = g_pmdb->chromkey().id2chrom(interval.chromid);
                PyObject *chrom_str = PyUnicode_FromString(chrom.c_str());
                m_chrom_str_cache[interval.chromid] = chrom_str;
            }
        }
    }
    vdebug("Pre-populated chrom string cache with %lu unique chromosomes\n", seen.size());
}

bool PMTrackExprScanner::next_batch()
{
    if (isend())
        return false;

    if (eval_next())
        return true;

    // Report final progress, as text where it was reported as text
    if (m_last_progress_reported >= 0 && reports_text()) {
        if (m_last_progress_reported != 100)
            vemsg("100%%\n");
        else
            vemsg("\n");
    }
    call_progress_callback(100, true);
    PyMisha::update_progress(100);

    return false;
}

void PMTrackExprScanner::set_progress_callback(PyObject *cb)
{
    if (cb && cb != Py_None) {
        if (!PyCallable_Check(cb)) {
            TGLError("progress callback must be callable");
        }
        Py_INCREF(cb);
        m_progress_cb.assign(cb, true);
    } else {
        m_progress_cb.assign(NULL, false);
    }
}

// Fills slot idx of the buffers from the iterator's current interval and moves the iterator on;
// the variables' values too unless set_vars is false.
void PMTrackExprScanner::fill_slot(unsigned idx, bool set_vars)
{
    const GInterval &interval = m_itr->last_interval();
    m_expr_itr_intervals[idx] = interval;
    m_expr_itr_interval_ids[idx] = m_itr->original_interval_idx();
    set_coord_arrays(idx, interval);

    // Set track variable values
    if (set_vars) {
        const uint64_t id = m_expr_itr_interval_ids[idx];   // 1-based
        m_expr_vars.set_edit_row(m_scope_rows && id >= 1 && id <= m_scope_rows->size() ? (int64_t)(*m_scope_rows)[id - 1]
                                                                                         : (int64_t)id - 1);
        m_expr_vars.set_vars(interval, idx);
    }

    m_itr->next();
}

void PMTrackExprScanner::set_coord_arrays(unsigned idx, const GInterval &interval)
{
    if (!m_use_python || !(m_need_chrom || m_need_start || m_need_end))
        return;
    if (m_need_chrom) {
        Py_DECREF(m_chrom_array[idx]);
        auto it = m_chrom_str_cache.find(interval.chromid);
        if (it == m_chrom_str_cache.end()) {
            const std::string &chrom = g_pmdb->chromkey().id2chrom(interval.chromid);
            PyObject *chrom_str = PyUnicode_FromString(chrom.c_str());
            m_chrom_str_cache[interval.chromid] = chrom_str;
            it = m_chrom_str_cache.find(interval.chromid);
        }
        Py_INCREF(it->second);
        m_chrom_array[idx] = it->second;
    }
    if (m_need_start)
        m_start_array[idx] = interval.start;
    if (m_need_end)
        m_end_array[idx] = interval.end;
}

// With a fixed-bin iterator and only dense tracks named as they are in the expressions, and virtual
// tracks that are a sum or avg of a dense track (PMTrackExpressionVars::dense_tracks_only), the value
// of an iterator interval is the mean of the track's bins it overlaps: the value of the one bin it
// lies in when the track's bin size is the iterator's (for a virtual track, the sum or mean over the
// interval after its shifts). fill_bins_bulk() then fills a run of iterator bins with one loop per
// track, not a read_interval() per interval and track. The environment variable
// MISHA_DISABLE_DENSE_BULK_READ=1 turns this off, so that tests can compare the two.
bool PMTrackExprScanner::can_fill_bins_bulk() const
{
    const PMFixedBinIterator *itr = dynamic_cast<const PMFixedBinIterator *>(m_itr.get());
    if (!itr || itr->is_interval_relative() || !m_expr_vars.dense_tracks_only())
        return false;
    const char *disable = std::getenv("MISHA_DISABLE_DENSE_BULK_READ");
    return !disable || strcmp(disable, "1");
}

// With an intervals iterator and the same expressions, eval_next() fills a batch's intervals first
// and then sets the variables' values for all of them (PMTrackExpressionVars::set_vars_intervals),
// not set_vars() per interval. The same environment variable turns this off.
bool PMTrackExprScanner::can_fill_intervals_bulk() const
{
    if (!dynamic_cast<const PMIntervalsIterator *>(m_itr.get()) || !m_expr_vars.dense_tracks_only())
        return false;
    const char *disable = std::getenv("MISHA_DISABLE_DENSE_BULK_READ");
    return !disable || strcmp(disable, "1");
}

// Fills the buffers as fill_slot() would, a run of bins of one scope interval at a time: the
// intervals are clipped to the scope interval as PMFixedBinIterator::next() clips them, and the
// values come from PMTrackExpressionVars::set_vars_bins(). Before the first run of a chromosome, what
// the buffer's runs of that chromosome read is asked for ahead (PMTrackExpressionVars::read_ahead).
void PMTrackExprScanner::fill_bins_bulk()
{
    PMFixedBinIterator &itr = *static_cast<PMFixedBinIterator *>(m_itr.get());
    const int64_t binsize = itr.get_bin_size();

    uint64_t budget = ReadAhead::buffer_bytes();
    size_t ahead = 0;   // the first piece of m_ahead not asked for yet
    if (ReadAhead::enabled())
        itr.upcoming(m_eval_buf_limit, m_ahead);
    else
        m_ahead.clear();

    m_eval_buf_size = 0;
    while (m_eval_buf_size < m_eval_buf_limit && !itr.isend()) {
        const int64_t first_bin = itr.get_cur_bin();
        const int64_t num_bins = std::min(itr.get_end_bin() - first_bin, (int64_t)(m_eval_buf_limit - m_eval_buf_size));

        if (num_bins <= 0) {
            fill_slot(m_eval_buf_size++);
            continue;
        }

        const GInterval &scope_interval = itr.last_scope_interval();
        const GInterval cur_interval = itr.last_interval();
        const int64_t scope_start = scope_interval.start;
        const int64_t scope_end = scope_interval.end;
        const uint64_t interval_id = itr.original_interval_idx();
        const unsigned first = m_eval_buf_size;
        int64_t coord = first_bin * binsize;

        for (int64_t i = 0; i < num_bins; ++i, coord += binsize) {
            GInterval &interval = m_expr_itr_intervals[first + i];
            interval = cur_interval;
            interval.start = std::max(coord, scope_start);
            interval.end = std::min(coord + binsize, scope_end);
            m_expr_itr_interval_ids[first + i] = interval_id;
            set_coord_arrays(first + i, interval);
        }

        if (ahead < m_ahead.size() && m_ahead[ahead].chromid == cur_interval.chromid) {
            size_t end = ahead + 1;
            while (end < m_ahead.size() && m_ahead[end].chromid == cur_interval.chromid)
                ++end;
            m_expr_vars.read_ahead(&m_ahead[ahead], (unsigned)(end - ahead), budget);
            ahead = end;
        }
        m_expr_vars.set_vars_bins(&m_expr_itr_intervals[first], first_bin, (unsigned)num_bins, binsize, first);
        m_eval_buf_size += num_bins;
        itr.advance(num_bins);
    }
}

bool PMTrackExprScanner::eval_next()
{
    m_eval_buf_idx++;

    // Need to refill the evaluation buffer?
    if (m_eval_buf_idx >= m_eval_buf_limit) {
        m_eval_buf_idx = 0;

        // Fill buffer with iterator values
        if (m_bulk_bins)
            fill_bins_bulk();
        else {
            for (m_eval_buf_size = 0; m_eval_buf_size < m_eval_buf_limit && !m_itr->isend(); ++m_eval_buf_size)
                fill_slot(m_eval_buf_size, !m_bulk_intervals);
            if (m_bulk_intervals)
                m_expr_vars.set_vars_intervals(m_expr_itr_intervals.data(), m_eval_buf_size);
        }

        if (m_eval_buf_size < m_eval_buf_limit) {
            // Pad remainder with NaN/sentinel values to prevent stale data
            // from affecting non-elementwise expressions (np.mean, np.sort, etc.)
            if (m_use_python && !PyMisha::is_kid()) {
                if (!m_empty_chrom_str)
                    m_empty_chrom_str = PyUnicode_FromString("");
                for (unsigned i = m_eval_buf_size; i < m_eval_buf_limit; ++i) {
                    Py_DECREF(m_chrom_array[i]);
                    Py_INCREF(m_empty_chrom_str);
                    m_chrom_array[i] = m_empty_chrom_str;
                    m_start_array[i] = -1;
                    m_end_array[i] = -1;
                }
            }
            // NaN-fill track variable arrays for tail slots
            m_expr_vars.pad_tail_with_nan(m_eval_buf_size, m_eval_buf_limit);
        }

        check_interrupt();

        // Evaluate compiled expressions: in a kid in C++ (kid_can_scan())
        if (m_use_python && PyMisha::is_kid()) {
            for (size_t iexpr = 0; iexpr < m_track_exprs.size(); ++iexpr) {
                if (!m_cpp_exprs[iexpr])
                    continue;
                double *out = m_cpp_out[iexpr].data();
                m_cpp_exprs[iexpr]->eval(m_eval_buf_limit, out);
                if (!m_cpp_out_bool[iexpr].empty()) {
                    bool *bout = (bool *)m_cpp_out_bool[iexpr].data();
                    for (unsigned k = 0; k < m_eval_buf_limit; ++k)
                        bout[k] = out[k] != 0;
                    m_eval_bools[iexpr] = bout;
                } else if (m_valtype == LOGICAL_T)
                    TGLError("Expression \"%s\" does not produce a logical result", m_track_exprs[iexpr].c_str());
                else
                    m_eval_doubles[iexpr] = out;
            }
        } else if (m_use_python) {
            NumpyErrstateIgnore quiet;
            for (size_t iexpr = 0; iexpr < m_track_exprs.size(); ++iexpr) {
                if (m_py_compiled_exprs[iexpr]) {
                    m_py_eval_bufs[iexpr].assign(
                        PyEval_EvalCode(m_py_compiled_exprs[iexpr], m_py_gdict, m_py_ldict), true);

                    if (PyErr_Occurred()) {
                        PyObject *py_type, *py_value, *py_traceback;
                        PyErr_Fetch(&py_type, &py_value, &py_traceback);
                        if (py_type && PyErr_GivenExceptionMatches(py_type, PyExc_KeyboardInterrupt)) {
                            // Ctrl-C inside the expression: leave it pending, as
                            // check_interrupt() does, so no caller retries the scan.
                            PyErr_Restore(py_type, py_value, py_traceback);
                            TGLError("Command interrupted!");
                        }
                        std::string err_msg = "Error while evaluating expression '";
                        err_msg += m_track_exprs[iexpr];
                        err_msg += "'";
                        if (py_value) {
                            PMPY str(PyObject_Str(py_value), true);
                            if (str) {
                                err_msg += ": ";
                                err_msg += PyUnicode_AsUTF8(str);
                            }
                        }
                        Py_XDECREF(py_type);
                        Py_XDECREF(py_value);
                        Py_XDECREF(py_traceback);
                        TGLError("%s", err_msg.c_str());
                    }

                    // A constant expression ("1", "2.5", "1 > 0") gives a scalar;
                    // R returns it for every position, so broadcast it.
                    PyObject *res = *m_py_eval_bufs[iexpr];
                    if (res && !PMIS1D(m_py_eval_bufs[iexpr]) &&
                        (PyArray_IsAnyScalar(res) ||
                         (PyArray_Check(res) && PyArray_NDIM((PyArrayObject *)res) == 0))) {
                        const bool is_bool = PyBool_Check(res) || PyArray_IsScalar(res, Bool) ||
                            (PyArray_Check(res) && PyArray_TYPE((PyArrayObject *)res) == NPY_BOOL);
                        double v = PyFloat_AsDouble(res);
                        if (PyErr_Occurred()) {
                            PyErr_Clear();
                            TGLError("Evaluation of expression '%s' does not produce a numpy array",
                                     m_track_exprs[iexpr].c_str());
                        }
                        npy_intp n = m_eval_buf_limit;
                        PyObject *arr = PyArray_SimpleNew(1, &n, is_bool ? NPY_BOOL : NPY_DOUBLE);
                        if (!arr)
                            TGLError("Failed to allocate the result of expression '%s'", m_track_exprs[iexpr].c_str());
                        if (is_bool)
                            memset(PyArray_DATA((PyArrayObject *)arr), v != 0, n);
                        else
                            std::fill((double *)PyArray_DATA((PyArrayObject *)arr),
                                      (double *)PyArray_DATA((PyArrayObject *)arr) + n, v);
                        m_py_eval_bufs[iexpr].assign(arr, true);
                    }

                    if (!PMIS1D(m_py_eval_bufs[iexpr])) {
                        TGLError("Evaluation of expression '%s' does not produce a numpy array",
                                 m_track_exprs[iexpr].c_str());
                    }

                    if (PMLEN(m_py_eval_bufs[iexpr]) != m_eval_buf_limit) {
                        TGLError("Evaluation of expression '%s' produces array of size %lu, expected %u",
                                 m_track_exprs[iexpr].c_str(),
                                 PMLEN(m_py_eval_bufs[iexpr]), m_eval_buf_limit);
                    }

                    PyArray_Descr *t = PyArray_DTYPE((PyArrayObject *)*m_py_eval_bufs[iexpr]);

                    // gscreen's expression must give booleans: numbers are R misha's error, not
                    // read as true where nonzero
                    if (m_valtype == LOGICAL_T && !PyTypeNum_ISBOOL(t->type_num))
                        TGLError("Expression \"%s\" does not produce a logical result", m_track_exprs[iexpr].c_str());

                    if (PyTypeNum_ISBOOL(t->type_num)) {
                        // Boolean result
                        if (m_valtype == LOGICAL_T) {
                            // Copy into pre-allocated bool output array
                            if (PyArray_CopyInto((PyArrayObject *)*m_py_eval_out_bool[iexpr],
                                                 (PyArrayObject *)*m_py_eval_bufs[iexpr]) < 0) {
                                TGLError("Failed to copy result of expression '%s' to boolean array",
                                         m_track_exprs[iexpr].c_str());
                            }
                            m_eval_bools[iexpr] = (bool *)PyArray_DATA((PyArrayObject *)*m_py_eval_out_bool[iexpr]);
                        } else {
                            // Convert bool to double into pre-allocated double output array
                            if (PyArray_CopyInto((PyArrayObject *)*m_py_eval_out_double[iexpr],
                                                 (PyArrayObject *)*m_py_eval_bufs[iexpr]) < 0) {
                                TGLError("Failed to copy result of expression '%s' to double array",
                                         m_track_exprs[iexpr].c_str());
                            }
                            m_eval_doubles[iexpr] = (double *)PyArray_DATA((PyArrayObject *)*m_py_eval_out_double[iexpr]);
                        }
                    } else if (PyDataType_ISNUMBER(t)) {
                        // Numeric result — copy into pre-allocated double output array
                        if (PyArray_CopyInto((PyArrayObject *)*m_py_eval_out_double[iexpr],
                                             (PyArrayObject *)*m_py_eval_bufs[iexpr]) < 0) {
                            TGLError("Failed to copy result of expression '%s' to double array",
                                     m_track_exprs[iexpr].c_str());
                        }
                        m_eval_doubles[iexpr] = (double *)PyArray_DATA((PyArrayObject *)*m_py_eval_out_double[iexpr]);
                    } else {
                        TGLError("Evaluation of expression '%s' produces array of unsupported type %c",
                                 m_track_exprs[iexpr].c_str(), t->type);
                    }
                    // Release the temporary eval result immediately
                    m_py_eval_bufs[iexpr].assign(NULL, false);
                }
            }
            quiet.close();
        }

        report_progress_impl();
    }

    if (m_eval_buf_idx >= m_eval_buf_size) {
        m_eval_buf_idx = m_eval_buf_limit;
        m_isend = true;
    }

    return !m_isend;
}

// Whether the scan reports its progress as text on stderr ("N%...", as R misha does): not in a kid,
// which hands it to its parent (PyMisha::update_progress), and only where the call may report text
// (PyMisha::progress_text(): not with progress=False)
bool PMTrackExprScanner::reports_text() const
{
    return m_do_report_progress && !PyMisha::is_kid() && (!g_pymisha || g_pymisha->progress_text());
}

void PMTrackExprScanner::report_progress_impl()
{
    m_num_evals += m_eval_buf_size;

    // a kid hands its progress to its parent (PyMisha::update_progress), which reports the kids'
    const bool is_kid = PyMisha::is_kid();
    const bool want_text = reports_text();
    const bool want_cb = m_progress_cb && !is_kid;

    if (!want_text && !want_cb && !is_kid)
        return;

    if (m_num_evals > (size_t)m_report_step) {
        uint64_t curclock = get_cur_clock();
        double delta = curclock - m_last_report_clock;

        // the intervals in proportion to the call's progress interval (REPORT_INTERVAL by default,
        // PyMisha::progress_interval())
        const int report_interval = g_pymisha ? g_pymisha->progress_interval() : REPORT_INTERVAL;
        const double min_report_interval = (double)MIN_REPORT_INTERVAL * report_interval / REPORT_INTERVAL;
        if (delta)
            m_report_step = (int)(m_report_step * (report_interval / delta) + 0.5);
        else
            m_report_step *= 10;

        if (delta > min_report_interval) {
            int progress = 0;

            if (m_itr->size()) {
                progress = (int)(m_itr->idx() * 100.0 / m_itr->size());
            }

            progress = std::max(progress, m_last_progress_reported);
            if (progress != 100) {
                if (want_text) {
                    if (progress != m_last_progress_reported)
                        vemsg("%d%%...", progress);
                    else
                        vemsg(".");
                }
                if (want_cb)
                    call_progress_callback(progress, false);
                PyMisha::update_progress(progress);
                m_last_progress_reported = progress;
            }
            m_num_evals = 0;
            m_last_report_clock = curclock;
        }
    }
}

void PMTrackExprScanner::call_progress_callback(int progress, bool final)
{
    if (!m_progress_cb || PyMisha::is_kid()) {
        return;
    }

    uint64_t total = 0;
    uint64_t done = 0;
    if (m_itr) {
        total = m_itr->size();
        done = (final && total) ? total : m_itr->idx();
    }
    call_progress_cb(m_progress_cb, done, total, progress);
}
