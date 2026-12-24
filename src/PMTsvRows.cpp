// The rows of a tab-delimited gextract(file=) as text.
//
// The text is that of pandas' to_csv(sep="\t", index=False, header=False,
// float_format="%.15g", na_rep="nan") for columns of int64, of float64 and of
// strings that need no quotes, which writes each value through a Python object.

#include "pymisha.h"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "TGLException.h"

namespace {

struct Column {
    PMPY                     owner;             // of the array
    const int64_t           *ints{nullptr};     // values, or codes into names
    const double            *vals{nullptr};
    std::vector<std::string> names;
};

void append_int(std::string &out, int64_t v)
{
    char buf[24];
    out.append(buf, std::to_chars(buf, buf + sizeof(buf), v).ptr);
}

void append_double(std::string &out, double v)
{
    if (std::isnan(v)) {
        out += "nan";
        return;
    }
    // whole numbers of up to 15 digits, but not -0
    if (std::fabs(v) < 1e15 && v == std::floor(v) && !(v == 0 && std::signbit(v))) {
        append_int(out, (int64_t)v);
        return;
    }
    // Python's own "%.15g", which does not depend on the locale
    char *s = PyOS_double_to_string(v, 'g', 15, 0, nullptr);
    if (!s)
        verror("Out of memory");
    out += s;
    PyMem_Free(s);
}

} // namespace

// pm_tsv_rows(columns, first, last) -> str
// The rows [first, last) of columns of one length, each an int64 array, a float64 array, or a tuple
// (codes, names): the strings names[codes[i]], codes int64.
PyObject *pm_tsv_rows(PyObject *, PyObject *args)
{
    try {
        PyMisha pymisha(false);
        PyObject *py_cols;
        long long first, last;
        if (!PyArg_ParseTuple(args, "O!LL", &PyList_Type, &py_cols, &first, &last))
            return nullptr;
        std::vector<Column> cols(PyList_Size(py_cols));
        for (size_t c = 0; c < cols.size(); ++c) {
            Column &col = cols[c];
            PyObject *obj = PyList_GetItem(py_cols, c);
            PyObject *arr = obj;
            if (PyTuple_Check(obj)) {
                PyObject *names;
                if (!PyArg_ParseTuple(obj, "OO!", &arr, &PyList_Type, &names))
                    return nullptr;
                for (Py_ssize_t i = 0; i < PyList_Size(names); ++i) {
                    Py_ssize_t len;
                    const char *s = PyUnicode_AsUTF8AndSize(PyList_GetItem(names, i), &len);
                    if (!s)
                        return nullptr;
                    col.names.emplace_back(s, len);
                }
            }
            const bool is_float = arr == obj && PyArray_Check(arr) && PyArray_TYPE((PyArrayObject *)arr) == NPY_DOUBLE;
            col.owner.assign(PyArray_FROM_OTF(arr, is_float ? NPY_DOUBLE : NPY_INT64, NPY_ARRAY_IN_ARRAY), true);
            if (!col.owner)
                return nullptr;
            PyArrayObject *a = (PyArrayObject *)*col.owner;
            if (PyArray_NDIM(a) != 1 || first < 0 || last < first || PyArray_DIM(a, 0) < last)
                verror("Invalid rows of tab-delimited columns");
            if (is_float)
                col.vals = (const double *)PyArray_DATA(a);
            else
                col.ints = (const int64_t *)PyArray_DATA(a);
            if (arr != obj)
                for (long long i = first; i < last; ++i)
                    if (col.ints[i] < 0 || (size_t)col.ints[i] >= col.names.size())
                        verror("Invalid code of a tab-delimited column");
        }

        std::string out;
        out.reserve((size_t)(last - first) * cols.size() * 9);
        for (long long i = first; i < last; ++i) {
            for (size_t c = 0; c < cols.size(); ++c) {
                const Column &col = cols[c];
                if (c)
                    out += '\t';
                if (col.vals)
                    append_double(out, col.vals[i]);
                else if (col.names.empty())
                    append_int(out, col.ints[i]);
                else
                    out += col.names[col.ints[i]];
            }
            out += '\n';
        }
        return PyUnicode_DecodeUTF8(out.data(), out.size(), nullptr);
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
    } catch (const std::bad_alloc &) {
        PyErr_NoMemory();
    }
    return nullptr;
}
