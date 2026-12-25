// The rows of a tab-delimited gextract(file=) as text, and the text of a column of names.
//
// The text is that of pandas' to_csv(sep="\t", index=False, header=False,
// float_format="%.15g", na_rep="nan") for columns of int64, of float64 and of
// strings that need no quotes, which writes each value through a Python object.

#include "pymisha.h"

#include <algorithm>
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
#if defined(__GLIBCXX__) && defined(__cpp_lib_to_chars)
    // "%.15g" as printf writes it in the C locale, which is what Python writes; several times
    // faster than through a string of Python's
    char buf[40];
    const std::to_chars_result res = std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::general, 15);
    if (res.ec == std::errc()) {
        out.append(buf, res.ptr);
        return;
    }
#endif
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

// pm_names_text(names, codes) -> (offsets, text)
// The strings names[codes[i]] as the buffers of an Arrow large_string array: offsets (int64, one more
// than the codes) into text (uint8, the strings' UTF-8 bytes one after another). codes: a 1D array
// of integers, each an index into the list names.
PyObject *pm_names_text(PyObject *, PyObject *args)
{
    try {
        PyMisha pymisha(false);
        PyObject *py_names, *py_codes;
        if (!PyArg_ParseTuple(args, "O!O", &PyList_Type, &py_names, &py_codes))
            return nullptr;

        std::vector<std::string> names;
        for (Py_ssize_t i = 0; i < PyList_Size(py_names); ++i) {
            Py_ssize_t len;
            const char *name = PyUnicode_AsUTF8AndSize(PyList_GetItem(py_names, i), &len);
            if (!name)
                return nullptr;
            names.emplace_back(name, len);
        }

        PMPY owner(PyArray_FROM_OTF(py_codes, NPY_INT64, NPY_ARRAY_IN_ARRAY), true);
        if (!owner)
            return nullptr;
        PyArrayObject *arr = (PyArrayObject *)*owner;
        if (PyArray_NDIM(arr) != 1)
            verror("Invalid codes of a column of names");
        const int64_t *codes = (const int64_t *)PyArray_DATA(arr);
        const int64_t n = PyArray_DIM(arr, 0);

        // the runs of one code, and the bytes of all the strings
        int64_t total = 0;
        for (int64_t i = 0; i < n; ++i) {
            if (codes[i] < 0 || (size_t)codes[i] >= names.size())
                verror("Invalid code of a column of names");
            total += names[codes[i]].size();
        }

        npy_intp dims[1] = {(npy_intp)(n + 1)};
        PMPY py_offsets(PyArray_SimpleNew(1, dims, NPY_INT64), true);
        dims[0] = (npy_intp)total;
        PMPY py_text(PyArray_SimpleNew(1, dims, NPY_UINT8), true);
        if (!py_offsets || !py_text)
            return nullptr;
        int64_t *offsets = (int64_t *)PyArray_DATA((PyArrayObject *)*py_offsets);
        char *text = (char *)PyArray_DATA((PyArrayObject *)*py_text);

        int64_t offset = 0;
        for (int64_t i = 0; i < n;) {
            const int64_t code = codes[i];
            int64_t end = i + 1;
            while (end < n && codes[end] == code)
                ++end;
            const std::string &name = names[code];
            const int64_t len = name.size();
            const int64_t count = end - i;
            for (int64_t k = 0; k < count; ++k)
                offsets[i + k] = offset + k * len;
            // the name once, then what is written so far again, doubling it
            char *dst = text + offset;
            const int64_t bytes = count * len;
            if (len)
                memcpy(dst, name.data(), len);
            for (int64_t filled = len; filled && filled < bytes;) {
                const int64_t more = std::min(filled, bytes - filled);
                memcpy(dst + filled, dst, more);
                filled += more;
            }
            offset += bytes;
            i = end;
        }
        offsets[n] = offset;

        return Py_BuildValue("(OO)", (PyObject *)py_offsets, (PyObject *)py_text);
    } catch (TGLException &e) {
        PyMisha::handle_error(e.msg());
    } catch (const std::bad_alloc &) {
        PyErr_NoMemory();
    }
    return nullptr;
}
