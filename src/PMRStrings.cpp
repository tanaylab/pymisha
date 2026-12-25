// The strings of a character vector in an R serialization (XDR), read or written in one pass.
//
// pymisha/_r_serialize.py otherwise reads and writes such a vector one string at a time through
// Python; an interval set with string columns has millions of them.

#include "pymisha.h"

#include <cstdint>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#include "TGLException.h"

namespace {

const int CHARSXP = 9;
const size_t CACHE_SIZE = 4096;  // direct-mapped, a power of two
const int32_t CACHE_MAX_LEN = 64;

struct CacheEntry {
    const unsigned char *bytes{nullptr};
    int32_t              len{0};
    PyObject            *str{nullptr};   // borrowed from the result list
};

inline int32_t be32(const unsigned char *p)
{
    return (int32_t)(((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3]);
}

inline size_t hash_bytes(const unsigned char *p, int32_t len)
{
    uint64_t h = 1469598103934665603ULL;  // FNV-1a
    for (int32_t i = 0; i < len; ++i)
        h = (h ^ p[i]) * 1099511628211ULL;
    return (size_t)(h ^ (h >> 29));
}

} // namespace

// pm_r_strings(data, offset, n) -> (list, end) or None
// The n strings (CHARSXP records: flags, length, bytes) that start at data[offset], as a list of
// str, with None for NA_STRING, and the offset after the last. Each is decoded as UTF-8, or as
// Latin-1 when it is not UTF-8. None when the records are not all complete CHARSXPs: the caller
// reads them the general way. Equal strings may be one object.
PyObject *pm_r_strings(PyObject *, PyObject *args)
{
    Py_buffer view;
    long long offset, n;
    if (!PyArg_ParseTuple(args, "y*LL", &view, &offset, &n))
        return nullptr;

    PyObject *list = nullptr;
    PyObject *res = nullptr;
    bool fallback = false;

    do {
        const unsigned char *data = (const unsigned char *)view.buf;
        const long long size = (long long)view.len;
        if (offset < 0 || n < 0 || offset > size || n > (size - offset) / 8) {
            fallback = true;
            break;
        }
        list = PyList_New((Py_ssize_t)n);
        if (!list)
            break;

        CacheEntry *cache = new (std::nothrow) CacheEntry[CACHE_SIZE];
        if (!cache) {
            PyErr_NoMemory();
            break;
        }

        long long pos = offset;
        bool failed = false;
        for (long long i = 0; i < n; ++i) {
            if (size - pos < 8 || (be32(data + pos) & 0xFF) != CHARSXP) {
                fallback = true;
                break;
            }
            const int32_t len = be32(data + pos + 4);
            pos += 8;
            PyObject *str;
            if (len < 0) {
                str = Py_None;
                Py_INCREF(str);
            } else {
                if (size - pos < len) {
                    fallback = true;
                    break;
                }
                const unsigned char *p = data + pos;
                pos += len;
                CacheEntry *entry = len <= CACHE_MAX_LEN ? cache + (hash_bytes(p, len) & (CACHE_SIZE - 1)) : nullptr;
                if (entry && entry->str && entry->len == len && !memcmp(entry->bytes, p, len)) {
                    str = entry->str;
                    Py_INCREF(str);
                } else {
                    str = PyUnicode_DecodeUTF8((const char *)p, len, nullptr);
                    if (!str && PyErr_ExceptionMatches(PyExc_UnicodeDecodeError)) {
                        PyErr_Clear();
                        str = PyUnicode_DecodeLatin1((const char *)p, len, nullptr);
                    }
                    if (!str) {
                        failed = true;
                        break;
                    }
                    if (entry) {
                        entry->bytes = p;
                        entry->len = len;
                        entry->str = str;
                    }
                }
            }
            PyList_SET_ITEM(list, (Py_ssize_t)i, str);
        }
        delete[] cache;
        if (failed || fallback)
            break;
        res = Py_BuildValue("(OL)", list, pos);
    } while (false);

    PyBuffer_Release(&view);
    Py_XDECREF(list);
    if (res)
        return res;
    if (fallback && !PyErr_Occurred())
        Py_RETURN_NONE;
    return nullptr;
}

// pm_r_strings_bytes(strings[, codes]) -> bytes or None
// The CHARSXP records of a list of str, None standing for NA_STRING: each string in UTF-8 and
// marked as UTF-8. With codes (an int64 array), the records of strings[codes[i]] instead, a
// negative code standing for NA_STRING. None when an item is neither a str nor None, cannot be
// encoded or a code is past the list: the caller writes them the general way, which raises the
// error.
PyObject *pm_r_strings_bytes(PyObject *, PyObject *args)
{
    PyObject *py_list;
    PyObject *py_codes = nullptr;
    if (!PyArg_ParseTuple(args, "O!|O", &PyList_Type, &py_list, &py_codes))
        return nullptr;

    const Py_ssize_t n = PyList_GET_SIZE(py_list);
    const unsigned char utf8_head[4] = {0, 0, 0x80, CHARSXP};  // CHARSXP | (8 << 12), big-endian
    const unsigned char na_record[8] = {0, 0, 0, CHARSXP, 0xFF, 0xFF, 0xFF, 0xFF};

    // the record of each string
    std::vector<std::string> records;
    std::string out;
    if (py_codes)
        records.resize(n);
    else
        out.reserve((size_t)n * 16);
    for (Py_ssize_t i = 0; i < n; ++i) {
        std::string &rec = py_codes ? records[i] : out;
        PyObject *item = PyList_GET_ITEM(py_list, i);
        if (item == Py_None) {
            rec.append((const char *)na_record, 8);
            continue;
        }
        if (!PyUnicode_CheckExact(item))
            Py_RETURN_NONE;
        Py_ssize_t len;
        const char *bytes = PyUnicode_AsUTF8AndSize(item, &len);
        if (!bytes || len > INT32_MAX) {
            PyErr_Clear();
            Py_RETURN_NONE;
        }
        const unsigned char be_len[4] = {(unsigned char)(len >> 24), (unsigned char)(len >> 16),
                                         (unsigned char)(len >> 8), (unsigned char)len};
        rec.append((const char *)utf8_head, 4);
        rec.append((const char *)be_len, 4);
        rec.append(bytes, (size_t)len);
    }
    if (!py_codes)
        return PyBytes_FromStringAndSize(out.data(), (Py_ssize_t)out.size());

    PMPY codes(PyArray_FROM_OTF(py_codes, NPY_INT64, NPY_ARRAY_IN_ARRAY), true);
    if (!codes)
        return nullptr;
    PyArrayObject *arr = (PyArrayObject *)*codes;
    if (PyArray_NDIM(arr) != 1) {
        PyErr_SetString(PyExc_ValueError, "codes must be one-dimensional");
        return nullptr;
    }
    const int64_t *code = (const int64_t *)PyArray_DATA(arr);
    const npy_intp num = PyArray_DIM(arr, 0);
    size_t total = 0;
    for (npy_intp i = 0; i < num; ++i) {
        if (code[i] >= n)
            Py_RETURN_NONE;
        total += code[i] < 0 ? 8 : records[code[i]].size();
    }
    PyObject *res = PyBytes_FromStringAndSize(nullptr, (Py_ssize_t)total);
    if (!res)
        return nullptr;
    char *p = PyBytes_AS_STRING(res);
    for (npy_intp i = 0; i < num; ++i) {
        if (code[i] < 0) {
            memcpy(p, na_record, 8);
            p += 8;
        } else {
            const std::string &rec = records[code[i]];
            memcpy(p, rec.data(), rec.size());
            p += rec.size();
        }
    }
    return res;
}
