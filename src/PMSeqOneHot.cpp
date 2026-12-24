// pm_seq_onehot / pm_seq_onehot_strings: one-hot arrays of genomic windows, read straight from
// the sequence store, and of byte strings, for gseq_onehot and gextract_windows. The encoding
// itself is in SeqOneHot.h, shared verbatim with R misha (src/GenomeSeqOneHot.cpp there).
// pm_seq_codes: the base codes of genomic windows, a model's input (_model_vt.window_codes).

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include "pymisha.h"
#include "PMDb.h"
#include "GenomeSeqFetch.h"
#include "ReadAhead.h"
#include "SeqOneHot.h"

using namespace std;

namespace {

// out: a C-contiguous, writeable numpy array of shape (N, 4, L); every element is written.
PyArrayObject *check_out(PyObject *py_out, int64_t &num, int64_t &width)
{
	if (!PyArray_Check(py_out))
		verror("out must be a numpy array");
	PyArrayObject *out = (PyArrayObject *)py_out;
	if (PyArray_NDIM(out) != 3 || PyArray_DIM(out, 1) != 4)
		verror("out must have shape (N, 4, L)");
	if (!PyArray_IS_C_CONTIGUOUS(out) || !PyArray_ISWRITEABLE(out) || !PyArray_ISNOTSWAPPED(out))
		verror("out must be a writeable C-contiguous array in native byte order");
	num = PyArray_DIM(out, 0);
	width = PyArray_DIM(out, 2);
	return out;
}

// Calls f with a typed pointer to the data of out.
template <typename F>
void dispatch(PyArrayObject *out, F f)
{
	void *data = PyArray_DATA(out);
	switch (PyArray_TYPE(out)) {
	case NPY_BOOL:
	case NPY_UINT8: f((uint8_t *)data); break;
	case NPY_INT8: f((int8_t *)data); break;
	case NPY_INT16: f((int16_t *)data); break;
	case NPY_INT32: f((int32_t *)data); break;
	case NPY_INT64: f((int64_t *)data); break;
	case NPY_FLOAT32: f((float *)data); break;
	case NPY_FLOAT64: f((double *)data); break;
	default: verror("Unsupported dtype for the one-hot array");
	}
}

// The genome the bases of a read come from: the open database, or, when seq_root is not empty, the
// one at that root (the seq= argument of gseq_onehot and the like), whose chromosomes the names of
// the read are looked up in
class SeqGenome {
public:
	explicit SeqGenome(const char *seq_root) : m_root(seq_root)
	{
		if (!m_root.empty())
			m_key = PMDb::seq_source_chromkey(m_root);
	}
	const GenomeChromKey &chromkey() const { return m_key ? *m_key : g_pmdb->chromkey(); }
	std::string seqdir() const { return (m_root.empty() ? g_pmdb->groot() : m_root) + "/seq"; }

private:
	std::string m_root;
	std::shared_ptr<const GenomeChromKey> m_key;
};

// The windows' chromosomes as ids of chromkey: window i is on chrom_names[chrom_codes[i]].
// chrom_codes, starts and revcomp (if not null) are numpy arrays of int32, int64 and uint8 with
// num elements each. With pad false, a window of the given width that runs past either end of its
// chromosome is an error. fn names the caller in errors.
vector<int> window_chromids(PyObject *py_names, PyArrayObject *codes, PyArrayObject *starts, PyArrayObject *revcomp,
                            int64_t num, int64_t width, bool pad, const GenomeChromKey &chromkey, const char *fn)
{
	PMPY names(PySequence_Fast(py_names, "chrom_names must be a list of strings"), true);
	if (!names)
		verror("Invalid arguments to %s", fn);
	if (PyArray_SIZE(codes) != num || PyArray_SIZE(starts) != num || (revcomp && PyArray_SIZE(revcomp) != num))
		verror("%s: chrom_codes, starts and revcomp must have one element per window", fn);

	vector<int> name2id;
	for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(*names); ++i) {
		const char *s = PyUnicode_AsUTF8(PySequence_Fast_GET_ITEM(*names, i));
		if (!s)
			verror("%s: chrom_names must be a list of strings", fn);
		name2id.push_back(chromkey.chrom2id(s));
	}

	const int32_t *code = (const int32_t *)PyArray_DATA(codes);
	const int64_t *start = (const int64_t *)PyArray_DATA(starts);
	vector<int> chromids(num);
	for (int64_t i = 0; i < num; ++i) {
		if (code[i] < 0 || code[i] >= (int32_t)name2id.size())
			verror("%s: chrom code out of range", fn);
		chromids[i] = name2id[code[i]];
		if (!pad && (start[i] < 0 || start[i] + width > (int64_t)chromkey.get_chrom_size(chromids[i])))
			verror("Window (%s, %lld, %lld) runs past the end of its chromosome (use pad=True to fill with zeros)",
				   chromkey.id2chrom(chromids[i]).c_str(), (long long)start[i], (long long)(start[i] + width));
	}
	return chromids;
}

// The windows are read a part at a time, of at most ReadAhead::buffer_bytes() of sequence, and the
// reads of a part are asked for ahead (ReadAhead.h); with the read-ahead off, all at once. The
// number of windows of a part:
int64_t part_size(int64_t num, int64_t width)
{
	if (!ReadAhead::enabled())
		return std::max<int64_t>(num, 1);
	return std::max<int64_t>(1, (int64_t)ReadAhead::buffer_bytes() / std::max<int64_t>(width, 1));
}

// Asks for the reads of windows first .. first + n - 1 ahead, if the read-ahead is on. ahead is
// scratch space.
void ask_part(GenomeSeqFetch &seqfetch, const GenomeChromKey &chromkey, const vector<int> &chromids,
              const int64_t *start, int64_t first, int64_t n, int64_t width, vector<GInterval> &ahead)
{
	if (!ReadAhead::enabled())
		return;
	ahead.clear();
	for (int64_t i = first; i < first + n; ++i)
		ahead.emplace_back(chromids[i], start[i], start[i] + width, 0);
	uint64_t budget = ReadAhead::buffer_bytes();
	seqfetch.ask_read_ahead(ahead.data(), ahead.size(), chromkey, budget);
}

// The code of a byte: A/a 0, C/c 1, G/g 2, T/t 3 (the channel of seqonehot::base2channel), any
// other byte 4. Only A/a, C/c, G/g and T/t give 'A', 'C', 'G' and 'T' with the lower-case bit
// cleared (b & 0xDF).
inline unsigned char base_code(unsigned char b)
{
	const unsigned char u = b & 0xDF;
	return (unsigned char)(4 - 4 * (u == 'A') - 3 * (u == 'C') - 2 * (u == 'G') - (u == 'T'));
}

// Replaces each byte of p[0, n) by its code (base_code). A compiler that vectorizes loops of a
// fixed count at -O2 (SEQONEHOT_VECTORIZED) computes it 64 bytes at a time; another one looks it
// up in a table, which is faster than the computation unvectorized.
void to_codes(char *p, int64_t n)
{
	unsigned char *q = (unsigned char *)p;
	if (!SEQONEHOT_VECTORIZED) {
		struct Table {
			unsigned char t[256];
			Table() {
				for (int b = 0; b < 256; ++b)
					t[b] = base_code((unsigned char)b);
			}
		};
		static const Table table;
		for (int64_t i = 0; i < n; ++i)
			q[i] = table.t[q[i]];
		return;
	}
	int64_t i = 0;
	for (; i + 64 <= n; i += 64)
		for (int j = 0; j < 64; ++j)
			q[i + j] = base_code(q[i + j]);
	for (; i < n; ++i)
		q[i] = base_code(q[i]);
}

}  // namespace

// pm_seq_onehot(chrom_names, chrom_codes, starts, revcomp, out, pad, seq_root="")
//
// Window i is [starts[i], starts[i] + L) of chromosome chrom_names[chrom_codes[i]], reverse
// complemented if revcomp[i]; it is encoded into out[i] (see check_out). chrom_codes are int32,
// starts int64 and revcomp uint8 arrays of length N. With pad false, a window that runs past
// either end of its chromosome is an error; with pad true its outside positions are zero.
// seq_root, when it is not empty, is the root of another genome whose seq/ the bases are read
// from (the seq= argument of gseq_onehot): the names are its chromosomes and the sizes are
// those its chrom_sizes.txt gives.
PyObject *pm_seq_onehot(PyObject *self, PyObject *args)
{
	try {
		PyMisha pymisha(true);
		PyObject *py_names, *py_codes, *py_starts, *py_revcomp, *py_out;
		int pad = 0;
		const char *seq_root = "";

		if (!PyArg_ParseTuple(args, "OOOOOp|s", &py_names, &py_codes, &py_starts, &py_revcomp, &py_out, &pad,
							  &seq_root))
			verror("Invalid arguments to pm_seq_onehot");

		int64_t num, width;
		PyArrayObject *out = check_out(py_out, num, width);

		PMPY codes(PyArray_FROM_OTF(py_codes, NPY_INT32, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST), true);
		PMPY starts(PyArray_FROM_OTF(py_starts, NPY_INT64, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST), true);
		PMPY revcomp(PyArray_FROM_OTF(py_revcomp, NPY_UINT8, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST), true);
		if (!codes || !starts || !revcomp)
			verror("Invalid arguments to pm_seq_onehot");

		const SeqGenome genome(seq_root);
		const GenomeChromKey &chromkey = genome.chromkey();
		const int64_t *start = (const int64_t *)PyArray_DATA((PyArrayObject *)*starts);
		const uint8_t *rc = (const uint8_t *)PyArray_DATA((PyArrayObject *)*revcomp);
		const vector<int> chromids = window_chromids(py_names, (PyArrayObject *)*codes, (PyArrayObject *)*starts,
		                                             (PyArrayObject *)*revcomp, num, width, pad, chromkey,
		                                             "pm_seq_onehot");

		GenomeSeqFetch seqfetch;
		seqfetch.set_seqdir(genome.seqdir());

		const int64_t part = part_size(num, width);
		vector<GInterval> ahead;
		seqonehot::Strides s = { 4 * width, width, 1 };
		auto interrupt = []() { check_interrupt(); };
		for (int64_t first = 0; first < num; first += part) {
			const int64_t n = std::min(part, num - first);
			ask_part(seqfetch, chromkey, chromids, start, first, n, width, ahead);
			dispatch(out, [&](auto *data) {
				seqonehot::encode_windows(seqfetch, chromkey, chromids.data() + first, start + first, rc + first, n, width,
				                          first, data, s, interrupt);
			});
		}

		Py_RETURN_NONE;
	} catch (TGLException &e) {
		PyMisha::handle_error(e.msg());
		return NULL;
	} catch (const std::bad_alloc &e) {
		PyMisha::handle_error("Out of memory");
		return NULL;
	}
}

// pm_seq_onehot_strings(seqs, revcomp, out)
//
// seqs: a list of bytes (or str, taken as Latin-1) objects of length L each; revcomp: a bool.
PyObject *pm_seq_onehot_strings(PyObject *self, PyObject *args)
{
	try {
		PyMisha pymisha(false);
		PyObject *py_seqs, *py_out;
		int revcomp = 0;

		if (!PyArg_ParseTuple(args, "OpO", &py_seqs, &revcomp, &py_out))
			verror("Invalid arguments to pm_seq_onehot_strings");

		int64_t num, width;
		PyArrayObject *out = check_out(py_out, num, width);
		PMPY seqs(PySequence_Fast(py_seqs, "seqs must be a list of strings"), true);
		if (!seqs || PySequence_Fast_GET_SIZE(*seqs) != num)
			verror("pm_seq_onehot_strings: seqs must hold one sequence per row of out");

		seqonehot::Strides s = { 4 * width, width, 1 };
		string latin1;
		for (int64_t i = 0; i < num; ++i) {
			PyObject *item = PySequence_Fast_GET_ITEM(*seqs, i);
			const char *seq = NULL;
			Py_ssize_t len = 0;
			if (PyBytes_Check(item)) {
				seq = PyBytes_AS_STRING(item);
				len = PyBytes_GET_SIZE(item);
			} else if (PyUnicode_Check(item)) {
				// one byte per character, as gseq_extract returns the .seq bytes
				PMPY b(PyUnicode_AsLatin1String(item), true);
				if (!b) {
					PyErr_Clear();
					verror("Sequence %lld has characters outside Latin-1", (long long)(i + 1));
				}
				latin1.assign(PyBytes_AS_STRING(*b), PyBytes_GET_SIZE(*b));
				seq = latin1.data();
				len = (Py_ssize_t)latin1.size();
			} else
				verror("Sequence %lld is not a string", (long long)(i + 1));
			if (len != width)
				verror("Sequence %lld has %lld bases, expected %lld (all sequences must have the same length)",
					   (long long)(i + 1), (long long)len, (long long)width);
			dispatch(out, [&](auto *data) { seqonehot::encode(seq, width, revcomp != 0, i, data, s); });
			if (!(i % 4096))
				check_interrupt();
		}

		Py_RETURN_NONE;
	} catch (TGLException &e) {
		PyMisha::handle_error(e.msg());
		return NULL;
	} catch (const std::bad_alloc &e) {
		PyMisha::handle_error("Out of memory");
		return NULL;
	}
}

// pm_seq_codes(chrom_names, chrom_codes, starts, out, seq_root="")
//
// Window i is [starts[i], starts[i] + L) of chromosome chrom_names[chrom_codes[i]] (chrom_codes
// int32 and starts int64 arrays of length N); its base codes are written into out[i], out being a
// writeable C-contiguous int8 array of shape (N, L): A 0, C 1, G 2, T 3 in either case, 4 for any
// other base and for a position outside the chromosome. These are the codes of a one-hot window
// of pm_seq_onehot with pad (the channel set, 4 for none), and those pm_seq_edited gives a window
// without edits. seq_root is that of pm_seq_onehot.
PyObject *pm_seq_codes(PyObject *self, PyObject *args)
{
	try {
		PyMisha pymisha(true);
		PyObject *py_names, *py_codes, *py_starts, *py_out;
		const char *seq_root = "";

		if (!PyArg_ParseTuple(args, "OOOO|s", &py_names, &py_codes, &py_starts, &py_out, &seq_root))
			verror("Invalid arguments to pm_seq_codes");
		if (!PyArray_Check(py_out))
			verror("out must be a numpy array");
		PyArrayObject *out = (PyArrayObject *)py_out;
		if (PyArray_NDIM(out) != 2 || PyArray_TYPE(out) != NPY_INT8)
			verror("out must be an int8 array of shape (N, L)");
		if (!PyArray_IS_C_CONTIGUOUS(out) || !PyArray_ISWRITEABLE(out))
			verror("out must be a writeable C-contiguous array");
		const int64_t num = PyArray_DIM(out, 0), width = PyArray_DIM(out, 1);

		PMPY codes(PyArray_FROM_OTF(py_codes, NPY_INT32, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST), true);
		PMPY starts(PyArray_FROM_OTF(py_starts, NPY_INT64, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST), true);
		if (!codes || !starts)
			verror("Invalid arguments to pm_seq_codes");

		const SeqGenome genome(seq_root);
		const GenomeChromKey &chromkey = genome.chromkey();
		const int64_t *start = (const int64_t *)PyArray_DATA((PyArrayObject *)*starts);
		const vector<int> chromids = window_chromids(py_names, (PyArrayObject *)*codes, (PyArrayObject *)*starts,
		                                             nullptr, num, width, true, chromkey, "pm_seq_codes");
		if (!num || !width)
			Py_RETURN_NONE;

		GenomeSeqFetch seqfetch;
		seqfetch.set_seqdir(genome.seqdir());

		// Each window is read into its row, as the bytes of the sequence (seqonehot::read_padded, N
		// outside the chromosome), and turned into codes there. The reads of a part go in genomic
		// order, which keeps a per-chromosome sequence file open and its read-ahead warm.
		char *data = (char *)PyArray_DATA(out);
		const int64_t part = part_size(num, width);
		const int64_t block = seqonehot::block_size(width);
		vector<GInterval> ahead;
		vector<char> tmp;
		vector<int64_t> order;
		for (int64_t first = 0; first < num; first += part) {
			const int64_t n = std::min(part, num - first);
			ask_part(seqfetch, chromkey, chromids, start, first, n, width, ahead);
			order.resize(n);
			for (int64_t k = 0; k < n; ++k)
				order[k] = first + k;
			std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
				return chromids[a] != chromids[b] ? chromids[a] < chromids[b] : start[a] < start[b];
			});
			for (int64_t k = 0; k < n; ++k) {
				char *row = data + order[k] * width;
				seqonehot::read_padded(seqfetch, chromkey, chromids[order[k]], start[order[k]], width, tmp, row);
				to_codes(row, width);
				if (!((k + 1) % block))
					check_interrupt();
			}
			check_interrupt();
		}

		Py_RETURN_NONE;
	} catch (TGLException &e) {
		PyMisha::handle_error(e.msg());
		return NULL;
	} catch (const std::bad_alloc &e) {
		PyMisha::handle_error("Out of memory");
		return NULL;
	}
}
