// pm_seq_edited: genomic windows with literal edits applied, as codes, by the anchor rule of
// gseq_extract_edited (SeqEdits::window). The sequence virtual tracks read their edits through
// the same SeqEdits (pm_set_spec_edits).

#include <algorithm>
#include <cstdint>
#include <new>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#include "pymisha.h"
#include "PMDb.h"
#include "DnaPSSM.h"
#include "GenomeSeqFetch.h"
#include "PMSeqEdited.h"

using namespace std;

namespace {

// The columns of an edit table: starts, ends and the replacing bases, one per edit
struct EditColumns {
	PMPY           starts, ends, seqs;
	const int64_t *start = nullptr;
	const int64_t *end = nullptr;
	int64_t        num = 0;

	EditColumns(PyObject *py_start, PyObject *py_end, PyObject *py_seq)
	{
		starts.assign(PyArray_FROM_OTF(py_start, NPY_INT64, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST), true);
		ends.assign(PyArray_FROM_OTF(py_end, NPY_INT64, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST), true);
		seqs.assign(PySequence_Fast(py_seq, "the bases of the edits must be a list of strings"), true);
		if (!starts || !ends || !seqs) {
			PyErr_Clear();
			verror("Edits need integer arrays of starts and ends and a list of strings");
		}
		num = PyArray_SIZE((PyArrayObject *)*starts);
		if (PyArray_SIZE((PyArrayObject *)*ends) != num || PySequence_Fast_GET_SIZE(*seqs) != num)
			verror("Edits need one start, end and string per edit");
		start = (const int64_t *)PyArray_DATA((PyArrayObject *)*starts);
		end = (const int64_t *)PyArray_DATA((PyArrayObject *)*ends);
	}

	// The bases of edit i (len of them), as the string object holds them
	const char *bases(int64_t i, Py_ssize_t &len) const
	{
		const char *s = PyUnicode_AsUTF8AndSize(PySequence_Fast_GET_ITEM(*seqs, i), &len);
		if (!s) {
			PyErr_Clear();
			verror("The bases of edit %lld are not a string", (long long)(i + 1));
		}
		return s;
	}

	void add_to(SeqEdits &edits, int64_t i) const
	{
		Py_ssize_t len = 0;
		const char *s = bases(i, len);
		edits.add(start[i], end[i], string(s, len));
	}
};

// Chromosome ids of a list of names
vector<int> chrom_ids(PyObject *py_names, const GenomeChromKey &chromkey)
{
	PMPY names(PySequence_Fast(py_names, "chromosome names must be a list of strings"), true);
	if (!names) {
		PyErr_Clear();
		verror("Chromosome names must be a list of strings");
	}
	vector<int> ids;
	for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(*names); ++i) {
		const char *s = PyUnicode_AsUTF8(PySequence_Fast_GET_ITEM(*names, i));
		if (!s) {
			PyErr_Clear();
			verror("Chromosome names must be a list of strings");
		}
		ids.push_back(chromkey.chrom2id(s));
	}
	return ids;
}

}  // namespace

void pm_set_spec_edits(PyObject *spec, const GenomeChromKey &chromkey, GenomeSeqFetch &fetch, PMSharedRowEdits *shared)
{
	PyObject *py_chrom = PyDict_GetItemString(spec, "edit_chrom");
	PyObject *py_row = PyDict_GetItemString(spec, "edit_row");
	const bool by_row = py_row && py_row != Py_None;
	if (!by_row && (!py_chrom || py_chrom == Py_None))
		return;
	PyObject *py_start = PyDict_GetItemString(spec, "edit_start");
	PyObject *py_end = PyDict_GetItemString(spec, "edit_end");
	PyObject *py_seq = PyDict_GetItemString(spec, "edit_seq");
	PyObject *py_anchor = PyDict_GetItemString(spec, "edit_anchor");
	if (!py_start || !py_end || !py_seq || !py_anchor)
		verror("A virtual track with edit_chrom or edit_row needs edit_start, edit_end, edit_seq and edit_anchor");
	const long anchor = PyLong_AsLong(py_anchor);
	if (PyErr_Occurred() || anchor < 0 || anchor > 2) {
		PyErr_Clear();
		verror("edit_anchor must be 0 (left), 1 (right) or 2 (center)");
	}

	PyObject *py_ref_case = PyDict_GetItemString(spec, "edit_ref_case");
	const bool ref_case = py_ref_case && PyObject_IsTrue(py_ref_case) == 1;
	if (by_row && shared && shared->table && *shared->row == py_row && *shared->start == py_start &&
	    *shared->end == py_end && *shared->seq == py_seq && shared->ref_case == ref_case) {
		fetch.set_row_edits(shared->table, (int)anchor);
		return;
	}
	const EditColumns cols(py_start, py_end, py_seq);
	if (by_row) {
		PMPY rows(PyArray_FROM_OTF(py_row, NPY_INT64, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST), true);
		if (!rows || PyArray_SIZE((PyArrayObject *)*rows) != cols.num) {
			PyErr_Clear();
			verror("Edits need one row per edit");
		}
		const int64_t *row = (const int64_t *)PyArray_DATA((PyArrayObject *)*rows);
		// the bases of the edits one after the other, edit i at [at[i], at[i + 1])
		vector<char> chars;
		vector<uint32_t> at(cols.num + 1);
		chars.reserve(cols.num);
		for (int64_t i = 0; i < cols.num; ++i) {
			Py_ssize_t len = 0;
			const char *s = cols.bases(i, len);
			if (cols.num >= UINT32_MAX || chars.size() + (size_t)len >= UINT32_MAX)
				verror("Too many edits by row, or too many bases in them");
			at[i] = (uint32_t)chars.size();
			chars.insert(chars.end(), s, s + len);
		}
		at[cols.num] = (uint32_t)chars.size();
		// the table reads the arrays of starts and ends in place, and keeps them
		struct Held : SeqRowEdits {
			PMPY starts, ends;
		};
		auto edits = std::make_shared<Held>();
		edits->starts = cols.starts;
		edits->ends = cols.ends;
		edits->ref_case = ref_case;
		edits->set(row, cols.start, cols.end, std::move(chars), std::move(at), true);
		if (shared) {
			Py_INCREF(py_row);
			Py_INCREF(py_start);
			Py_INCREF(py_end);
			Py_INCREF(py_seq);
			shared->row.assign(py_row, true);
			shared->start.assign(py_start, true);
			shared->end.assign(py_end, true);
			shared->seq.assign(py_seq, true);
			shared->ref_case = ref_case;
			shared->table = edits;
		}
		fetch.set_row_edits(std::move(edits), (int)anchor);
		return;
	}
	const vector<int> ids = chrom_ids(py_chrom, chromkey);
	if ((int64_t)ids.size() != cols.num)
		verror("Edits need one chromosome per edit");
	vector<SeqEdits> edits(chromkey.get_num_chroms());
	for (int64_t i = 0; i < cols.num; ++i)
		cols.add_to(edits[ids[i]], i);
	for (SeqEdits &e : edits) {
		e.ref_case = ref_case;
		e.finish();
	}
	fetch.set_edits(std::move(edits), (int)anchor);
}

// pm_seq_edited(chrom_names, chrom_idx, starts, length, e_chrom_idx, e_start, e_end, e_seq, e_owner, anchor)
//
// Window i is [starts[i], starts[i] + length) of chromosome chrom_names[chrom_idx[i]], with the
// edits whose e_owner is i applied (e_seq replaces [e_start, e_end) of the chromosome
// chrom_names[e_chrom_idx], which must be the window's). anchor: 0 left, 1 right, 2 center.
// Returns an (n, length) int8 array of codes: A 0, C 1, G 2, T 3, anything else and positions
// outside the chromosome 4, as gseq_extract_edited codes them.
PyObject *pm_seq_edited(PyObject *self, PyObject *args)
{
	try {
		PyMisha pymisha(true);
		PyObject *py_names, *py_chrom, *py_starts, *py_echrom, *py_estart, *py_eend, *py_eseq, *py_owner;
		long long length;
		int anchor;

		if (!PyArg_ParseTuple(args, "OOOLOOOOOi", &py_names, &py_chrom, &py_starts, &length, &py_echrom, &py_estart,
		                      &py_eend, &py_eseq, &py_owner, &anchor))
			verror("Invalid arguments to pm_seq_edited");
		if (length < 0 || anchor < 0 || anchor > 2)
			verror("pm_seq_edited: length must not be negative and anchor must be 0, 1 or 2");

		PMPY chrom(PyArray_FROM_OTF(py_chrom, NPY_INT32, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST), true);
		PMPY starts(PyArray_FROM_OTF(py_starts, NPY_INT64, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST), true);
		PMPY echrom(PyArray_FROM_OTF(py_echrom, NPY_INT32, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST), true);
		PMPY owners(PyArray_FROM_OTF(py_owner, NPY_INT64, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST), true);
		if (!chrom || !starts || !echrom || !owners)
			verror("Invalid arguments to pm_seq_edited");
		const int64_t num = PyArray_SIZE((PyArrayObject *)*starts);
		const EditColumns cols(py_estart, py_eend, py_eseq);
		if (PyArray_SIZE((PyArrayObject *)*chrom) != num)
			verror("pm_seq_edited: chrom_idx and starts must have one element per window");
		if (PyArray_SIZE((PyArrayObject *)*echrom) != cols.num || PyArray_SIZE((PyArrayObject *)*owners) != cols.num)
			verror("pm_seq_edited: e_chrom_idx and e_owner must have one element per edit");

		const GenomeChromKey &chromkey = g_pmdb->chromkey();
		const vector<int> ids = chrom_ids(py_names, chromkey);
		const int32_t *cidx = (const int32_t *)PyArray_DATA((PyArrayObject *)*chrom);
		const int64_t *start = (const int64_t *)PyArray_DATA((PyArrayObject *)*starts);
		const int32_t *ecidx = (const int32_t *)PyArray_DATA((PyArrayObject *)*echrom);
		const int64_t *owner = (const int64_t *)PyArray_DATA((PyArrayObject *)*owners);

		for (int64_t i = 0; i < num; ++i)
			if (cidx[i] < 0 || cidx[i] >= (int32_t)ids.size())
				verror("pm_seq_edited: chrom index out of range");
		for (int64_t i = 0; i < cols.num; ++i) {
			if (owner[i] < 0 || owner[i] >= num)
				verror("pm_seq_edited: an edit belongs to window %lld of %lld", (long long)owner[i], (long long)num);
			if (ecidx[i] != cidx[owner[i]])
				verror("pm_seq_edited: edit %lld is not on the chromosome of its window", (long long)(i + 1));
		}

		// the edits by window, in the order given within a window
		vector<int64_t> order(cols.num);
		iota(order.begin(), order.end(), 0);
		stable_sort(order.begin(), order.end(), [owner](int64_t x, int64_t y) { return owner[x] < owner[y]; });

		npy_intp dims[2] = { (npy_intp)num, (npy_intp)length };
		PMPY out(PyArray_SimpleNew(2, dims, NPY_INT8), true);
		if (!out)
			verror("pm_seq_edited: failed to allocate the result");
		int8_t *codes = (int8_t *)PyArray_DATA((PyArrayObject *)*out);

		GenomeSeqFetch seqfetch;
		seqfetch.set_seqdir(g_pmdb->groot() + "/seq");
		vector<char> bases(length);
		int64_t next = 0;
		for (int64_t i = 0; i < num; ++i) {
			const int chromid = ids[cidx[i]];
			SeqEdits edits;
			for (; next < cols.num && owner[order[next]] == i; ++next)
				cols.add_to(edits, order[next]);
			edits.finish();
			edits.window(start[i], length, anchor, [&](int64_t pos, int64_t n, char *dst) {
				seqfetch.read_reference(chromid, pos, n, chromkey, dst);
			}, bases.data());
			for (int64_t p = 0; p < length; ++p) {
				const int8_t c = DnaLookupTables::BASE_ENCODE[(unsigned char)bases[p]];
				codes[i * length + p] = c < 0 ? 4 : c;
			}
			if (!(i % 256))
				check_interrupt();
		}

		return_py(out);
	} catch (TGLException &e) {
		PyMisha::handle_error(e.msg());
		return NULL;
	} catch (const std::bad_alloc &e) {
		PyMisha::handle_error("Out of memory");
		return NULL;
	}
}
