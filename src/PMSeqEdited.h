// Sequence edits of a virtual track, from its spec, and pm_seq_edited (PMSeqEdited.cpp).

#ifndef PMSEQEDITED_H_
#define PMSEQEDITED_H_

#include <memory>
#include <vector>

#include "pymisha.h"
#include "GenomeChromKey.h"
#include "GenomeSeqFetch.h"

// Gives fetch the edits of a sequence virtual track's spec: edit_chrom (a list of chromosome
// names), edit_start and edit_end (integer arrays), edit_seq (a list of strings, the bases that
// replace [start, end) of the chromosome) and edit_anchor (0 left, 1 right, 2 center). With
// edit_row (an integer array) in place of edit_chrom the edits are those of rows of the query's
// iterator, each on its row's chromosome (GenomeSeqFetch::set_row_edits). With a true
// edit_ref_case an edit that keeps the length takes the case of the bases it replaces. A spec
// with neither edit_chrom nor edit_row leaves fetch as it is.
//
// With shared, the fetchers of the specs that give the same edit_row, edit_start, edit_end and
// edit_seq objects and the same edit_ref_case read one table of row edits, built once (the
// sequence virtual tracks of gextract_variants all carry the substitutions of the rows).
struct PMSharedRowEdits {
	PMPY row, start, end, seq;   // the objects the table was built from, kept alive with it
	bool ref_case = false;
	std::shared_ptr<const SeqRowEdits> table;
};
void pm_set_spec_edits(PyObject *spec, const GenomeChromKey &chromkey, GenomeSeqFetch &fetch,
                       PMSharedRowEdits *shared = nullptr);

#endif /* PMSEQEDITED_H_ */
