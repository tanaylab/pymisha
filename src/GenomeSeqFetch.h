/*
 * GenomeSeqFetch.h
 *
 *  Created on: Nov 21, 2010
 *      Author: hoichman
 */

#ifndef GENOMESEQFETCH_H_
#define GENOMESEQFETCH_H_

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "BufferedFile.h"
#include "GenomeChromKey.h"
#include "GenomeUtils.h"
#include "GInterval.h"
#include "TGLException.h"
#include <typeinfo>

// Forward declaration
class GenomeIndex;

// The file that the private root gsetroot makes for a FASTA genome carries (pymisha/db.py
// writes it); only such a root reads seq/genome.fa
#define FASTA_ROOT_MARKER "seq/fasta_genome"

// One substituted base, applied by read_interval() to every read that covers
// it (gextract_variants). chromid -1 means none.
struct SeqSubstitution {
	int     chromid = -1;
	int64_t pos = -1;
	char    base = 0;   // 'A', 'C', 'G' or 'T'

	bool operator==(const SeqSubstitution &o) const {
		return chromid == o.chromid && pos == o.pos && base == o.base;
	}
};

// -------------------- GenomeSeqFetch  -----------------------
// !!!!!!!!! IN CASE OF ERROR THIS CLASS THROWS TGLException  !!!!!!!!!!!!!!!!

class GenomeSeqFetch {
public:
	// FASTA_READ_FAILED: a read of a FASTA genome that failed (the FASTA or its index is not
	// readable, or not the one the genome was opened on), which the sequence virtual tracks
	// raise; INVALID_INTERVAL: an interval outside its chromosome
	enum Errors { FILE_READ_FAILED, INVALID_INTERVAL, FASTA_READ_FAILED };

	static bool is_fasta_read_error(const TGLException &e) {
		return e.type() == typeid(GenomeSeqFetch) && e.code() == FASTA_READ_FAILED;
	}

	GenomeSeqFetch();
	~GenomeSeqFetch();

	void set_seqdir(const std::string &dir);
	void set_substitution(const SeqSubstitution &sub);
	// Whether reads currently carry a substituted base (gextract.variants).
	bool has_substitution() const { return m_sub.chromid >= 0; }
	void read_interval(const GInterval &interval, const GenomeChromKey &chromkey, std::vector<char> &result);

private:
	std::string  m_seqdir;
	int          m_cur_chromid;
	BufferedFile m_bfile;
	SeqSubstitution m_sub;

	// Read-ahead for sequential reads, kept apart from m_bfile's buffer, which is small for
	// scattered intervals. Offsets are positions in the open file; the previous read decides
	// whether the next one is sequential.
	std::vector<char>  m_readahead;
	int64_t            m_readahead_start;
	int64_t            m_readahead_end;
	int64_t            m_prev_start;
	int64_t            m_prev_end;

	// Reads size bytes at offset of the open file into buf; returns the number of bytes read.
	uint64_t read_file(int64_t offset, char *buf, uint64_t size);
	void reset_readahead();

	// Single-interval cache for sequence-based vtracks
	bool               m_cache_valid;
	GInterval          m_cached_interval;
	std::vector<char>  m_cached_seq;

	// Indexed genome support
	bool                              m_indexed_mode;
	std::unique_ptr<GenomeIndex>      m_index;

	// FASTA genome (gsetroot on a FASTA: seq/genome.fa with its .fai in the private root): name -> .fai line
	struct FaiEntry { int64_t size, offset, line_bases, line_bytes; };
	bool                                     m_fasta_mode = false;
	std::unordered_map<std::string, FaiEntry> m_fai;
	std::string                              m_fasta_name, m_fai_name;   // the user's FASTA and .fai, for messages
	// Reads and checks the .fai of a FASTA of fasta_size bytes into m_fai
	void load_fai(const std::string &fai_path, int64_t fasta_size);
	void read_fasta(const GInterval &interval, const GenomeChromKey &chromkey, std::vector<char> &result);
};

#endif /* GENOMESEQFETCH_H_ */
