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
#include <vector>

#include "BufferedFile.h"
#include "GenomeChromKey.h"
#include "GenomeUtils.h"
#include "GInterval.h"

// Forward declaration
class GenomeIndex;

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
	enum Errors { FILE_READ_FAILED, INVALID_INTERVAL };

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
};

#endif /* GENOMESEQFETCH_H_ */
