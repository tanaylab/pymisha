#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <memory>
#include <sys/stat.h>
#include <unistd.h>
#include <climits>

#include "port.h"

#include "GenomeSeqFetch.h"
#include "GenomeIndex.h"

// Scattered short intervals, the usual case, are read through m_bfile's buffer, which a miss fills
// (a request at least as large goes straight to the file), so its size is what each such interval
// costs to read. A read that starts inside the previous read, or right at its end, and runs past it
// (bins or tiles scanned in order) fills a larger read-ahead instead, which also asks the kernel
// for sequential read-ahead: a small buffer alone would make a scan of short bins issue a read per
// buffer, a round trip each when the file is not in the page cache.
static const unsigned SEQ_BUFFER_SIZE = 4096;
static const int64_t  SEQ_READAHEAD_SIZE = 131072;

GenomeSeqFetch::GenomeSeqFetch()
    : m_cur_chromid(-1), m_bfile(SEQ_BUFFER_SIZE), m_cache_valid(false), m_indexed_mode(false)
{
    reset_readahead();
}

GenomeSeqFetch::~GenomeSeqFetch() = default;

void GenomeSeqFetch::reset_readahead()
{
    m_readahead_start = m_readahead_end = 0;
    m_prev_start = m_prev_end = -1;
}

uint64_t GenomeSeqFetch::read_file(int64_t offset, char *buf, uint64_t size)
{
    const int64_t end = offset + (int64_t)size;
    const bool sequential = offset > m_prev_start && offset <= m_prev_end && end > m_prev_end;

    m_prev_start = offset;
    m_prev_end = end;

    if (offset >= m_readahead_start && end <= m_readahead_end) {
        memcpy(buf, &m_readahead[offset - m_readahead_start], size);
        return size;
    }

    m_bfile.seek(offset, SEEK_SET);
    if (!sequential || size >= SEQ_BUFFER_SIZE)
        return m_bfile.read(buf, size);

    const uint64_t want = (uint64_t)std::max<int64_t>(std::min(SEQ_READAHEAD_SIZE, m_bfile.file_size() - offset), (int64_t)size);
    m_readahead.resize(SEQ_READAHEAD_SIZE);
    const uint64_t got = m_bfile.read(m_readahead.data(), want);
    m_readahead_start = offset;
    m_readahead_end = offset + (int64_t)got;
    const uint64_t n = std::min(size, got);
    memcpy(buf, m_readahead.data(), n);
    return n;
}

void GenomeSeqFetch::set_seqdir(const std::string &dir) {
    m_seqdir = dir;
    reset_readahead();
    m_cache_valid = false;
    m_cur_chromid = -1;

    m_index.reset();
    if (m_bfile.opened())
        m_bfile.close();

    // Indexed format: genome.idx and genome.seq both, as R (.is_per_chromosome_db,
    // gdb.convert_to_indexed) and rdb::is_db_indexed count it; a genome.idx left alone by an
    // interrupted conversion is not
    std::string idx_path = m_seqdir + "/genome.idx";
    std::string genome_seq_path = m_seqdir + "/genome.seq";
    struct stat st;

    // FASTA genome: only the private root that gsetroot makes for a FASTA file, which carries
    // the marker file; an ordinary database reads its own sequence files, whatever else lies in seq/
    m_fasta_mode = false;
    m_fai.clear();
    std::string fa_path = m_seqdir + "/genome.fa";
    if (stat((m_seqdir + "/../" FASTA_ROOT_MARKER).c_str(), &st) == 0) {
        m_indexed_mode = false;
        m_fasta_mode = true;
        // error messages name the user's files: the FASTA from the marker (its one line), the
        // index from the link to it
        m_fasta_name = fa_path;
        if (FILE *mf = fopen((m_seqdir + "/../" FASTA_ROOT_MARKER).c_str(), "r")) {
            char line[PATH_MAX];
            if (fgets(line, sizeof(line), mf)) {
                line[strcspn(line, "\r\n")] = '\0';
                if (*line)
                    m_fasta_name = line;
            }
            fclose(mf);
        }
        m_fai_name = fa_path + ".fai";
        char target[PATH_MAX];
        ssize_t n = readlink(m_fai_name.c_str(), target, sizeof(target) - 1);
        if (n > 0) {
            target[n] = '\0';
            m_fai_name = target;
        }
        if (m_bfile.open(fa_path.c_str(), "rb") < 0 || m_bfile.error())
            TGLError<GenomeSeqFetch>(FASTA_READ_FAILED, "Failed to open %s: %s", m_fasta_name.c_str(), strerror(errno));
        load_fai(fa_path + ".fai", m_bfile.file_size());
        return;
    }

    if (stat(idx_path.c_str(), &st) == 0 && stat(genome_seq_path.c_str(), &st) == 0) {
        // Indexed mode: load index and open main genome.seq file
        m_indexed_mode = true;
        m_index = std::make_unique<GenomeIndex>();
        m_index->load(idx_path);

        // Open the consolidated genome.seq file
        std::string seq_path = m_seqdir + "/genome.seq";
        if (m_bfile.open(seq_path.c_str(), "rb") < 0) {
            TGLError<GenomeSeqFetch>(FILE_READ_FAILED,
                "Failed to open genome.seq: %s", strerror(errno));
        }
        if (m_bfile.error()) {
            TGLError<GenomeSeqFetch>(FILE_READ_FAILED,
                "Failed to open genome.seq: %s", strerror(errno));
        }
    } else {
        // Per-chromosome mode
        m_indexed_mode = false;
    }
}

// Parses a field of digits only (as R's ^[0-9]+$) of at most 2^63-1
static bool parse_int64(const std::string &s, int64_t &v)
{
    if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos)
        return false;
    char *end;
    errno = 0;
    long long x = strtoll(s.c_str(), &end, 10);
    if (errno || *end)
        return false;
    v = x;
    return true;
}

// Whether s is a field of a minus sign and digits
static bool is_negative_int(const std::string &s)
{
    return s.size() > 1 && s[0] == '-' && s.find_first_not_of("0123456789", 1) == std::string::npos;
}

// Whether s is well-formed UTF-8
static bool is_utf8(const std::string &s)
{
    size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char c = (unsigned char)s[i];
        size_t len;
        uint32_t cp;
        if (c < 0x80) {
            i++;
            continue;
        } else if ((c & 0xE0) == 0xC0) {
            len = 2;
            cp = c & 0x1F;
        } else if ((c & 0xF0) == 0xE0) {
            len = 3;
            cp = c & 0x0F;
        } else if ((c & 0xF8) == 0xF0) {
            len = 4;
            cp = c & 0x07;
        } else
            return false;
        if (i + len > n)
            return false;
        for (size_t k = 1; k < len; k++) {
            unsigned char d = (unsigned char)s[i + k];
            if ((d & 0xC0) != 0x80)
                return false;
            cp = (cp << 6) | (d & 0x3F);
        }
        // overlong forms, surrogates and code points past U+10FFFF
        if ((len == 2 && cp < 0x80) || (len == 3 && cp < 0x800) || (len == 4 && (cp < 0x10000 || cp > 0x10FFFF)) ||
            (cp >= 0xD800 && cp <= 0xDFFF))
            return false;
        i += len;
    }
    return true;
}

void GenomeSeqFetch::load_fai(const std::string &fai_path, int64_t fasta_size)
{
    FILE *f = fopen(fai_path.c_str(), "r");
    if (!f)
        TGLError<GenomeSeqFetch>(FASTA_READ_FAILED, "Failed to open %s: %s", m_fai_name.c_str(), strerror(errno));
    std::unique_ptr<FILE, int (*)(FILE *)> guard(f, fclose);
    std::string line;
    int c;
    auto bad = [this](const std::string &name, const char *why) {
        TGLError<GenomeSeqFetch>(FASTA_READ_FAILED, "Invalid FASTA index %s, contig %s: %s", m_fai_name.c_str(), name.c_str(), why);
    };
    // lines end at LF, CRLF or a lone CR; a line of only spaces and tabs is blank (as R's
    // readLines and trimws read the .fai in gsetroot)
    while (true) {
        line.clear();
        while ((c = fgetc(f)) != EOF && c != '\n' && c != '\r')
            line.push_back((char)c);
        if (c == '\r') {
            int next = fgetc(f);
            if (next != '\n' && next != EOF)
                ungetc(next, f);
        }
        if (line.find_first_not_of(" \t") != std::string::npos) {
            std::vector<std::string> cols;
            size_t from = 0, tab;
            while ((tab = line.find('\t', from)) != std::string::npos) {
                cols.push_back(line.substr(from, tab - from));
                from = tab + 1;
            }
            cols.push_back(line.substr(from));
            const std::string &name = cols[0];
            FaiEntry e;
            if (cols.size() != 5)
                bad(name, "expected 5 tab-separated columns (name, length, offset, line bases, line bytes)");
            if (!is_utf8(name))
                bad(name, "the name is not UTF-8 text");
            // chrom_sizes.txt must give the name back: no space or control character
            if (name.empty() || std::any_of(name.begin(), name.end(), [](char ch) {
                    return (unsigned char)ch <= 0x20 || (unsigned char)ch == 0x7f; }))
                bad(name, "the name is empty or has a space or a control character");
            if (name == "NA" || name.find('"') != std::string::npos)
                bad(name, "the name NA and names with a double quote cannot be used (R misha refuses them)");
            if (!parse_int64(cols[1], e.size) || !parse_int64(cols[2], e.offset) || !parse_int64(cols[3], e.line_bases) ||
                !parse_int64(cols[4], e.line_bytes)) {
                // the same checks in the same order as pymisha's db._read_fai
                bool digits = true, signed_digits = true;
                for (int k = 1; k < 5; k++) {
                    bool d = !cols[k].empty() && cols[k].find_first_not_of("0123456789") == std::string::npos;
                    digits = digits && d;
                    signed_digits = signed_digits && (d || is_negative_int(cols[k]));
                }
                if (digits)
                    bad(name, "the length, offset, line bases and line bytes must be at most 2^63-1");
                if (signed_digits)
                    bad(name, "the length, offset, line bases and line bytes must not be negative");
                bad(name, "the length, offset, line bases and line bytes must be integers (digits only)");
            }
            if (e.size > 0) {
                if (e.line_bases <= 0)
                    bad(name, "line bases must be positive");
                if (e.line_bytes < e.line_bases || e.line_bytes - e.line_bases > 2)
                    bad(name, "line bytes must be line bases plus 0, 1 or 2");
                // the size is checked first, so that the span cannot overflow
                if (e.offset > fasta_size || e.size > fasta_size - e.offset)
                    bad(name, "the record runs past the end of the FASTA");
                const int64_t span = e.size + (e.line_bytes - e.line_bases) * ((e.size - 1) / e.line_bases);
                if (span > fasta_size - e.offset)
                    bad(name, "the record runs past the end of the FASTA");
            }
            if (!m_fai.emplace(name, e).second)
                bad(name, "the contig appears more than once");
        }
        if (c == EOF)
            break;
    }
}

void GenomeSeqFetch::set_substitution(const SeqSubstitution &sub)
{
	if (sub == m_sub)
		return;
	m_sub = sub;
	m_cache_valid = false;  // the cached read may carry the previous substitution
}

void GenomeSeqFetch::read_interval(const GInterval &interval, const GenomeChromKey &chromkey, vector<char> &result)
{
	// Check cache first
	if (m_cache_valid &&
	    m_cached_interval.chromid == interval.chromid &&
	    m_cached_interval.start == interval.start &&
	    m_cached_interval.end == interval.end &&
	    m_cached_interval.strand == interval.strand) {
		// Cache hit! Return cached sequence
		result = m_cached_seq;
		return;
	}

	result.clear();

	if (m_fasta_mode) {
		read_fasta(interval, chromkey, result);
	} else if (m_indexed_mode) {
		// INDEXED MODE: Read from consolidated genome.seq using index
		const ContigIndexEntry *entry = m_index->get_entry(interval.chromid);
		if (!entry) {
			TGLError<GenomeSeqFetch>(FILE_READ_FAILED,
				"Contig ID %d not found in genome index", interval.chromid);
		}

		// Validate interval bounds
		if (interval.start < 0 || interval.end < 0) {
			TGLError<GenomeSeqFetch>(INVALID_INTERVAL,
				"Invalid interval coordinates: start=%ld end=%ld",
				interval.start, interval.end);
		}

		if (interval.end > (int64_t)entry->length) {
			TGLError<GenomeSeqFetch>(INVALID_INTERVAL,
				"Interval end %ld exceeds contig length %lu for contig %s",
				interval.end, entry->length, entry->name.c_str());
		}

		// Calculate absolute position in genome.seq
		uint64_t abs_offset = entry->offset + interval.start;
		int64_t size = interval.end - interval.start;

		if (size <= 0) {
			if (size == 0)
				size = 1;
			else
				return;
		}

		// Seek and read from consolidated file
		result.resize(size);
		if (read_file(abs_offset, &*result.begin(), result.size()) != result.size()) {
			if (m_bfile.error())
				TGLError<GenomeSeqFetch>(FILE_READ_FAILED,
					"Failed to read sequence data from genome.seq: %s", strerror(errno));
			TGLError<GenomeSeqFetch>(FILE_READ_FAILED,
				"Failed to read sequence data from genome.seq");
		}

	} else {
		// PER-CHROMOSOME MODE: Read from per-chromosome files
		if (m_cur_chromid != interval.chromid) {
			char filename[PATH_MAX];
			const char *chrom_name = chromkey.id2chrom(interval.chromid).c_str();

			// set only once the file is open, so a failed open is tried again on the next read
			m_cur_chromid = -1;
			m_cache_valid = false;  // Invalidate cache on chromosome change
			reset_readahead();

			// Try chromosome name as-is first
			snprintf(filename, sizeof(filename), "%s/%s.seq", m_seqdir.c_str(), chrom_name);
			m_bfile.close();
			m_bfile.open(filename, "rb");

			// If file doesn't exist and name doesn't start with "chr", try with "chr" prefix (backward compatibility)
			if (m_bfile.error() && strncmp(chrom_name, "chr", 3) != 0) {
				snprintf(filename, sizeof(filename), "%s/chr%s.seq", m_seqdir.c_str(), chrom_name);
				m_bfile.open(filename, "rb");
			}

			if (m_bfile.error())
				TGLError<GenomeSeqFetch>(FILE_READ_FAILED, "Reading sequence file %s failed: %s", filename, strerror(errno));
			m_cur_chromid = interval.chromid;
		}

		interval.verify(chromkey, false);

		int64_t size = min(interval.end, m_bfile.file_size()) - interval.start;

		if (size < 0)
			return;

		if (!size)
			size++;

		// Resize output buffer to required size; reserve a bit more to avoid reallocations
		result.resize(size);
		if (read_file(interval.start, &*result.begin(), result.size()) != result.size()) {
			if (m_bfile.error())
				TGLError<GenomeSeqFetch>(FILE_READ_FAILED, "Reading sequence file %s failed: %s", m_bfile.file_name().c_str(), strerror(errno));

			TGLError<GenomeSeqFetch>(FILE_READ_FAILED, "Reading sequence file %s failed", m_bfile.file_name().c_str());
		}
	}

	// The substituted base takes the case of the base it replaces, so masked.*
	// sees the same mask. Applied before the reverse complement, in genome
	// coordinates; the read starts at interval.start in both modes.
	if (m_sub.chromid == interval.chromid && m_sub.pos >= interval.start &&
	    m_sub.pos < interval.start + (int64_t)result.size()) {
		char &c = result[m_sub.pos - interval.start];
		c = islower((unsigned char)c) ? (char)tolower(m_sub.base) : m_sub.base;
	}

	// Apply reverse-complement if needed (same for both modes)
	if (interval.strand == -1) {
		size_t len = result.size();
		for (size_t i = 0; i < len / 2; ++i) {
			char tmp = basepair2complementary(result[len - 1 - i]);
			result[len - 1 - i] = basepair2complementary(result[i]);
			result[i] = tmp;
		}
		// Handle middle element for odd-length sequences
		if (len % 2 == 1) {
			result[len / 2] = basepair2complementary(result[len / 2]);
		}
	}

	// Update cache only for reasonably small sequences to avoid expensive copies
	if (result.size() <= 131072) { // <=128KB
		m_cached_interval = interval;
		m_cached_seq = result;
		m_cache_valid = true;
	} else {
		m_cache_valid = false;
	}
}

void GenomeSeqFetch::read_fasta(const GInterval &interval, const GenomeChromKey &chromkey, vector<char> &result)
{
	const std::string &name = chromkey.id2chrom(interval.chromid);
	auto it = m_fai.find(name);
	if (it == m_fai.end())
		TGLError<GenomeSeqFetch>(FASTA_READ_FAILED, "Chromosome %s is not in the FASTA index", name.c_str());
	const FaiEntry &e = it->second;
	// past the chromosome as the genome has it: an interval outside it; past the record of the
	// index only: the FASTA is not the one the genome was opened on
	if (interval.start < 0 || interval.end > e.size) {
		const int64_t chrom_size = (int64_t)chromkey.get_chrom_size(interval.chromid);
		if (interval.start < 0 || interval.end > chrom_size)
			TGLError<GenomeSeqFetch>(INVALID_INTERVAL, "Interval %s:%ld-%ld is outside the chromosome (size %ld)",
				name.c_str(), interval.start, interval.end, e.size);
		TGLError<GenomeSeqFetch>(FASTA_READ_FAILED, "The FASTA %s is not the one gsetroot opened: its index %s gives "
			"chromosome %s %ld bases, the genome has %ld; call gsetroot again to read the FASTA as it is now",
			m_fasta_name.c_str(), m_fai_name.c_str(), name.c_str(), e.size, chrom_size);
	}
	int64_t start = interval.start, end = interval.end;
	if (end < start)
		return;
	if (end == start) {     // as the other formats: an empty interval reads one base
		if (start >= e.size)
			return;
		end = start + 1;
	}
	if (e.line_bases <= 0)
		TGLError<GenomeSeqFetch>(FASTA_READ_FAILED, "Invalid FASTA index %s, contig %s: line bases must be positive",
			m_fai_name.c_str(), name.c_str());
	// file offsets of the first base and one past the last; the bytes between hold the bases
	// and the line ends, which are dropped
	auto at = [&e](int64_t pos) { return e.offset + pos / e.line_bases * e.line_bytes + pos % e.line_bases; };
	const int64_t from = at(start), to = at(end - 1) + 1;
	std::vector<char> raw(to - from);
	if (read_file(from, raw.data(), raw.size()) != raw.size())
		TGLError<GenomeSeqFetch>(FASTA_READ_FAILED, "Reading %s failed: %s", m_fasta_name.c_str(),
			m_bfile.error() ? strerror(errno) : "short read");
	result.resize(end - start);
	char *out = result.data();
	for (int64_t pos = start; pos < end;) {          // a line at a time
		const int64_t n = std::min(e.line_bases - pos % e.line_bases, end - pos);
		memcpy(out, raw.data() + (at(pos) - from), n);
		out += n;
		pos += n;
	}
	// a line end among the bases: the line width of the index is not the file's
	if (memchr(result.data(), '\n', result.size()) || memchr(result.data(), '\r', result.size()))
		TGLError<GenomeSeqFetch>(FASTA_READ_FAILED,
			"The FASTA index %s does not match %s: a read of %s has a line end among the bases; rebuild the index with samtools faidx",
			m_fai_name.c_str(), m_fasta_name.c_str(), name.c_str());
}
