/*
 * GenomeChromKey.cpp
 *
 * The aliases file of a database, <groot>/chrom_aliases.tsv
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>

#include "GenomeChromKey.h"
#include "pymisha.h"

void GenomeChromKey::set_aliases_file(const string &path)
{
	m_aliases_file = std::make_shared<AliasesFile>(path);
}

const GenomeChromKey::Name2id &GenomeChromKey::file_aliases() const
{
	AliasesFile &file = *m_aliases_file;
	std::call_once(file.read, [this, &file]() { read_aliases_file(file); });
	if (!file.warning.empty() && !file.warned.load())
		report_aliases_file_warning(file);
	return file.alias2id;
}

// Reported once, in the process and thread that run Python: a lookup in a thread of a call, or in a
// multitasking kid, leaves it to the next lookup there
void GenomeChromKey::report_aliases_file_warning(AliasesFile &file) const
{
	if (PyMisha::is_kid() || !PyGILState_Check() || file.warned.exchange(true))
		return;
	if (PyErr_WarnEx(PyExc_UserWarning, file.warning.c_str(), 1) < 0) {
		// warnings turned into errors
		PyErr_Clear();
		TGLError("%s", file.warning.c_str());
	}
}

namespace {

// A line without its line end ("\n", "\r\n")
void chomp(string &line)
{
	while (!line.empty() && (line.back() == '\n' || line.back() == '\r'))
		line.pop_back();
}

bool is_blank(const string &line)
{
	return line.find_first_not_of(' ') == string::npos;
}

// The fields of a line as R's data.table::fread reads them: separated by tabs, each without the
// spaces around it, and a field that starts with a double quote is what is up to the quote that
// ends it (one followed by a tab or by the end of the line), tabs included. A field whose quote is
// not closed keeps it, and *unclosed is set. The strings of *fields are reused (a file has millions
// of lines), so its size is the number of fields of the line.
void split_fields(const string &line, vector<string> &fields, bool *unclosed)
{
	size_t n = 0;
	auto add = [&fields, &n](const string &src, size_t pos, size_t len) {
		if (n == fields.size())
			fields.emplace_back();
		fields[n++].assign(src, pos, len);
	};

	size_t pos = 0;
	for (;;) {
		size_t start = pos;
		while (start < line.size() && line[start] == ' ')
			++start;
		if (start < line.size() && line[start] == '"') {
			size_t quote = start;
			for (;;) {
				quote = line.find('"', quote + 1);
				if (quote == string::npos)
					break;
				size_t after = line.find_first_not_of(' ', quote + 1);
				if (after == string::npos || line[after] == '\t')
					break;
			}
			if (quote != string::npos) {
				add(line, start + 1, quote - start - 1);
				size_t next = line.find('\t', quote + 1);
				if (next == string::npos)
					break;
				pos = next + 1;
				continue;
			}
			*unclosed = true;
		}
		size_t next = line.find('\t', start);
		size_t end = next == string::npos ? line.size() : next;
		while (end > start && line[end - 1] == ' ')
			--end;
		add(line, start, end - start);
		if (next == string::npos)
			break;
		pos = next + 1;
	}
	fields.resize(n);
}

int column(const vector<string> &header, const char *name)
{
	for (size_t i = 0; i < header.size(); ++i) {
		if (header[i] == name)
			return (int)i;
	}
	return -1;
}

}  // namespace

// The format R misha's .compute_chrom_aliases reads (with data.table::fread): tab-separated
// fields (split_fields) under a header line, which names the columns. Two layouts:
//   - "canonical", "alias" and "source" columns (written by gdb_build_genome): each row maps its
//     alias to its canonical name;
//   - "canonical" and any of "refseqAccession", "genbankAccession", "sequenceName" and
//     "chrName" (written by R misha's NCBI builds before 5.6.30): each of those maps to the
//     canonical name of its row, the earlier column of the list winning over a later one.
// Other columns are not read, and a file without a "canonical" column or any alias column adds
// no aliases. A row adds its aliases when its canonical name is a chromosome of the database
// (as its chrom_sizes.txt names it, with the "chr" prefix of a per-chromosome database). An empty
// alias, or one that is a chromosome name or an alias of add_chrom_alias, is skipped, and of the
// rows that give the same alias the first one wins. As fread finds the table, the header is the
// first line with as many fields as the line after it (a UTF-8 byte order mark and blank lines
// before it are skipped), and the rows end at the first blank line or at the first line whose
// number of fields differs from the header's: the rows after it are not read, with a warning. A
// quote that does not close is a warning too. A file that cannot be read adds no aliases, as in R.
void GenomeChromKey::read_aliases_file(AliasesFile &file) const
{
	FILE *fp = fopen(file.path.c_str(), "r");
	if (!fp)
		return;

	char *buf = NULL;
	size_t cap = 0;
	uint64_t lineno = 0;
	string line;
	bool pushed_back = false;

	// the next line without its line end; false at the end of the file
	auto next_line = [&]() {
		if (pushed_back) {
			pushed_back = false;
			return true;
		}
		ssize_t len = getline(&buf, &cap, fp);
		if (len < 0)
			return false;
		++lineno;
		line.assign(buf, len);
		if (lineno == 1 && !line.compare(0, 3, "\xEF\xBB\xBF"))
			line.erase(0, 3);
		chomp(line);
		return true;
	};

	vector<string> header;
	vector<string> fields;
	bool unclosed = false;  // a field opened a double quote and did not close it
	while (next_line()) {
		if (is_blank(line))
			continue;
		split_fields(line, fields, &unclosed);
		if (header.empty()) {
			header.swap(fields);
			continue;
		}
		if (fields.size() == header.size()) {
			pushed_back = true;
			break;
		}
		header.swap(fields);    // the line before was not the header
	}

	if (header.empty()) {
		free(buf);
		fclose(fp);
		file.warning = file.path + " is empty: it adds no chromosome aliases";
		return;
	}

	int canonical_col = column(header, "canonical");
	vector<int> alias_cols;
	if (column(header, "alias") >= 0 && column(header, "source") >= 0)
		alias_cols.push_back(column(header, "alias"));
	else {
		for (const char *name : { "refseqAccession", "genbankAccession", "sequenceName", "chrName" }) {
			if (column(header, name) >= 0)
				alias_cols.push_back(column(header, name));
		}
	}

	if (canonical_col < 0 || alias_cols.empty()) {
		free(buf);
		fclose(fp);
		return;
	}

	// a guess of the number of rows, from the size of the file
	struct stat st;
	if (!fstat(fileno(fp), &st))
		file.alias2id.reserve(st.st_size / 32);

	// the aliases of the columns after the first one, added once all the rows are read
	vector<vector<pair<string, int>>> later_cols(alias_cols.size() - 1);
	uint64_t blank_line = 0;

	auto add = [this, &file](const string &alias, int id) {
		if (alias.empty() || m_name2id.count(alias) || m_alias2id.count(alias))
			return;
		file.alias2id.emplace(alias, id);
	};

	while (next_line()) {
		if (is_blank(line)) {
			if (!blank_line)
				blank_line = lineno;
			continue;
		}
		if (blank_line) {
			file.warning = file.path + ": line " + to_string(blank_line) +
				" is blank, so the chromosome aliases after it are not read";
			break;
		}

		split_fields(line, fields, &unclosed);
		if (fields.size() != header.size()) {
			file.warning = file.path + ": line " + to_string(lineno) + " has " + to_string(fields.size()) +
				" fields where the header line has " + to_string(header.size()) +
				", so the chromosome aliases from it on are not read";
			break;
		}

		Name2id::const_iterator icanonical = m_name2id.find(fields[canonical_col]);
		if (icanonical == m_name2id.end())
			continue;
		add(fields[alias_cols[0]], icanonical->second);
		for (size_t i = 1; i < alias_cols.size(); ++i)
			later_cols[i - 1].emplace_back(fields[alias_cols[i]], icanonical->second);
	}

	for (const auto &col : later_cols) {
		for (const auto &alias : col)
			add(alias.first, alias.second);
	}

	if (file.warning.empty() && unclosed)
		file.warning = file.path + ": a field opens a double quote that does not close, so the field is read with the quote";

	free(buf);
	fclose(fp);
}
