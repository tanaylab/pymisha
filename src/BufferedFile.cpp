#include <fcntl.h>
#include <string.h>

#include "BufferedFile.h"
#include "TGLException.h"

char BufferedFile::s_write_error[1000];

int64_t BufferedFile::file_size(const char *path)
{
	struct stat st;

	if (::stat(path, &st))
		TGLError("Cannot stat file %s: %s\n", path, strerror(errno));
	return (int64_t)st.st_size;
}

int BufferedFile::open(const char *path, const char *mode, bool lock)
{
	close();
	m_filename = path;
	m_fp = fopen(path, mode);
	if (m_fp) {
		m_writable = mode && (*mode == 'w' || *mode == 'a' || strchr(mode, '+'));
        // Bump stdio buffer to 1 MiB on write modes so streaming writes
        // coalesce into few syscalls (matters on networked filesystems).
        if (mode && (*mode == 'w' || *mode == 'a' || strchr(mode, '+')))
            setvbuf(m_fp, nullptr, _IOFBF, 1 << 20);
        if (lock) {
            struct flock fl;

            // according to fcntl() manual, lock is automatically released when the file description is closed
            memset(&fl, 0, sizeof(fl));
            fl.l_type = strcmp(mode, "r") ? F_WRLCK : F_RDLCK;
        	while (fcntl(fileno(m_fp), F_SETLKW, &fl) == -1) {
        		if (errno != EINTR) {
        			close();
                    return -1;
                }
        	}
        }

		m_eof = false;
		m_virt_pos = m_phys_pos = 0;
		m_sbuf_pos = m_ebuf_pos = 0;
		m_last_io = NO_IO;
		m_pid = getpid();

		fseeko(m_fp, 0, SEEK_END);
		m_file_size = ftello(m_fp);
		fseeko(m_fp, 0, SEEK_SET);
		return 0;
	}
	return -1;
}

void BufferedFile::reopen_in_kid()
{
	m_pid = getpid();
	// a file opened for writing cannot be opened again with its mode ("w" truncates)
	if (m_writable)
		return;
	// closes only this process's descriptor; there is nothing to flush in a file opened for reading
	fclose(m_fp);
	m_fp = fopen(m_filename.c_str(), "rb");
	if (!m_fp)
		TGLError("Failed to reopen file %s: %s", m_filename.c_str(), strerror(errno));
	m_phys_pos = -1;
}

int BufferedFile::close()
{
	if (m_fp) {
		bool write_failed = m_writable && ferror(m_fp);
		int retv = fclose(m_fp);

		if (m_writable && (retv || write_failed) && !s_write_error[0])
			snprintf(s_write_error, sizeof(s_write_error), "Failed to write %s: %s", m_filename.c_str(),
			         retv ? strerror(errno) : "an earlier write failed");
		m_writable = false;
		m_fp = NULL;
		m_eof = true;
		m_phys_pos = -1;
		return retv;
	}
	return 0;
}

int BufferedFile::truncate()
{
    if (m_fp) {
        int retv = ftruncate(fileno(m_fp), m_virt_pos);

        if (!retv) {
            m_phys_pos = -1;
            m_file_size = m_virt_pos;
        }
        return retv;
    }
    return 0;
}
