// Makes an open, empty temp file sparse, so a test can write a record far past the file's end without
// the file system writing out the bytes before it, and returns false where the file system cannot. Its
// own compile unit, so that <windows.h> stays out of test_all.cc.

#include <cstdio>

#ifdef _WIN32
	#define WIN32_LEAN_AND_MEAN
	#define NOMINMAX
	#include <windows.h>
	#include <winioctl.h>
	#include <io.h>
#else
	#include <sys/resource.h>
	#include <sys/stat.h>
	#include <unistd.h>
#endif

bool make_file_sparse (FILE* f)
{
#ifdef _WIN32
	// NTFS writes out every byte between a file's end and a write past it unless the file is sparse
	fflush (f);
	HANDLE h = (HANDLE) _get_osfhandle (_fileno (f));
	if (h == INVALID_HANDLE_VALUE)
		return false;
	DWORD returned = 0;
	return DeviceIoControl (h, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &returned, nullptr) != 0;
#else
	// ext4, XFS, APFS and tmpfs leave a range nothing was written to unallocated; FAT, exFAT and HFS+
	// allocate it. Extending the empty file past the largest offset the tests write (16 GiB) and
	// counting its blocks tells the two apart, and refuses a file system that caps a file below it.
	fflush (f);
	const int fd = fileno (f);
	const off_t probe = (off_t) 17 << 30;
	// A file-size limit below the probe (ulimit -f) would end the process with SIGXFSZ, so such a
	// host is reported as having no room for the tests instead
	struct rlimit lim;
	if (getrlimit (RLIMIT_FSIZE, &lim) == 0 && lim.rlim_cur != RLIM_INFINITY && lim.rlim_cur < (rlim_t) probe)
		return false;
	if (ftruncate (fd, probe) != 0)
		return false;
	struct stat st;
	const bool sparse = fstat (fd, &st) == 0 && (off_t) st.st_blocks * 512 < probe;
	if (ftruncate (fd, 0) != 0)
		return false;
	return sparse;
#endif
}
