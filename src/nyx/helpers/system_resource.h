#pragma once

#include <stdexcept>

#ifdef __APPLE__
    #include <mach/mach.h>
#endif

#ifdef _WIN32
    #ifndef NOMINMAX
        #define NOMINMAX	// Prevent converting std::min(), max(), ... into macros
    #endif
    #include <windows.h>
#endif

#ifdef __linux__
    #include <unistd.h>
    #include "linux_memory.h"
#endif

namespace Nyxus
{
    // Physical memory, in bytes, that this process can take without swapping.
    // Throws if the operating system does not report it.

#ifdef __APPLE__
    inline unsigned long long getAvailPhysMemory()
    {
        // mach_host_self() returns a new reference to the port at each call
        mach_port_t host = mach_host_self();
        vm_size_t page_size = 0;
        vm_statistics64_data_t stats;
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        bool ok = host_page_size (host, &page_size) == KERN_SUCCESS
            && host_statistics64 (host, HOST_VM_INFO64, (host_info64_t) &stats, &count) == KERN_SUCCESS;
        mach_port_deallocate (mach_task_self(), host);
        if (! ok)
            throw std::runtime_error ("Error querying the available memory: host_statistics64() failed");

        // inactive pages are reclaimed on demand
        return ((unsigned long long) stats.free_count + stats.inactive_count) * page_size;
    }
#endif

#ifdef _WIN32
    inline unsigned long long getAvailPhysMemory()
    {
        MEMORYSTATUSEX status;
        status.dwLength = sizeof(status);
        if (! GlobalMemoryStatusEx(&status))
            throw std::runtime_error ("Error querying the available memory: GlobalMemoryStatusEx() failed");
        return status.ullAvailPhys;
    }
#endif

#ifdef __linux__
    inline unsigned long long getAvailPhysMemory()
    {
        long pages = sysconf(_SC_AVPHYS_PAGES);
        long page_size = sysconf(_SC_PAGE_SIZE);
        if (pages < 0 || page_size < 0)
            throw std::runtime_error ("Error querying the available memory: sysconf() failed");
        return linux_avail_memory ("/proc", "/sys/fs/cgroup", (unsigned long long) pages * page_size);
    }
#endif

} // namespace Nyxus
