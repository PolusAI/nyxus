#pragma once

#include <algorithm>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include "fsystem.h"

// The memory a Linux process can still take, read from the proc and cgroup file systems.
// The mount points are parameters and no OS header is needed, so this builds on every platform.

namespace Nyxus
{
	// Value of the entry 'key' in a file of "key value" lines (/proc/meminfo, memory.stat).
	// Returns false if the file or the entry is missing.
	inline bool read_keyed_value (const fs::path& file, const std::string& key, unsigned long long& value)
	{
		std::ifstream f (file);
		std::string line;
		while (std::getline(f, line))
		{
			std::istringstream ss (line);
			std::string k;
			unsigned long long v;
			if (ss >> k >> v && k == key)
			{
				value = v;
				return true;
			}
		}
		return false;
	}

	// Bytes that can still be allocated under the limit of the cgroup directory 'dir' before the kernel
	// kills a process of the group; the largest value of the type if the directory sets no limit.
	// The group's usage counts its page cache, which the kernel drops before it enforces the limit,
	// so the cache counts as available.
	inline unsigned long long cgroup_dir_headroom (const fs::path& dir, bool v2)
	{
		// a v2 group without a limit holds the word "max", which does not parse as a number
		unsigned long long limit;
		std::ifstream flimit (dir / (v2 ? "memory.max" : "memory.limit_in_bytes"));
		if (! (flimit >> limit))
			return std::numeric_limits<unsigned long long>::max();

		unsigned long long usage = 0;
		std::ifstream fusage (dir / (v2 ? "memory.current" : "memory.usage_in_bytes"));
		if (! (fusage >> usage))
			usage = 0;

		// v1 reports a group's own cache and, with the prefix total_, that of its whole subtree. The usage covers the subtree.
		const std::string prefix = v2 ? "" : "total_";
		unsigned long long inactive = 0, active = 0;
		read_keyed_value (dir / "memory.stat", prefix + "inactive_file", inactive);
		read_keyed_value (dir / "memory.stat", prefix + "active_file", active);

		const unsigned long long held = usage - std::min (usage, inactive + active);
		return limit - std::min (limit, held);
	}

	// The tightest headroom among the process's memory cgroup and its ancestors: a limit binds the whole
	// subtree under it. 'self_cgroup' is /proc/self/cgroup, 'cgroup_root' is /sys/fs/cgroup.
	inline unsigned long long cgroup_headroom (const fs::path& self_cgroup, const fs::path& cgroup_root)
	{
		unsigned long long headroom = std::numeric_limits<unsigned long long>::max();

		// each line is hierarchy-ID:controller-list:path; v2 has the ID 0 and an empty list
		std::ifstream f (self_cgroup);
		std::string line;
		while (std::getline(f, line))
		{
			const size_t c1 = line.find(':'),
				c2 = c1 == std::string::npos ? c1 : line.find(':', c1 + 1);
			if (c2 == std::string::npos)
				continue;

			const std::string controllers = "," + line.substr(c1 + 1, c2 - c1 - 1) + ",";
			const bool v2 = controllers == ",,";
			if (! v2 && controllers.find(",memory,") == std::string::npos)
				continue;

			const fs::path root = v2 ? cgroup_root : cgroup_root / "memory";
			const size_t name = line.find_first_not_of ('/', c2 + 1);
			fs::path group = name == std::string::npos ? "" : line.substr(name);

			// a group outside the process's cgroup namespace shows as /../..., which the mount does not hold
			if (std::find(group.begin(), group.end(), fs::path("..")) != group.end())
				group.clear();

			// Up to the mount's root. A container can see its own group mounted as the root while the path names
			// the group on the host; the directories of that path do not exist and set no limit.
			for (; ! group.empty(); group = group.parent_path())
				headroom = std::min (headroom, cgroup_dir_headroom (root / group, v2));
			headroom = std::min (headroom, cgroup_dir_headroom (root, v2));
		}

		return headroom;
	}

	// MemAvailable (free memory plus what the kernel can reclaim without swapping), capped by the cgroup limits.
	// 'free_bytes' stands in for MemAvailable where /proc/meminfo does not report it.
	inline unsigned long long linux_avail_memory (const fs::path& proc_root, const fs::path& cgroup_root, unsigned long long free_bytes)
	{
		unsigned long long avail = free_bytes, kb;
		if (read_keyed_value (proc_root / "meminfo", "MemAvailable:", kb))
			avail = kb * 1024;

		return std::min (avail, cgroup_headroom (proc_root / "self" / "cgroup", cgroup_root));
	}
}
