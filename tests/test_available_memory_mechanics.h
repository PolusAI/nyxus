#pragma once

// The available memory behind the automatic RAM limit (half of it) and the ceiling of an explicit one.
//
// On Linux it is MemAvailable capped by the memory cgroups. The readers take their mount points as
// arguments, so the tests hand them small copies of /proc and /sys/fs/cgroup and run on every platform.

#include <gtest/gtest.h>
#include <fstream>
#include <limits>
#include <string>
#include "../src/nyx/environment.h"
#include "../src/nyx/helpers/linux_memory.h"
#ifdef __APPLE__
	#include <sys/types.h>
	#include <sys/sysctl.h>
#endif

namespace
{
	const unsigned long long availmem_MB = 1048576, availmem_unlimited = std::numeric_limits<unsigned long long>::max();

	// A /proc and a /sys/fs/cgroup in a temporary directory
	struct AvailMemTree
	{
		fs::path dir, proc, cgroup;

		AvailMemTree (const char* name, const std::string& self_cgroup)
		{
			dir = fs::temp_directory_path() / (std::string("nyxus_availmem_") + name);
			std::error_code ec;
			fs::remove_all (dir, ec);
			proc = dir / "proc";
			cgroup = dir / "cgroup";
			fs::create_directories (cgroup);
			put (proc / "self" / "cgroup", self_cgroup);
			// an idle box whose page cache has filled: 170 MB free, 3271 MB available
			put (proc / "meminfo", "MemTotal:        3961856 kB\nMemFree:          174080 kB\nMemAvailable:    3349504 kB\nCached:          3000000 kB\n");
		}
		~AvailMemTree()
		{
			std::error_code ec;
			fs::remove_all (dir, ec);
		}

		static void put (const fs::path& file, const std::string& text)
		{
			fs::create_directories (file.parent_path());
			std::ofstream (file) << text;
		}

		void put_v2 (const std::string& group, const std::string& limit, unsigned long long usage, unsigned long long inactive, unsigned long long active) const
		{
			const fs::path d = cgroup / group;
			put (d / "memory.max", limit + "\n");
			put (d / "memory.current", std::to_string(usage) + "\n");
			put (d / "memory.stat", "anon 1\nfile 7\ninactive_file " + std::to_string(inactive) + "\nactive_file " + std::to_string(active) + "\n");
		}

		unsigned long long headroom() const { return Nyxus::cgroup_headroom (proc / "self" / "cgroup", cgroup); }
		unsigned long long avail() const { return Nyxus::linux_avail_memory (proc, cgroup, 170 * availmem_MB); }
	};
}

// Memory the kernel can reclaim is available; without the MemAvailable entry the free memory stands in
void test_available_memory_counts_reclaimable_mechanics()
{
	AvailMemTree t ("reclaimable", "0::/\n");
	EXPECT_EQ(t.avail(), 3271 * availmem_MB);

	AvailMemTree::put (t.proc / "meminfo", "MemTotal:        3961856 kB\nMemFree:          174080 kB\n");
	EXPECT_EQ(t.avail(), 170 * availmem_MB);
}

// The limit of the process's own v2 group, less what the group holds; its page cache is not held
void test_available_memory_cgroup_v2_mechanics()
{
	AvailMemTree t ("v2", "0::/user.slice/run.scope\n");
	t.put_v2 ("user.slice/run.scope", std::to_string(512 * availmem_MB), 300 * availmem_MB, 150 * availmem_MB, 50 * availmem_MB);
	t.put_v2 ("user.slice", "max", 2000 * availmem_MB, 0, 0);
	EXPECT_EQ(t.avail(), 412 * availmem_MB);

	// a limit above the machine's available memory changes nothing
	t.put_v2 ("user.slice/run.scope", std::to_string(65536 * availmem_MB), 0, 0, 0);
	EXPECT_EQ(t.avail(), 3271 * availmem_MB);

	// a group that holds its whole limit, or more after the limit was lowered, has nothing left
	t.put_v2 ("user.slice/run.scope", std::to_string(512 * availmem_MB), 600 * availmem_MB, 0, 0);
	EXPECT_EQ(t.avail(), 0);
}

// A limit on an ancestor binds the process, whatever its own group says
void test_available_memory_cgroup_ancestor_mechanics()
{
	AvailMemTree t ("ancestor", "0::/pod/box/leaf\n");
	t.put_v2 ("pod/box/leaf", "max", 0, 0, 0);
	t.put_v2 ("pod/box", std::to_string(2048 * availmem_MB), 0, 0, 0);
	t.put_v2 ("pod", std::to_string(1024 * availmem_MB), 100 * availmem_MB, 0, 0);
	EXPECT_EQ(t.avail(), 924 * availmem_MB);
}

// Inside a container the group is the mount's root, whichever way the path names it
void test_available_memory_cgroup_container_root_mechanics()
{
	for (const char* self : { "0::/\n", "0::/../other.scope\n", "0::/docker/0123abcd\n" })
	{
		AvailMemTree t ("container", self);
		t.put_v2 ("", std::to_string(512 * availmem_MB), 12 * availmem_MB, 0, 0);
		// beside the mount, where an unresolved ".." would lead
		AvailMemTree::put (t.dir / "other.scope" / "memory.max", "1\n");
		EXPECT_EQ(t.avail(), 500 * availmem_MB) << self;
	}
}

// v1 mounts the memory controller in a directory of its own and names its files differently
void test_available_memory_cgroup_v1_mechanics()
{
	AvailMemTree t ("v1", "12:cpu,cpuacct:/docker/cpu\n5:rdma,memory:/docker/box\n1:name=systemd:/docker/sys\n0::/system.slice\n");
	const fs::path root = t.cgroup / "memory", box = root / "docker" / "box";
	AvailMemTree::put (root / "memory.limit_in_bytes", "9223372036854771712\n");	// what v1 reports without a limit
	AvailMemTree::put (box / "memory.limit_in_bytes", std::to_string(1024 * availmem_MB) + "\n");
	AvailMemTree::put (box / "memory.usage_in_bytes", std::to_string(700 * availmem_MB) + "\n");
	AvailMemTree::put (box / "memory.stat", "inactive_file 1\nactive_file 1\ntotal_inactive_file " + std::to_string(300 * availmem_MB)
		+ "\ntotal_active_file " + std::to_string(100 * availmem_MB) + "\n");
	// the groups of the other controllers set no memory limit
	AvailMemTree::put (root / "docker" / "cpu" / "memory.limit_in_bytes", "1\n");
	AvailMemTree::put (root / "docker" / "sys" / "memory.limit_in_bytes", "1\n");
	EXPECT_EQ(t.avail(), 724 * availmem_MB);
}

// No cgroup files, or a file that is not in the expected form: no limit
void test_available_memory_no_cgroup_mechanics()
{
	AvailMemTree t ("none", "0::/user.slice\n");
	EXPECT_EQ(t.headroom(), availmem_unlimited);
	t.put_v2 ("user.slice", "max", 0, 0, 0);
	EXPECT_EQ(t.headroom(), availmem_unlimited);

	AvailMemTree::put (t.proc / "self" / "cgroup", "\nmemory\n0:\n");
	t.put_v2 ("", "1", 0, 0, 0);
	EXPECT_EQ(t.headroom(), availmem_unlimited);

	fs::remove (t.proc / "self" / "cgroup");
	EXPECT_EQ(t.headroom(), availmem_unlimited);
	EXPECT_EQ(t.avail(), 3271 * availmem_MB);
}

// The automatic limit of this very process is half of what the platform has available
void test_available_memory_default_ram_limit_mechanics()
{
	Environment e;
	const unsigned long long avail = 2ULL * e.get_ram_limit();
	EXPECT_GT(avail, 0);

#ifdef __linux__
	// The box is shared, so the figure moves between the two readings
	const unsigned long long expected = Nyxus::linux_avail_memory ("/proc", "/sys/fs/cgroup", 0);
	const unsigned long long slack = expected / 10 + 64 * availmem_MB;
	EXPECT_LT(avail, expected + slack);
	EXPECT_GT(avail + slack, expected);
#endif

#ifdef __APPLE__
	// Less than the machine's total: the kernel and this process hold some of it
	uint64_t total = 0;
	size_t len = sizeof(total);
	ASSERT_EQ(sysctlbyname ("hw.memsize", &total, &len, nullptr, 0), 0);
	EXPECT_LT(avail, total - 64 * availmem_MB);
#endif
}

// An explicit limit is accepted up to the machine's total on macOS and up to the available memory elsewhere.
// A refused one leaves the limit as it was.
void test_available_memory_explicit_ram_limit_mechanics()
{
	Environment e;
	const size_t default_limit = e.get_ram_limit();

#ifdef __APPLE__
	uint64_t total = 0;
	size_t len = sizeof(total);
	ASSERT_EQ(sysctlbyname ("hw.memsize", &total, &len, nullptr, 0), 0);
	const size_t ceiling_MB = total / availmem_MB;
	EXPECT_FALSE(e.set_ram_limit (ceiling_MB + 1));
	EXPECT_EQ(e.get_ram_limit(), default_limit);
	// far above the free and inactive memory the default is half of
	ASSERT_TRUE(e.set_ram_limit (ceiling_MB));
	EXPECT_EQ(e.get_ram_limit(), ceiling_MB * availmem_MB);
#else
	// twice the available memory, a margin for what other processes release meanwhile
	EXPECT_FALSE(e.set_ram_limit (4 * (default_limit / availmem_MB) + 1));
	EXPECT_EQ(e.get_ram_limit(), default_limit);
	ASSERT_TRUE(e.set_ram_limit (1));
	EXPECT_EQ(e.get_ram_limit(), availmem_MB);
#endif
}
