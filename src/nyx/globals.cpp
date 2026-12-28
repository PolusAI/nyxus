#include "environment.h"
#include "globals.h"
#include "helpers/timing.h"

namespace Nyxus
{
	// Nested ROI
	std::unordered_map <std::string, NestableRois> nestedRoiData;

	// Shows a message in CLI or Python terminal 
	void sureprint (const std::string& msg, bool send_to_stderr)
	{
#ifdef WITH_PYTHON_H
		pybind11::print(msg);
#else
		if (send_to_stderr)
			std::cerr << msg;
		else
			std::cout << msg;
#endif
	}
}
