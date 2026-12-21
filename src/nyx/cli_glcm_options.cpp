#include <cerrno>
#include <climits>
#include <cstdlib>
#include "cli_glcm_options.h"
#include "cli_option_constants.h"
#include "features/glcm.h"

using namespace Nyxus;

bool GLCMoptions::parse_input()
{
	std::vector<int> parsed;	// becomes the angle list only once every GLCM option is accepted

	if (!rawAngles.empty())
	{
		//==== Parse rotations. Each entry is read as a whole integer and refused past the int range
		// rather than wrapped, so no value can arrive at check_angles() as an angle it is not
		std::vector<std::string> tokens;
		Nyxus::parse_delimited_string (rawAngles, ",", tokens);
		for (const auto& tok : tokens)
		{
			const char* psz = tok.c_str();
			char* endptr = nullptr;
			errno = 0;
			long long v = std::strtoll (psz, &endptr, 10);
			if (endptr == psz || *endptr != '\0' || errno == ERANGE || v < INT_MIN || v > INT_MAX)
			{
				ermsg = std::string("Error in ") + clo_GLCMANGLES + "=" + rawAngles + ": expecting comma-separated integers";
				return false;
			}
			parsed.push_back ((int) v);
		}

		// Each angle gets an output column of its own, so only an angle the matrix supports, listed once,
		// is accepted
		if (auto err = GLCMFeature::check_angles (parsed))
		{
			ermsg = std::string("Error in ") + clo_GLCMANGLES + "=" + rawAngles + ": " + *err;
			return false;
		}
	}

	if (!rawOffs.empty())
	{
		// string -> real
		int x;
		bool ok = Nyxus::parse_as_int (rawOffs, x);
		if (!ok || x <= 0)
		{
			ermsg = std::string("Error in ") + clo_GLCMOFFSET + "=" + rawOffs + ": expecting a positive integer value";
			return false;
		}

		// set feature class parameter
		offset_ = x;
	}

	if (!rawAngles.empty())
	{
		glcmAngles = parsed;
		GLCMFeature::angles = glcmAngles;
	}

	return true;
}

bool GLCMoptions::empty()
{
	return rawAngles.empty() && rawOffs.empty();
}

std::string GLCMoptions::get_last_er_msg()
{
	return ermsg;
}

