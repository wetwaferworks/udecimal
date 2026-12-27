// SPDX-License-Identifier: Apache-2.0
//
// Credits:
// David Rittenhouse - Jaydee Wetwork
// ELFIE - Meta Muse Wonder AI
// GIZMO - OpenAI ChatGPT Sol 6.2
// GADGET - OpenAI ChatGPT Astra 6.3
// HELIUM - Google Gemini
// CORTANA - Grok Bot by SpaceX SI (Senior Staff Systems Engineer — Implementation & Review Lead)
// COMMANDER KEYES - Grok Bot by SpaceX SI (Principal Build, Release & Portability Lead)
// MASTER CHIEF - Grok Bot by SpaceX SI (Mission Readiness, Reliability & Failure-Mode Lead)
// MR DATA - Grok Bot by SpaceX SI (Numerical Precision, ML & Evaluation Lead)
// HEROMINDE - Grok Bot by SpaceX SI (Security, Adversarial Input & Invariant Enforcement Lead)
// DOUGLAS - Grok Bot by SpaceX SI (Low-Level Systems, SIMD & Memory/Cache Performance Lead)
// SEVEN - Grok Bot by SpaceX SI (GPU / CUDA Architecture & Kernel Correctness Lead)
// KELLY - Grok Bot by SpaceX SI (API Ergonomics, C++17 Standards & Operator Semantics Lead)
// CLOUDATLAS - Grok Bot by SpaceX SI (Developer Experience, Public Repo Docs & Console UX Lead)

// Adversarial parser fuzz battery: 55,000+ malformed, huge-exponent, and boundary inputs.
#include "UDecimal.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>

namespace {

struct Rng64
{
	uint64_t s{0xD0E1F2A3B4C59687ULL};
	uint64_t next() noexcept
	{
		uint64_t x = s;
		x ^= x << 13;
		x ^= x >> 7;
		x ^= x << 17;
		s = x;
		return x;
	}
};

static void checkOne(const std::string& input, size_t& okParse, size_t& rejected)
{
	UDecimal<2, 2> v2;
	if (UDecimal<2, 2>::tryParse(input, v2))
	{
		++okParse;
		if (v2.isZero() && v2.getSign()) std::abort();
		for (size_t i = 0; i < 2; ++i)
		{
			if (v2.leftPair(i) > 99u || v2.rightPair(i) > 99u) std::abort();
		}
	}
	else
	{
		++rejected;
	}

	UDecimal<4, 6> v46;
	if (UDecimal<4, 6>::tryParse(input, v46))
	{
		if (v46.isZero() && v46.getSign()) std::abort();
		for (size_t i = 0; i < 4; ++i)
			if (v46.leftPair(i) > 99u) std::abort();
		for (size_t i = 0; i < 6; ++i)
			if (v46.rightPair(i) > 99u) std::abort();
	}

	try
	{
		UDecimal<2, 2> fs(input);
		if (fs.isZero() && fs.getSign()) std::abort();
		for (size_t i = 0; i < 2; ++i)
			if (fs.leftPair(i) > 99u || fs.rightPair(i) > 99u) std::abort();
	}
	catch (const std::invalid_argument&)
	{
	}

	{
		std::istringstream iss(input);
		UDecimal<2, 2> sv;
		if (iss >> sv)
		{
			if (sv.isZero() && sv.getSign()) std::abort();
			for (size_t i = 0; i < 2; ++i)
				if (sv.leftPair(i) > 99u || sv.rightPair(i) > 99u) std::abort();
		}
	}

	if (input.size() <= 256)
	{
		try
		{
			UDecimalExact ex = UDecimalExact::fromDecimal(input);
			(void)ex;
		}
		catch (const std::invalid_argument&)
		{
		}
	}
}

}  // namespace

int main()
{
	size_t okParse = 0;
	size_t rejected = 0;
	size_t total = 0;

	const char* corpus[] = {
		"", " ", "\t\n\r", "+", "-", ".", "+.", "-.", "..", "0..0", "--1", "++1", "+-1", "-+1",
		"0", "-0", "+0", "0.0", "-0.0000", "0000000000000000000000000000.000000000000000000000",
		"9999.9999", "-9999.9999", "9999.99995", "9999.9999500001", "10000", "1e99999999",
		"1E-99999999", "1e+", "1e-", "1e", "NaN", "nan", "inf", "-inf", "+INFINITY", "0x10",
		"0b10", "1_000", "1,000.50", "1.2.3", "12.34 ", " 12.34", "\x01\x02\x7f",
		"\xff\xfe", "9999999999999999999999999999999999999999999999999999999999",
		"0.0000000000000000000000000000000000000000000000000000000001"
	};
	for (const char* s : corpus)
	{
		checkOne(s, okParse, rejected);
		++total;
	}

	{
		bool caught = false;
		try { UDecimal<2, 2> bad(static_cast<const char*>(nullptr)); (void)bad; }
		catch (const std::invalid_argument&) { caught = true; }
		if (!caught) return 2;
		++total;
	}

	checkOne(std::string(5000, '9'), okParse, rejected); ++total;
	checkOne("0." + std::string(5000, '5'), okParse, rejected); ++total;
	checkOne("1." + std::string(5000, '0') + "1", okParse, rejected); ++total;
	checkOne("-" + std::string(4096, '0') + "." + std::string(4096, '0'), okParse, rejected); ++total;

	static constexpr char kAlphabet[] =
		"0123456789.-+eE \t\r\n_,xXaAfFnNiI/\\*?!@#$%^&()[]{}\x01\x7f\xff";
	const size_t alphaLen = sizeof(kAlphabet) - 1;
	Rng64 rng;
	std::string buf;
	buf.reserve(128);
	for (size_t i = 0; i < 55000; ++i)
	{
		const size_t len = static_cast<size_t>(rng.next() % 48ULL);
		buf.clear();
		for (size_t j = 0; j < len; ++j)
			buf.push_back(kAlphabet[rng.next() % alphaLen]);
		checkOne(buf, okParse, rejected);
		++total;
	}

	for (size_t i = 0; i < 500; ++i)
	{
		std::string nulStr("12.34", 5);
		nulStr.push_back('\0');
		nulStr.push_back(static_cast<char>('0' + (i % 10)));
		checkOne(nulStr, okParse, rejected);
		++total;
	}

	std::printf("udecimal_test_parser_fuzz: PASS total=%zu accepted=%zu rejected=%zu\n",
		total, okParse, rejected);
	return 0;
}
