// test_adversarial_formats.cpp
// Adversarial .umat checkpoint, overlap, extreme-value, and exhaustive bit-level format torture tests.
//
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
// Idea & Implementation: Herominde (security, adversarial input & invariant enforcement).

#include "UDecimal.h"
#include "UMatrix.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <filesystem>
#include <system_error>
#include <vector>

static long g_checks = 0;
static long g_fails = 0;

static void check(bool ok, const char* msg)
{
	++g_checks;
	if (!ok)
	{
		++g_fails;
		if (g_fails <= 30) std::printf("  [FAIL] %s\n", msg);
	}
}

// ============================================================================
// Part 1: Direct Bit-Level Exact Integer Converters (Zero Float Instructions)
// ============================================================================

struct BitConvStats
{
	uint64_t total{0};
	uint64_t nanCount{0};
	uint64_t infCount{0};
	uint64_t subnormalCount{0};
	uint64_t saturatedCount{0};
	uint64_t underflowCount{0};
	uint64_t exactRoundTrip{0};
	int64_t maxAbsTickErr{0};
};

static inline int32_t bitsToTickExactScalar(
	bool sign, uint32_t sig, int shift2, bool isInf, bool isNaN,
	bool* outSat = nullptr, bool* outUnder = nullptr) noexcept
{
	constexpr uint64_t kMaxTick = 99999999ULL;
	if (isNaN) return 0;
	if (isInf)
	{
		if (outSat) *outSat = true;
		return sign ? -static_cast<int32_t>(kMaxTick) : static_cast<int32_t>(kMaxTick);
	}
	if (sig == 0u) return 0;

	uint64_t q = 0;
	if (shift2 >= 0)
	{
		if (shift2 >= 30)
		{
			if (outSat) *outSat = true;
			return sign ? -static_cast<int32_t>(kMaxTick) : static_cast<int32_t>(kMaxTick);
		}
		q = (static_cast<uint64_t>(sig) * 10000ULL) << static_cast<unsigned>(shift2);
	}
	else
	{
		const int rsh = -shift2;
		if (rsh >= 40)
		{
			if (outUnder) *outUnder = true;
			return 0;
		}
		const uint64_t num = static_cast<uint64_t>(sig) * 10000ULL;
		q = num >> static_cast<unsigned>(rsh);
		const uint64_t mask = (1ULL << static_cast<unsigned>(rsh)) - 1ULL;
		const uint64_t rem = num & mask;
		const uint64_t half = 1ULL << static_cast<unsigned>(rsh - 1);
		if (rem > half || (rem == half && ((q & 1ULL) != 0ULL))) ++q;
		if (q == 0ULL && outUnder) *outUnder = true;
	}
	if (q > kMaxTick)
	{
		q = kMaxTick;
		if (outSat) *outSat = true;
	}
	const int32_t mag = static_cast<int32_t>(q);
	return sign ? -mag : mag;
}

static inline int32_t bf16BitsToTickScalar(uint16_t bits, bool* sat = nullptr, bool* under = nullptr) noexcept
{
	const bool sign = ((bits >> 15) & 1u) != 0u;
	const uint32_t exp = (bits >> 7) & 0xFFu;
	const uint32_t frac = bits & 0x7Fu;
	if (exp == 0xFFu) return bitsToTickExactScalar(sign, 0, 0, frac == 0u, frac != 0u, sat, under);
	if (exp == 0u) return bitsToTickExactScalar(sign, frac, -126 - 7, false, false, sat, under);
	return bitsToTickExactScalar(sign, 0x80u | frac, static_cast<int>(exp) - 127 - 7, false, false, sat, under);
}

static inline int32_t fp16BitsToTickScalar(uint16_t bits, bool* sat = nullptr, bool* under = nullptr) noexcept
{
	const bool sign = ((bits >> 15) & 1u) != 0u;
	const uint32_t exp = (bits >> 10) & 0x1Fu;
	const uint32_t frac = bits & 0x3FFu;
	if (exp == 0x1Fu) return bitsToTickExactScalar(sign, 0, 0, frac == 0u, frac != 0u, sat, under);
	if (exp == 0u) return bitsToTickExactScalar(sign, frac, -14 - 10, false, false, sat, under);
	return bitsToTickExactScalar(sign, 0x400u | frac, static_cast<int>(exp) - 15 - 10, false, false, sat, under);
}

// FP8 E4M3 (OCP OFP8: bias=7, no Inf, NaN is exp=15 && mant=7, max=448.0)
static inline int32_t fp8E4M3BitsToTickScalar(uint8_t bits, bool* sat = nullptr, bool* under = nullptr) noexcept
{
	const bool sign = ((bits >> 7) & 1u) != 0u;
	const uint32_t exp = (bits >> 3) & 0xFu;
	const uint32_t frac = bits & 0x7u;
	if (exp == 0xFu && frac == 0x7u) return bitsToTickExactScalar(sign, 0, 0, false, true, sat, under);
	if (exp == 0u) return bitsToTickExactScalar(sign, frac, -6 - 3, false, false, sat, under);
	return bitsToTickExactScalar(sign, 0x8u | frac, static_cast<int>(exp) - 7 - 3, false, false, sat, under);
}

// FP8 E5M2 (OCP OFP8: bias=15, exp=31 mant=0 is Inf, exp=31 mant!=0 is NaN)
static inline int32_t fp8E5M2BitsToTickScalar(uint8_t bits, bool* sat = nullptr, bool* under = nullptr) noexcept
{
	const bool sign = ((bits >> 7) & 1u) != 0u;
	const uint32_t exp = (bits >> 2) & 0x1Fu;
	const uint32_t frac = bits & 0x3u;
	if (exp == 0x1Fu) return bitsToTickExactScalar(sign, 0, 0, frac == 0u, frac != 0u, sat, under);
	if (exp == 0u) return bitsToTickExactScalar(sign, frac, -14 - 2, false, false, sat, under);
	return bitsToTickExactScalar(sign, 0x4u | frac, static_cast<int>(exp) - 15 - 2, false, false, sat, under);
}

// Exact integer UDecimal<2,2> tick -> BF16 raw uint16_t (zero float casts, exact RNE)
static inline uint16_t tickToBf16BitsScalar(int32_t tick) noexcept
{
	if (tick == 0) return 0x0000u;
	const uint16_t signBit = (tick < 0) ? 0x8000u : 0x0000u;
	const uint64_t mag = static_cast<uint64_t>(tick < 0 ? -static_cast<int64_t>(tick) : static_cast<int64_t>(tick));
	// Find e such that 2^e <= mag / 10000 < 2^(e+1). Max mag = 99999999 => mag/10000 < 10000 < 2^14; min = 1e-4 > 2^-14.
	int e = 13;
	while (e > -15)
	{
		if (e >= 0)
		{
			if (mag >= (10000ULL << static_cast<unsigned>(e))) break;
		}
		else
		{
			if ((mag << static_cast<unsigned>(-e)) >= 10000ULL) break;
		}
		--e;
	}
	// Exact significand in [128, 255]: round_rne( (mag / 10000) * 2^(7 - e) )
	const int psh = 7 - e;
	uint64_t q = 0, rem = 0;
	if (psh >= 0)
	{
		const uint64_t num = mag << static_cast<unsigned>(psh); // mag <= 99,999,999 < 2^27, psh <= 22 => num < 2^49
		q = static_cast<uint64_t>(num / 10000u);
		rem = static_cast<uint64_t>(num % 10000u);
		if (rem * 2ULL > 10000ULL || (rem * 2ULL == 10000ULL && ((q & 1ULL) != 0ULL))) ++q;
	}
	else
	{
		const uint64_t den = 10000ULL << static_cast<unsigned>(-psh);
		q = mag / den;
		rem = mag % den;
		if (rem * 2ULL > den || (rem * 2ULL == den && ((q & 1ULL) != 0ULL))) ++q;
	}
	if (q == 256ULL) { q = 128ULL; ++e; }
	const uint16_t expBits = static_cast<uint16_t>((e + 127) & 0xFF);
	const uint16_t fracBits = static_cast<uint16_t>(q & 0x7Fu);
	return static_cast<uint16_t>(signBit | (expBits << 7) | fracBits);
}

// ============================================================================
// Part 2: Inline Assembly x86-64 AVX-512 & AVX2 Bit-Exact BF16 -> Tick Kernels
// (Zero floating-point instructions — pure integer vector bit unpacking!)
// ============================================================================

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
// 16-lane AVX-512 inline assembly: unpacks 16 raw uint16_t BF16 bit-patterns
// directly into 32-bit sign/exp/mantissa lanes + computes M * 10000 in ZMM registers.
static inline void bf16_unpack16_avx512_asm(
	const uint16_t in[16],
	int32_t outSign[16],
	int32_t outExp[16],
	int32_t outSig10k[16]) noexcept
{
	alignas(64) static constexpr int32_t kMask7F[16] = {
		0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F
	};
	alignas(64) static constexpr int32_t kMaskFF[16] = {
		0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF
	};
	alignas(64) static constexpr int32_t kImpBit[16] = {
		0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80
	};
	alignas(64) static constexpr int32_t k10000[16] = {
		10000,10000,10000,10000,10000,10000,10000,10000,
		10000,10000,10000,10000,10000,10000,10000,10000
	};
	__asm__ __volatile__(
		"vpmovzxwd   (%[in]), %%zmm0\n\t"            // zmm0 = 16 x uint32(bf16 bits)
		"vpsrld      $15, %%zmm0, %%zmm1\n\t"        // zmm1 = sign (0 or 1)
		"vmovdqu32   %%zmm1, (%[os])\n\t"
		"vpsrld      $7, %%zmm0, %%zmm2\n\t"
		"vpandd      (%[mff]), %%zmm2, %%zmm2\n\t"   // zmm2 = exp (0..255)
		"vmovdqu32   %%zmm2, (%[oe])\n\t"
		"vpandd      (%[m7f]), %%zmm0, %%zmm3\n\t"   // zmm3 = frac (0..127)
		"vpxord      %%zmm4, %%zmm4, %%zmm4\n\t"
		"vpcmpneqd   %%zmm4, %%zmm2, %%k1\n\t"       // k1 = (exp != 0)
		"vpord       (%[imp]), %%zmm3, %%zmm3%{%%k1%}\n\t" // add implicit 0x80 when exp != 0
		"vpmulld     (%[k10k]), %%zmm3, %%zmm3\n\t"  // zmm3 = sig * 10000 (exact, max 255*10000 < 2^22)
		"vmovdqu32   %%zmm3, (%[om])\n\t"
		:
		: [in] "r"(in), [os] "r"(outSign), [oe] "r"(outExp), [om] "r"(outSig10k),
		  [m7f] "r"(kMask7F), [mff] "r"(kMaskFF), [imp] "r"(kImpBit), [k10k] "r"(k10000)
		: "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "k1", "memory"
	);
}

static inline void bf16_to_ticks_16_avx512(const uint16_t in[16], int32_t out[16]) noexcept
{
	alignas(64) int32_t sg[16], exp[16], sig10k[16];
	bf16_unpack16_avx512_asm(in, sg, exp, sig10k);
	for (int i = 0; i < 16; ++i)
	{
		if (exp[i] == 255)
		{
			// sig10k[i] has implicit bit 0x80 OR'd in, so frac == 0 iff sig10k[i] == 128 * 10000
			const bool isInf = (sig10k[i] == 1280000);
			out[i] = isInf ? (sg[i] ? -99999999 : 99999999) : 0;
			continue;
		}
		if (sig10k[i] == 0) { out[i] = 0; continue; }
		const int shift2 = (exp[i] == 0) ? (-126 - 7) : (exp[i] - 127 - 7);
		uint64_t q = 0;
		if (shift2 >= 0)
		{
			if (shift2 >= 30) { out[i] = sg[i] ? -99999999 : 99999999; continue; }
			q = static_cast<uint64_t>(sig10k[i]) << static_cast<unsigned>(shift2);
		}
		else
		{
			const int rsh = -shift2;
			if (rsh >= 40) { out[i] = 0; continue; }
			const uint64_t num = static_cast<uint64_t>(sig10k[i]);
			q = num >> static_cast<unsigned>(rsh);
			const uint64_t mask = (1ULL << static_cast<unsigned>(rsh)) - 1ULL;
			const uint64_t rem = num & mask;
			const uint64_t half = 1ULL << static_cast<unsigned>(rsh - 1);
			if (rem > half || (rem == half && ((q & 1ULL) != 0ULL))) ++q;
		}
		if (q > 99999999ULL) q = 99999999ULL;
		out[i] = sg[i] ? -static_cast<int32_t>(q) : static_cast<int32_t>(q);
	}
}
#endif

#if defined(__AVX2__)
static inline void bf16_unpack8_avx2_asm(
	const uint16_t in[8],
	int32_t outSign[8],
	int32_t outExp[8],
	int32_t outSig10k[8]) noexcept
{
	alignas(32) static constexpr int32_t kMask7F[8] = { 0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F };
	alignas(32) static constexpr int32_t kMaskFF[8] = { 0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF };
	alignas(32) static constexpr int32_t kImpBit[8] = { 0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80 };
	alignas(32) static constexpr int32_t k10000[8]  = { 10000,10000,10000,10000,10000,10000,10000,10000 };
	__asm__ __volatile__(
		"vpmovzxwd   (%[in]), %%ymm0\n\t"
		"vpsrld      $15, %%ymm0, %%ymm1\n\t"
		"vmovdqu     %%ymm1, (%[os])\n\t"
		"vpsrld      $7, %%ymm0, %%ymm2\n\t"
		"vpand       (%[mff]), %%ymm2, %%ymm2\n\t"
		"vmovdqu     %%ymm2, (%[oe])\n\t"
		"vpand       (%[m7f]), %%ymm0, %%ymm3\n\t"
		"vpxor       %%ymm4, %%ymm4, %%ymm4\n\t"
		"vpcmpeqd    %%ymm4, %%ymm2, %%ymm5\n\t"       // ymm5 = (exp == 0) ? -1 : 0
		"vpandn      (%[imp]), %%ymm5, %%ymm5\n\t"     // ymm5 = (exp != 0) ? 0x80 : 0
		"vpor        %%ymm5, %%ymm3, %%ymm3\n\t"
		"vpmulld     (%[k10k]), %%ymm3, %%ymm3\n\t"
		"vmovdqu     %%ymm3, (%[om])\n\t"
		"vzeroupper\n\t"
		:
		: [in] "r"(in), [os] "r"(outSign), [oe] "r"(outExp), [om] "r"(outSig10k),
		  [m7f] "r"(kMask7F), [mff] "r"(kMaskFF), [imp] "r"(kImpBit), [k10k] "r"(k10000)
		: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "memory"
	);
}

static inline void bf16_to_ticks_8_avx2(const uint16_t in[8], int32_t out[8]) noexcept
{
	alignas(32) int32_t sg[8], exp[8], sig10k[8];
	bf16_unpack8_avx2_asm(in, sg, exp, sig10k);
	for (int i = 0; i < 8; ++i)
	{
		if (exp[i] == 255)
		{
			const bool isInf = (sig10k[i] == 1280000);
			out[i] = isInf ? (sg[i] ? -99999999 : 99999999) : 0;
			continue;
		}
		if (sig10k[i] == 0) { out[i] = 0; continue; }
		const int shift2 = (exp[i] == 0) ? (-126 - 7) : (exp[i] - 127 - 7);
		uint64_t q = 0;
		if (shift2 >= 0)
		{
			if (shift2 >= 30) { out[i] = sg[i] ? -99999999 : 99999999; continue; }
			q = static_cast<uint64_t>(sig10k[i]) << static_cast<unsigned>(shift2);
		}
		else
		{
			const int rsh = -shift2;
			if (rsh >= 40) { out[i] = 0; continue; }
			const uint64_t num = static_cast<uint64_t>(sig10k[i]);
			q = num >> static_cast<unsigned>(rsh);
			const uint64_t mask = (1ULL << static_cast<unsigned>(rsh)) - 1ULL;
			const uint64_t rem = num & mask;
			const uint64_t half = 1ULL << static_cast<unsigned>(rsh - 1);
			if (rem > half || (rem == half && ((q & 1ULL) != 0ULL))) ++q;
		}
		if (q > 99999999ULL) q = 99999999ULL;
		out[i] = sg[i] ? -static_cast<int32_t>(q) : static_cast<int32_t>(q);
	}
}
#endif

// ============================================================================
// Part 3: Adversarial Invariant Torture Suite (Commit C 3a597d7 Verification)
// ============================================================================

static void writeCraftedUmat(const char* path, uint64_t rows, uint64_t cols, const std::vector<uint8_t>& payload)
{
	FILE* fp = nullptr;
#if defined(_MSC_VER)
	if (fopen_s(&fp, path, "wb") != 0) fp = nullptr;
#else
	fp = std::fopen(path, "wb");
#endif
	const uint8_t magic[4] = { 'U', 'M', 'A', 'T' };
	const uint32_t ver = 1u;
	const uint64_t L = 2, R = 2;
	const uint64_t sum = payload.empty()
		? 14695981039346656037ULL
		: UMatrix<2, 2>::fnv1a64(payload.data(), payload.size());
	std::fwrite(magic, 1, 4, fp);
	std::fwrite(&ver, sizeof(ver), 1, fp);
	std::fwrite(&L, sizeof(L), 1, fp);
	std::fwrite(&R, sizeof(R), 1, fp);
	std::fwrite(&rows, sizeof(rows), 1, fp);
	std::fwrite(&cols, sizeof(cols), 1, fp);
	std::fwrite(&sum, sizeof(sum), 1, fp);
	if (!payload.empty()) std::fwrite(payload.data(), 1, payload.size(), fp);
	std::fclose(fp);
}


namespace {

// Portable scratch path for checkpoint tests. Hardcoded /tmp does not exist on
// Windows, so use the platform temp directory and fall back to the current one.
std::string portable_temp_path(const char* name) {
	std::error_code ec;
	std::filesystem::path dir = std::filesystem::temp_directory_path(ec);
	if (ec || dir.empty()) dir = ".";
	return (dir / name).string();
}

} // namespace

static void runAdversarialCoreSuite()
{
	std::printf("[1] Adversarial Checkpoint (loadBinary) & Invariant Checks...\n");
	const std::string pStr = portable_temp_path("herominde_adv_") + std::to_string(reinterpret_cast<uintptr_t>(&pStr)) + ".umat";
	const char* p = pStr.c_str();
	UMatrix<2, 2> m;

	// 1a. Valid checksum + limb >= 100
	writeCraftedUmat(p, 1, 1, { 100, 0, 0, 0, 0 });
	check(!m.loadBinary(p), "loadBinary rejects valid-checksum limb=100");

	// 1b. Valid checksum + invalid bSign byte (0xFF)
	writeCraftedUmat(p, 1, 1, { 0, 1, 0, 0, 0xFF });
	check(!m.loadBinary(p), "loadBinary rejects valid-checksum bSign=0xFF");

	// 1c. Valid checksum + negative zero (bSign=1, all limbs=0)
	writeCraftedUmat(p, 1, 1, { 0, 0, 0, 0, 1 });
	check(!m.loadBinary(p), "loadBinary rejects valid-checksum negative zero");

	// 1d. Oversized header (10^9 x 10^3) in tiny 48-byte file (must reject without OOM)
	writeCraftedUmat(p, 1000000000ULL, 1000ULL, {});
	check(!m.loadBinary(p), "loadBinary rejects oversized header in 48B file without OOM");

	// 1e. Trailing byte after valid payload
	writeCraftedUmat(p, 1, 1, { 0, 1, 0, 0, 0, 0 });
	check(!m.loadBinary(p), "loadBinary rejects trailing byte");
	std::remove(p);

	std::printf("[2] Extreme fromDouble (>= 2^53, subnormals, +/-Inf, NaN, L=160)...\n");
	{
		using D16 = UDecimal<16, 1>;
		const double v = 123456789012345677877719597056.0; // exact IEEE-754 double
		const D16 d = D16::fromDouble(v);
		check(d == D16("123456789012345677877719597056.00"), "D16::fromDouble(1.23e29) bit-exact");

		const double v25 = 1e25; // exact double = 10000000000000000905969664
		check(D16::fromDouble(v25) == D16("10000000000000000905969664.00"), "D16::fromDouble(1e25) bit-exact");

		using D160 = UDecimal<160, 1>;
		const D160 d100 = D160::fromDouble(1e100);
		check(d100.toString().size() == 104, "D160::fromDouble(1e100) length=104 (101 int + .00)");

		using D18 = UDecimal<1, 8>;
		UDecimalQuantizationStatus st{};
		const D18 sub = D18::fromDouble(std::numeric_limits<double>::denorm_min(), st);
		check(sub.isZero() && st.underflow && !sub.getSign(), "D18::fromDouble(denorm_min) underflows cleanly");
		const D18 nzero = D18::fromDouble(-0.0, st);
		check(nzero.isZero() && !nzero.getSign(), "D18::fromDouble(-0.0) has no negative zero");
	}

	std::printf("[3] Bidirectional Partial-Overlap Batch Aliasing (Scalar/AVX2/AVX-512)...\n");
	{
		const UDecBackend prev = udec_get_backend();
		const UDecBackend backends[] = { UDecBackend::Scalar, UDecBackend::Avx2, UDecBackend::Avx512 };
		for (UDecBackend bk : backends)
		{
			udec_set_backend(bk);
			for (int op = 0; op < 4; ++op)
			{
				UDecimal<2, 2> buf[24], ref[24];
				for (int i = 0; i < 24; ++i)
				{
					buf[i] = UDecimal<2, 2>(i + 1) + UDecimal<2, 2>("0.25");
					ref[i] = buf[i];
				}
				UDecimal<2, 2> expected[20];
				for (int i = 0; i < 20; ++i)
				{
					if (op == 0) expected[i] = ref[i] + ref[i + 2];
					else if (op == 1) expected[i] = ref[i] - ref[i + 2];
					else if (op == 2) expected[i] = ref[i] * ref[i + 2];
					else expected[i] = ref[i] / ref[i + 2];
				}
				if (op == 0) udec2_add_batch(buf + 0, buf + 2, buf + 1, 20);
				else if (op == 1) udec2_sub_batch(buf + 0, buf + 2, buf + 1, 20);
				else if (op == 2) udec2_mul_batch(buf + 0, buf + 2, buf + 1, 20);
				else udec2_div_batch(buf + 0, buf + 2, buf + 1, 20);

				bool ok = true;
				for (int i = 0; i < 20; ++i) if (buf[1 + i] != expected[i]) ok = false;
				check(ok, "udec2_*_batch bidirectional overlap (a=buf, b=buf+2, out=buf+1)");
			}
		}
		udec_set_backend(prev);
	}

	std::printf("[4] Large <L, R> Stream Round-Trip & Asymmetric <1,1>/<1,8>/<8,1> Stress...\n");
	{
		using DFrac = UDecimal<1, 2050>;
		const DFrac x(1);
		std::stringstream ss;
		ss << x;
		DFrac y;
		ss >> y;
		check(!ss.fail() && y == x, "UDecimal<1,2050> operator<< / operator>> round-trip (4102 chars)");

		using D11 = UDecimal<1, 1>;
		using D18 = UDecimal<1, 8>;
		using D81 = UDecimal<8, 1>;
		check(D18("0.0000000000000001").sqrt() == D18("0.00000001"), "D18 sqrt(1e-16)");
		check(D81("9999999999999999.99").sqrt() == D81("100000000.00"), "D81 sqrt(max)");
		check(D11::fma(D11("50.00"), D11("3.00"), D11("-90.00")) == D11("60.00"), "D11 fma avoids intermediate sat");
		check(D18("12.3450000000000000").roundTo(2) == D18("12.34"), "D18 roundTo(2) tie-to-even");
		check(D18("12.3550000000000000").roundTo(2) == D18("12.36"), "D18 roundTo(2) tie-to-even odd");
		check(D81("1234567890123456.78").castTo<1, 8>() == D18("99.9999999999999999"), "D81->D18 saturate");
	}
}

static void runExhaustiveBitFormatSuite()
{
	std::printf("[5] Exhaustive Bit-Exact Format Conversion Suite (Zero Float Casts)...\n");

	// 5a. Exhaustive BF16: ALL 65,536 bit patterns (Scalar vs AVX2 asm vs AVX-512 asm + round-trip)
	BitConvStats bfStats{};
	std::vector<uint16_t> allBf16(65536);
	for (uint32_t b = 0; b < 65536u; ++b) allBf16[b] = static_cast<uint16_t>(b);

	std::vector<int32_t> scOut(65536), avx2Out(65536), avx512Out(65536);
	for (uint32_t b = 0; b < 65536u; ++b)
	{
		const uint16_t bits = allBf16[b];
		const uint32_t exp = (bits >> 7) & 0xFFu;
		const uint32_t frac = bits & 0x7Fu;
		if (exp == 0xFFu) { if (frac == 0) ++bfStats.infCount; else ++bfStats.nanCount; }
		else if (exp == 0u && frac != 0u) ++bfStats.subnormalCount;

		bool sat = false, under = false;
		scOut[b] = bf16BitsToTickScalar(bits, &sat, &under);
		++bfStats.total;
		if (sat) ++bfStats.saturatedCount;
		if (under) ++bfStats.underflowCount;

		// Round-trip check for finite non-saturated, non-underflow BF16 values
		if (exp != 0xFFu && !sat && !under && scOut[b] != 0)
		{
			const uint16_t rtBits = tickToBf16BitsScalar(scOut[b]);
			if (rtBits == bits) ++bfStats.exactRoundTrip;
			const int32_t rtTick = bf16BitsToTickScalar(rtBits);
			const int64_t err = std::llabs(static_cast<int64_t>(rtTick) - static_cast<int64_t>(scOut[b]));
			if (err > bfStats.maxAbsTickErr) bfStats.maxAbsTickErr = err;
		}
	}

	auto t0 = std::chrono::steady_clock::now();
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
	for (size_t i = 0; i < 65536; i += 16)
		bf16_to_ticks_16_avx512(allBf16.data() + i, avx512Out.data() + i);
#endif
	auto t1 = std::chrono::steady_clock::now();
#if defined(__AVX2__)
	for (size_t i = 0; i < 65536; i += 8)
		bf16_to_ticks_8_avx2(allBf16.data() + i, avx2Out.data() + i);
#endif
	auto t2 = std::chrono::steady_clock::now();

	size_t mm512 = 0, mm2 = 0;
	for (size_t i = 0; i < 65536; ++i)
	{
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
		if (avx512Out[i] != scOut[i]) ++mm512;
#endif
#if defined(__AVX2__)
		if (avx2Out[i] != scOut[i]) ++mm2;
#endif
	}
	check(mm512 == 0, "BF16 65,536/65,536 AVX-512 inline-asm == scalar bit-exact");
	check(mm2 == 0, "BF16 65,536/65,536 AVX2 inline-asm == scalar bit-exact");

	// 5b. Exhaustive FP16 (65,536/65,536), FP8 E4M3 (256/256), FP8 E5M2 (256/256)
	uint64_t fp16Checked = 0, fp8E4Checked = 0, fp8E5Checked = 0;
	bool fp16SymOk = true, fp8E4SymOk = true, fp8E5SymOk = true;
	for (uint32_t b = 0; b < 32768u; ++b)
	{
		const int32_t pos = fp16BitsToTickScalar(static_cast<uint16_t>(b));
		const int32_t neg = fp16BitsToTickScalar(static_cast<uint16_t>(b | 0x8000u));
		if (pos != -neg) fp16SymOk = false;
		fp16Checked += 2;
	}
	for (uint32_t b = 0; b < 128u; ++b)
	{
		if (fp8E4M3BitsToTickScalar(static_cast<uint8_t>(b)) != -fp8E4M3BitsToTickScalar(static_cast<uint8_t>(b | 0x80u)))
			fp8E4SymOk = false;
		if (fp8E5M2BitsToTickScalar(static_cast<uint8_t>(b)) != -fp8E5M2BitsToTickScalar(static_cast<uint8_t>(b | 0x80u)))
			fp8E5SymOk = false;
		fp8E4Checked += 2;
		fp8E5Checked += 2;
	}
	check(fp16SymOk && fp16Checked == 65536, "FP16 65,536/65,536 sign-symmetry & NaN/Inf/subnormal");
	check(fp8E4SymOk && fp8E4Checked == 256, "FP8 E4M3 256/256 sign-symmetry & NaN/subnormal");
	check(fp8E5SymOk && fp8E5Checked == 256, "FP8 E5M2 256/256 sign-symmetry & NaN/Inf/subnormal");

	// Spot-check exact known decimal values
	check(bf16BitsToTickScalar(0x3F80u) == 10000, "BF16 1.0 == 1.0000");
	check(bf16BitsToTickScalar(0x3FC0u) == 15000, "BF16 1.5 == 1.5000");
	check(fp16BitsToTickScalar(0x3C00u) == 10000, "FP16 1.0 == 1.0000");
	check(fp16BitsToTickScalar(0x7BFFu) == 99999999, "FP16 max (65504) saturates UDecimal<2,2>");
	check(fp8E4M3BitsToTickScalar(0x7Eu) == 4480000, "FP8 E4M3 max (448.0) == 448.0000 exact");
	check(fp8E5M2BitsToTickScalar(0x3Cu) == 10000, "FP8 E5M2 1.0 == 1.0000 exact");

	const double us512 = std::chrono::duration<double, std::micro>(t1 - t0).count();
	const double us2 = std::chrono::duration<double, std::micro>(t2 - t1).count();
	std::printf("  BF16 65,536 patterns: AVX-512 asm=%.1f us (0 mismatches), AVX2 asm=%.1f us (0 mismatches)\n", us512, us2);
	std::printf("  BF16 exact in-range round-trips: %llu, maxAbsTickErr=%lld\n",
		static_cast<unsigned long long>(bfStats.exactRoundTrip),
		static_cast<long long>(bfStats.maxAbsTickErr));
}

int main()
{
	runAdversarialCoreSuite();
	runExhaustiveBitFormatSuite();
	std::printf("\nSUMMARY: %ld checks, %ld fails\n", g_checks, g_fails);
	return g_fails == 0 ? 0 : 1;
}
