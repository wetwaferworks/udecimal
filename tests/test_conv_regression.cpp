// test_conv_regression.cpp
// Permanent regression & qualification suite for UDecimalConv.h, UDecimalConv_cuda.cuh, UDecimal_cuda.cuh, and UDecimal.h.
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
// Credits: Gizmo (6 BF16 fixtures & 5 pre-release gates), Keyes (fixtures & backend), Master Chief, Seven, Kelly, Cortana.

#include "UDecimal.h"
#include "UDecimalConv.h"
#include "UDecimalConv_cuda.cuh"
#include "UDecimal_cuda.cuh"
#include "UMatrix.h"

#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <random>
#include <string>
#include <filesystem>
#include <system_error>
#include <utility>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif


namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
	++g_checks;
	if (!cond) {
		std::printf("FAIL: %s\n", msg);
		++g_fails;
	}
}

uint64_t splitmix64(uint64_t& state) noexcept {
	uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
	z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
	return z ^ (z >> 31);
}

// Convert IEEE-754 BF16 bit pattern (normal/subnormal finite) to exact UDecimalExact rational.
UDecimalExact bf16_to_exact_rational(uint16_t bits) {
	const bool neg = ((bits >> 15) & 1u) != 0u;
	const uint32_t expField = (bits >> 7) & 0xFFu;
	const uint32_t mant = bits & 0x7Fu;
	if (expField == 0u && mant == 0u) return UDecimalExact();
	const int64_t sig = (expField == 0u) ? static_cast<int64_t>(mant) : static_cast<int64_t>(128u | mant);
	const int exp2 = (expField == 0u) ? (1 - 127 - 7) : (static_cast<int>(expField) - 127 - 7);
	UDecimalExact num = UDecimalExact::fromDecimal(std::to_string(sig));
	UDecimalExact p2 = UDecimalExact::fromDecimal("1");
	const int steps = (exp2 >= 0) ? exp2 : -exp2;
	for (int i = 0; i < steps; ++i) p2 = p2 + p2;
	UDecimalExact val = (exp2 >= 0) ? (num * p2) : (num / p2);
	return neg ? -val : val;
}

// Independent UDecimalExact rational oracle for BF16 RNE rounding of a decimal string.
// Compares |x - lo| vs |hi - x| using lossless rational arithmetic (zero float casts).
uint16_t bf16_oracle_from_decimal(const char* decStr, uint16_t candidate) {
	const UDecimalExact x = UDecimalExact::fromDecimal(decStr);
	const uint16_t sign = static_cast<uint16_t>(candidate & 0x8000u);
	const uint16_t mag = static_cast<uint16_t>(candidate & 0x7FFFu);
	const UDecimalExact xAbs = (x < UDecimalExact()) ? -x : x;
	const UDecimalExact cVal = bf16_to_exact_rational(mag);
	if (xAbs == cVal) return candidate;

	uint16_t lo = mag;
	uint16_t hi = mag;
	if (cVal < xAbs) {
		lo = mag;
		hi = static_cast<uint16_t>(mag + 1u);
	} else {
		lo = (mag > 0u) ? static_cast<uint16_t>(mag - 1u) : 0u;
		hi = mag;
	}
	const UDecimalExact vLo = bf16_to_exact_rational(lo);
	const UDecimalExact vHi = bf16_to_exact_rational(hi);
	const UDecimalExact dLo = xAbs - vLo;
	const UDecimalExact dHi = vHi - xAbs;
	if (dLo < dHi) return static_cast<uint16_t>(sign | lo);
	if (dHi < dLo) return static_cast<uint16_t>(sign | hi);
	return static_cast<uint16_t>(sign | ((lo & 1u) == 0u ? lo : hi));
}

// Test 1: All 6 categorized BF16 regression fixtures + independent UDecimalExact oracle
void test_bf16_6_fixtures() {
	struct Fixture {
		const char* dec;
		uint16_t exactBf16;
		const char* category;
	};
	static constexpr Fixture kFixtures[6] = {
		// Class A: 3 TRUE FP32 -> BF16 double-rounding cases (even exact strtof lands on 0x...8000 midpoint)
		{"-6864.0002", 0xC5D7u, "true-fp32-bf16-double-rounding"},
		{"3848.0001",  0x4571u, "true-fp32-bf16-double-rounding"},
		{"7215.9999",  0x45E1u, "true-fp32-bf16-double-rounding"},
		// Class B: 2 int32 -> FP32 24-bit mantissa truncation cases (|ticks| > 2^24)
		{"1995.9999",  0x44F9u, "int32-to-fp32-24bit-truncation"},
		{"-3927.9998", 0xC575u, "int32-to-fp32-24bit-truncation"},
		// Class C: 1 inexact reciprocal (* 0.0001f) drift case
		{"-6672.0003", 0xC5D1u, "inexact-reciprocal-mul-0.0001f"},
	};

	const UDecBackend prev = udec_get_backend();
	for (const auto& fx : kFixtures) {
		const UDecimal<2, 2> d2(fx.dec);
		const UDecimal<4, 4> d4(fx.dec);
		// Gate 1: Independent UDecimalExact rational oracle agrees with expected fixture hex
		const uint16_t oracle = bf16_oracle_from_decimal(fx.dec, fx.exactBf16);
		check(oracle == fx.exactBf16, "BF16 fixture matches UDecimalExact rational oracle");
		// Also test neighbor candidates cannot beat exactBf16
		check(bf16_oracle_from_decimal(fx.dec, static_cast<uint16_t>(fx.exactBf16 ^ 1u)) == fx.exactBf16,
		      "BF16 oracle rejects +/-1 ULP neighbor");

		// Gate 2: Direct pure-integer scalar, generic bitconv, and CUDA direct FP64->BF16 match
		check(udec_conv::udec2_to_bf16_bits_scalar(d2) == fx.exactBf16, "scalar udec2_to_bf16 matches fixture");
		check(udec_bitconv::toBF16Bits(d2) == fx.exactBf16, "generic bitconv<2,2> matches fixture");
		check(udec_bitconv::toBF16Bits(d4) == fx.exactBf16, "generic bitconv<4,4> matches fixture");
		const uint64_t f64 = udec_conv::udec2_to_fp64_bits_scalar(d2);
		check(udec_conv_cuda::fp64_bits_to_bf16_bits_direct(f64) == fx.exactBf16, "CUDA direct FP64->BF16 matches fixture");

		// Also verify batch dispatch across Scalar, AVX2, AVX-512 (with padded 16-lane array)
		alignas(64) UDecimal<2, 2> in16[16];
		alignas(64) uint16_t out16[16];
		for (int k = 0; k < 16; ++k) in16[k] = d2;

		for (UDecBackend b : {UDecBackend::Scalar, UDecBackend::Avx2, UDecBackend::Avx512}) {
			udec_set_backend(b);
			udec_conv::udec2_to_bf16_bits_batch(in16, out16, 16);
			bool allOk = true;
			for (int k = 0; k < 16; ++k) if (out16[k] != fx.exactBf16) allOk = false;
			check(allOk, "BF16 batch backend matches fixture");
		}
		(void)fx.category;
	}
	udec_set_backend(prev);
}

// Test 2: fesetround rounding-mode independence across ALL 4 IEEE rounding modes
void test_fesetround_independence() {
	const int origMode = std::fegetround();
	const int modes[4] = {FE_TONEAREST, FE_TOWARDZERO, FE_UPWARD, FE_DOWNWARD};
	const UDecBackend prevBackend = udec_get_backend();

	constexpr size_t N = 256;
	std::vector<UDecimal<2, 2>> vals(N);
	// Include all 6 fixtures, midpoints, sub-unit ticks, max/min, zero
	const int32_t seedTicks[] = {
		0, 1, -1, 5000, -5000, 15000, -15000, 25000, -25000,
		-66720003, 19959999, -68640002, -39279998, 38480001, 72159999,
		99999999, -99999999, 10000, -10000, 1275000, -1275000, 75000, -75000
	};
	size_t idx = 0;
	for (int32_t t : seedTicks) vals[idx++] = udec_conv::detail::tick_to_udec2(t);
	uint64_t rng = 0x51A7F00DCAFE1234ULL;
	while (idx < N) {
		const int32_t t = static_cast<int32_t>(splitmix64(rng) % 199999999ULL) - 99999999;
		vals[idx++] = udec_conv::detail::tick_to_udec2(t);
	}

	// Reference outputs under FE_TONEAREST Scalar
	std::fesetround(FE_TONEAREST);
	udec_set_backend(UDecBackend::Scalar);
	std::vector<uint64_t> refF64(N), gotF64(N);
	std::vector<uint32_t> refF32(N), gotF32(N);
	std::vector<uint16_t> refBf16(N), gotBf16(N);
	std::vector<uint16_t> refFp16(N), gotFp16(N);
	std::vector<uint8_t>  refE4(N), gotE4(N), refE5(N), gotE5(N), refF4(N), gotF4(N);
	std::vector<int8_t>   refI8(N), gotI8(N), refI4(N), gotI4(N), refT(N), gotT(N);
	std::vector<uint64_t> refToDouble(N);

	udec_conv::udec2_to_fp64_bits_batch(vals.data(), refF64.data(), N);
	udec_conv::udec2_to_fp32_bits_batch(vals.data(), refF32.data(), N);
	udec_conv::udec2_to_bf16_bits_batch(vals.data(), refBf16.data(), N);
	udec_conv::udec2_to_fp16_bits_batch(vals.data(), refFp16.data(), N);
	udec_conv::udec2_to_fp8_e4m3_bits_batch(vals.data(), refE4.data(), N);
	udec_conv::udec2_to_fp8_e5m2_bits_batch(vals.data(), refE5.data(), N);
	udec_conv::udec2_to_fp4_e2m1_bits_batch(vals.data(), refF4.data(), N);
	udec_conv::udec2_to_int8_batch(vals.data(), refI8.data(), N);
	udec_conv::udec2_to_int4_batch(vals.data(), refI4.data(), N);
	udec_conv::udec2_to_ternary_batch(vals.data(), refT.data(), N);
	for (size_t i = 0; i < N; ++i) {
		const double dv = vals[i].toDouble();
		std::memcpy(&refToDouble[i], &dv, 8);
	}

	// Reference FP32 -> UDec2
	std::vector<UDecimal<2, 2>> refFromF32(N), gotFromF32(N);
	udec_conv::fp32_bits_to_udec2_batch(refF32.data(), refFromF32.data(), N);

	for (int m : modes) {
		std::fesetround(m);
		// Verify toDouble() is rounding-mode independent
		bool tdOk = true;
		for (size_t i = 0; i < N; ++i) {
			const double dv = vals[i].toDouble();
			uint64_t b = 0;
			std::memcpy(&b, &dv, 8);
			if (b != refToDouble[i]) tdOk = false;
		}
		check(tdOk, "toDouble() is fesetround-independent");

		for (UDecBackend b : {UDecBackend::Scalar, UDecBackend::Avx2, UDecBackend::Avx512}) {
			udec_set_backend(b);
			udec_conv::udec2_to_fp64_bits_batch(vals.data(), gotF64.data(), N);
			udec_conv::udec2_to_fp32_bits_batch(vals.data(), gotF32.data(), N);
			udec_conv::udec2_to_bf16_bits_batch(vals.data(), gotBf16.data(), N);
			udec_conv::udec2_to_fp16_bits_batch(vals.data(), gotFp16.data(), N);
			udec_conv::udec2_to_fp8_e4m3_bits_batch(vals.data(), gotE4.data(), N);
			udec_conv::udec2_to_fp8_e5m2_bits_batch(vals.data(), gotE5.data(), N);
			udec_conv::udec2_to_fp4_e2m1_bits_batch(vals.data(), gotF4.data(), N);
			udec_conv::udec2_to_int8_batch(vals.data(), gotI8.data(), N);
			udec_conv::udec2_to_int4_batch(vals.data(), gotI4.data(), N);
			udec_conv::udec2_to_ternary_batch(vals.data(), gotT.data(), N);
			udec_conv::fp32_bits_to_udec2_batch(refF32.data(), gotFromF32.data(), N);

			check(gotF64 == refF64, "FP64 fesetround-independent");
			check(gotF32 == refF32, "FP32 fesetround-independent");
			check(gotBf16 == refBf16, "BF16 fesetround-independent");
			check(gotFp16 == refFp16, "FP16 fesetround-independent");
			check(gotE4 == refE4, "FP8 E4M3 fesetround-independent");
			check(gotE5 == refE5, "FP8 E5M2 fesetround-independent");
			check(gotF4 == refF4, "FP4 E2M1 fesetround-independent");
			check(gotI8 == refI8, "INT8 fesetround-independent");
			check(gotI4 == refI4, "INT4 fesetround-independent");
			check(gotT == refT, "Ternary fesetround-independent");
			check(gotFromF32 == refFromF32, "FP32->UDec2 fesetround-independent");
		}
		// Verify caller's rounding mode was restored by MxcsrRneGuard!
		check(std::fegetround() == m, "fesetround mode preserved after AVX2/AVX-512 batch calls");
	}


	// Wide (L + R > 64) exact binary64 RNE & direct binary32 toFloat() checks across all 4 modes:
	//   - Exact binary64 tie (2^53 + 1) * 2^-54 = 0.500000000000000055511151231257827021181583404541015625
	//     -> 0x3fe0000000000000 (ties to even!)
	//   - DBL_MIN (2^-1022) in UDecimal<1, 200> -> 0x0010000000000000 (0 ULP)
	//   - DBL_TRUE_MIN (2^-1074) in UDecimal<1, 200> -> 0x0000000000000001 (0 ULP)
	//   - DBL_MAX in UDecimal<160, 1> -> 0x7fefffffffffffff (NOT +Inf)
	//   - UDecimal<40, 40>("1.1").toDouble() -> 0x3ff199999999999a in all 4 modes
	//   - Direct binary32 toFloat() on 1.000000059604644775390625000000001 -> 0x3f800001 (no double-rounding!)
	const UDecimal<40, 40> tie64("0.500000000000000055511151231257827021181583404541015625");
	const UDecimal<40, 40> onePointOne40("1.1");
	const UDecimal<1, 200> dblMinDec(
		"0."
		"00000000000000000000000000000000000000000000000000"
		"00000000000000000000000000000000000000000000000000"
		"00000000000000000000000000000000000000000000000000"
		"00000000000000000000000000000000000000000000000000"
		"00000000000000000000000000000000000000000000000000"
		"00000000000000000000000000000000000000000000000000"
		"00000002225073858507201383090232717332404064219215"
		"98046233183055332741688720443481391819585428315901");
	const UDecimal<1, 200> dblTrueMinDec(
		"0."
		"00000000000000000000000000000000000000000000000000"
		"00000000000000000000000000000000000000000000000000"
		"00000000000000000000000000000000000000000000000000"
		"00000000000000000000000000000000000000000000000000"
		"00000000000000000000000000000000000000000000000000"
		"00000000000000000000000000000000000000000000000000"
		"00000000000000000000000494065645841246544176568792"
		"86822137236505980261432476442558568250067550727020");
	const UDecimal<160, 1> dblMaxDec(
		"17976931348623157081452742373170435679807056752584"
		"49965989174768031572607800285387605895586327668781"
		"71540458953514382464234321326889464182768467546703"
		"53751698604991057655128207624549009038932894407586"
		"85084551339423045832369032229481658085593321233482"
		"74797826204144723168738177180919299881250404026184"
		"124858368.0");
	const UDecimal<1, 20> f32Tie("1.000000059604644775390625000000001");
	const UDecimal<2, 2> onePointOne2("1.1000");

	auto dBits = [](double v) noexcept -> uint64_t {
		uint64_t b = 0;
		std::memcpy(&b, &v, 8);
		return b;
	};
	auto fBits = [](float v) noexcept -> uint32_t {
		uint32_t b = 0;
		std::memcpy(&b, &v, 4);
		return b;
	};

	for (int m : modes) {
		std::fesetround(m);
		check(dBits(tie64.toDouble()) == 0x3fe0000000000000ULL,
		      "L+R>64 toDouble() exact tie (2^53+1)*2^-54 -> 0x3fe0000000000000");
		check(dBits(onePointOne40.toDouble()) == 0x3ff199999999999aULL,
		      "L+R>64 toDouble(1.1) fesetround-independent");
		check(dBits(dblMinDec.toDouble()) == 0x0010000000000000ULL,
		      "L+R>64 toDouble(DBL_MIN) 0-ULP");
		check(dBits(dblTrueMinDec.toDouble()) == 0x0000000000000001ULL,
		      "L+R>64 toDouble(DBL_TRUE_MIN) 0-ULP");
		check(dBits(dblMaxDec.toDouble()) == 0x7fefffffffffffffULL,
		      "L+R>64 toDouble(DBL_MAX) 0-ULP (not +Inf)");
		check(fBits(f32Tie.toFloat()) == 0x3f800001u,
		      "toFloat() direct RNE without FP64 double-rounding -> 0x3f800001");
		check(fBits(onePointOne2.toFloat()) == 0x3f8ccccdu,
		      "toFloat(1.1000) fesetround-independent");
		check(UDecimal<2, 2>::fromDouble(1.1) == onePointOne2,
		      "fromDouble(1.1) fesetround-independent");
		check(udec_bitconv::toBF16Bits(UDecimal<2, 2>("1995.9999")) == 0x44F9u,
		      "udec_bitconv::toBF16Bits fesetround-independent");
		check(udec_bitconv::toFP32Bits(onePointOne2) == 0x3f8ccccdu,
		      "udec_bitconv::toFP32Bits fesetround-independent");
	}

	std::fesetround(origMode);
	udec_set_backend(prevBackend);
}

// Test 3: 0-ULP toDouble() vs std::strtod across 20,000 UDecimal<4,4> + 2,000 UDecimal<4,8>
void test_to_double_zero_ulp() {
	std::mt19937_64 rng(0xC0FFEE42ULL);
	std::uniform_int_distribution<int64_t> dist(-99999999LL, 99999999LL);
	int drifts44 = 0;
	for (int i = 0; i < 20000; ++i) {
		const int64_t t = dist(rng);
		const std::string s = UDecimal<4, 4>::fromDouble(static_cast<double>(t) * 1e-4).toString();
		const UDecimal<4, 4> d(s);
		const double got = d.toDouble();
		const double ref = std::strtod(s.c_str(), nullptr);
		uint64_t gb = 0, rb = 0;
		std::memcpy(&gb, &got, 8);
		std::memcpy(&rb, &ref, 8);
		if (gb != rb) ++drifts44;
		if (udec_bitconv::toFP64Bits(d) != rb) ++drifts44;
	}
	check(drifts44 == 0, "toDouble() and toFP64Bits() achieve 0/20000 ULP drift vs strtod on UDecimal<4,4>");

	int drifts48 = 0;
	for (int i = 0; i < 2000; ++i) {
		const int64_t whole = static_cast<int64_t>(rng() % 99999999ULL) - 49999999LL;
		const uint64_t frac = rng() % 100000000ULL;
		std::string s = std::to_string(whole) + ".";
		std::string fs = std::to_string(frac);
		while (fs.size() < 8) fs = "0" + fs;
		s += fs;
		const UDecimal<4, 8> d(s);
		const double got = d.toDouble();
		const double ref = std::strtod(d.toString().c_str(), nullptr);
		uint64_t gb = 0, rb = 0;
		std::memcpy(&gb, &got, 8);
		std::memcpy(&rb, &ref, 8);
		if (gb != rb) ++drifts48;
	}
	check(drifts48 == 0, "toDouble() achieves 0/2000 ULP drift vs strtod on UDecimal<4,8>");
}

// Test 4: Generic UDecimal<L, R> bitconv across asymmetric & wide shapes
void test_generic_bitconv() {
	check(udec_bitconv::toFP8E4M3Bits(UDecimal<4, 4>("448.0")) == 0x7Eu, "FP8 E4M3 max finite 448.0 -> 0x7E");
	check(udec_bitconv::toFP8E4M3Bits(UDecimal<4, 4>("500.0")) == 0x7Eu, "FP8 E4M3 saturates 500.0 -> 0x7E");
	check(udec_bitconv::toFP8E4M3Bits(UDecimal<4, 4>("-500.0")) == 0xFEu, "FP8 E4M3 saturates -500.0 -> 0xFE");
	check(udec_bitconv::fromFP8E4M3Bits<4, 4>(0x7Fu).isZero(), "FP8 E4M3 NaN -> 0");
	check(udec_bitconv::fromFP8E5M2Bits<4, 4>(0x7Cu) == UDecimal<4, 4>("99999999.99999999"), "FP8 E5M2 +Inf saturates");
	check(udec_bitconv::toFP4E2M1Bits(UDecimal<1, 1>("6.0")) == 0x07u, "FP4 E2M1 6.0 -> 0x7");
	check(udec_bitconv::fromFP4E2M1Bits<1, 1>(0x0Du) == UDecimal<1, 1>("-3.0"), "FP4 E2M1 0xD -> -3.0");
	check(udec_bitconv::toInt8(UDecimal<1, 8>("-12.50000001")) == -13, "INT8 asymmetric <1,8> RNE");
	check(udec_bitconv::toInt8(UDecimal<8, 1>("999.0")) == 127, "INT8 asymmetric <8,1> clamp +127");
	check(udec_bitconv::toInt4(UDecimal<2, 2>("3.5")) == 4u, "INT4 tie-to-even 3.5 -> 4");
	check(udec_bitconv::toTernary(UDecimal<2, 2>("0.50")) == 1, "Ternary +0.50 -> +1");
	check(udec_bitconv::toTernary(UDecimal<2, 2>("-0.49")) == 0, "Ternary -0.49 -> 0");
	check(udec_bitconv::fromTernary<2, 2>(-1) == UDecimal<2, 2>("-1.00"), "fromTernary(-1)");

	// Exhaustive FP4/FP8 round-trip symmetry checks
	for (uint32_t b = 0; b < 16; ++b) {
		const uint8_t nib = static_cast<uint8_t>(b);
		const auto v = udec_bitconv::fromFP4E2M1Bits<2, 2>(nib);
		if (nib == 0x08u) {
			check(v.isZero(), "FP4 -0 canonicalizes to +0");
		} else {
			check(udec_bitconv::toFP4E2M1Bits(v) == nib, "FP4 E2M1 round-trip exact");
		}
	}

	// Exhaustive FP8 E4M3 (256), FP8 E5M2 (256), FP16 (65,536), BF16 (65,536) bitconv round-trip sweeps
	int e4Fails = 0;
	for (uint32_t b = 0; b < 256; ++b) {
		const uint8_t bits = static_cast<uint8_t>(b);
		if (bits == 0x7Fu || bits == 0xFFu) continue; // NaN
		const auto v = udec_bitconv::fromFP8E4M3Bits<4, 8>(bits);
		const uint8_t rt = udec_bitconv::toFP8E4M3Bits(v);
		if (bits == 0x80u) { if (rt != 0x00u) ++e4Fails; }
		else if (rt != bits) ++e4Fails;
	}
	check(e4Fails == 0, "udec_bitconv exhaustive FP8 E4M3 (256) round-trip exact");

	int e5Fails = 0;
	for (uint32_t b = 0; b < 256; ++b) {
		const uint8_t bits = static_cast<uint8_t>(b);
		if ((bits & 0x7Cu) == 0x7Cu) continue; // Inf/NaN
		const auto v = udec_bitconv::fromFP8E5M2Bits<6, 12>(bits);
		const uint8_t rt = udec_bitconv::toFP8E5M2Bits(v);
		if (bits == 0x80u) { if (rt != 0x00u) ++e5Fails; }
		else if (rt != bits) ++e5Fails;
	}
	check(e5Fails == 0, "udec_bitconv exhaustive FP8 E5M2 (256) round-trip exact");

	int fp16Fails = 0;
	for (uint32_t b = 0; b < 65536; ++b) {
		const uint16_t bits = static_cast<uint16_t>(b);
		if ((bits & 0x7C00u) == 0x7C00u) continue; // Inf/NaN
		const auto v = udec_bitconv::fromFP16Bits<4, 14>(bits);
		const uint16_t rt = udec_bitconv::toFP16Bits(v);
		if (bits == 0x8000u) { if (rt != 0x0000u) ++fp16Fails; }
		else if (rt != bits) ++fp16Fails;
	}
	check(fp16Fails == 0, "udec_bitconv exhaustive FP16 (65,536) round-trip exact");

	int bf16Fails = 0;
	for (uint32_t b = 0; b < 65536; ++b) {
		const uint16_t bits = static_cast<uint16_t>(b);
		if ((bits & 0x7F80u) == 0x7F80u) continue; // Inf/NaN
		const auto v = udec_bitconv::fromBF16Bits<22, 42>(bits);
		const uint16_t rt = udec_bitconv::toBF16Bits(v);
		if (bits == 0x8000u) { if (rt != 0x0000u) ++bf16Fails; }
		else if (rt != bits) ++bf16Fails;
	}
	check(bf16Fails == 0, "udec_bitconv exhaustive BF16 (65,536) round-trip exact");

	uint8_t lo = 0, hi = 0;
	udec_bitconv::unpackTwo4Bit(udec_bitconv::packTwo4Bit(0x0Au, 0x05u), lo, hi);
	check(lo == 0x0Au && hi == 0x05u, "packTwo4Bit/unpackTwo4Bit exact");
}

// Test 5: CUDA direct 64-bit integer FP64->BF16 and FP64->FP16 parity
void test_cuda_direct_fp64_narrowing() {
	// Exhaustive round-trip across all 65,536 BF16 patterns (except -0 -> +0 and NaNs)
	int bfFails = 0;
	for (uint32_t b = 0; b < 65536; ++b) {
		const uint16_t bf = static_cast<uint16_t>(b);
		const uint32_t exp = (bf >> 7) & 0xFFu;
		const uint32_t mant = bf & 0x7Fu;
		if (exp == 0xFFu && mant != 0u) {
			const uint64_t f64nan = 0x7FF8000000000000ULL;
			if ((udec_conv_cuda::fp64_bits_to_bf16_bits_direct(f64nan) & 0x7F80u) != 0x7F80u) ++bfFails;
			continue;
		}
		const uint32_t f32 = static_cast<uint32_t>(bf) << 16;
		float fv = 0.0f;
		std::memcpy(&fv, &f32, 4);
		const double dv = static_cast<double>(fv);
		uint64_t f64 = 0;
		std::memcpy(&f64, &dv, 8);
		const uint16_t got = udec_conv_cuda::fp64_bits_to_bf16_bits_direct(f64);
		if (got != bf) ++bfFails;
	}
	check(bfFails == 0, "CUDA direct FP64->BF16 passes exhaustive 65,536/65,536 round-trip");

	// Exhaustive check against scalar pure-integer oracle on 100k random UDecimal<2,2> ticks
	uint64_t rng = 0xBEEFCAFEBABEULL;
	int tickFails = 0;
	for (int i = 0; i < 100000; ++i) {
		const int32_t t = static_cast<int32_t>(splitmix64(rng) % 199999999ULL) - 99999999;
		const auto d = udec_conv::detail::tick_to_udec2(t);
		const uint64_t f64 = udec_conv::udec2_to_fp64_bits_scalar(d);
		if (udec_conv_cuda::fp64_bits_to_bf16_bits_direct(f64) != udec_conv::udec2_to_bf16_bits_scalar(d)) ++tickFails;
		if (udec_conv_cuda::fp64_bits_to_fp16_bits_direct(f64) != udec_conv::udec2_to_fp16_bits_scalar(d)) ++tickFails;
	}
	check(tickFails == 0, "CUDA direct FP64->BF16/FP16 matches pure-integer oracle on 100k ticks");
}

// Test 6: Keyes pure-integer AVX-512 INT8/INT4 parity (1,048,576 values) + Seven U128Acc + Kelly adaptive CUDA helpers
void test_keyes_seven_kelly() {
	// Keyes: pure-integer INT8 & INT4 parity across 1,048,576 values
	const UDecBackend prev = udec_get_backend();
	constexpr size_t N = 1u << 20;
	std::vector<UDecimal<2, 2>> in(N);
	uint64_t rng = 0x123456789ABCDEF0ULL;
	for (size_t i = 0; i < N; ++i) {
		const int32_t t = static_cast<int32_t>(splitmix64(rng) % 199999999ULL) - 99999999;
		in[i] = udec_conv::detail::tick_to_udec2(t);
	}
	std::vector<int8_t> i8Ref(N), i8Got(N), i4Ref(N), i4Got(N);
	udec_set_backend(UDecBackend::Scalar);
	udec_conv::udec2_to_int8_batch(in.data(), i8Ref.data(), N);
	udec_conv::udec2_to_int4_batch(in.data(), i4Ref.data(), N);

	udec_set_backend(UDecBackend::Avx512);
	udec_conv::udec2_to_int8_batch(in.data(), i8Got.data(), N);
	udec_conv::udec2_to_int4_batch(in.data(), i4Got.data(), N);
	check(i8Got == i8Ref, "Keyes pure-integer AVX-512 INT8 matches scalar on 1,048,576 values");
	check(i4Got == i4Ref, "Keyes pure-integer AVX-512 INT4 matches scalar on 1,048,576 values");
	udec_set_backend(prev);

	// Seven: U128Acc deferred saturation with >10,000 inner dimension sign cancellation
	// 6000 * (+9999 * +9999) + 6000 * (-9999 * +9999) + 1 * (1.25 * 2.00) == 2.50 exact!
	constexpr size_t INNER = 12001;
	std::vector<UDecimal<2, 2>> a(INNER), b(INNER);
	for (size_t k = 0; k < 6000; ++k) {
		a[k] = UDecimal<2, 2>("9999.0000");
		b[k] = UDecimal<2, 2>("9999.0000");
	}
	for (size_t k = 6000; k < 12000; ++k) {
		a[k] = UDecimal<2, 2>("-9999.0000");
		b[k] = UDecimal<2, 2>("9999.0000");
	}
	a[12000] = UDecimal<2, 2>("1.2500");
	b[12000] = UDecimal<2, 2>("2.0000");
	UDecimal<6, 4> cOut{};
	udec_cuda::matMulWideU128HostRef(a.data(), b.data(), &cOut, 1, INNER, 1);
	check(cOut == UDecimal<6, 4>("2.5000"), "Seven U128Acc deferred saturation exact across 12,001 canceling terms");

	// Kelly: adaptive CUDA tile sizing & overlap checks
	static_assert(udec_cuda::adaptive_tile_size<2, 2>() == 16, "tile<2,2> == 16");
	static_assert(udec_cuda::adaptive_tile_size<64, 64>() == 8, "tile<64,64> == 8");
	static_assert(udec_cuda::adaptive_tile_size<256, 256>() == 4, "tile<256,256> == 4");
	static_assert(udec_cuda::adaptive_tile_size<1024, 1024>() == 0, "tile<1024,1024> == 0 (untiled fallback)");
	static_assert(!udec_cuda::needs_stack_limit_raise<2, 2>(), "UDecimal<2,2> fits default 1 KiB CUDA stack");
	static_assert(udec_cuda::needs_stack_limit_raise<64, 64>(), "UDecimal<64,64> raises CUDA stack limit");
	uint8_t buf[32]{};
	check(udec_cuda::pointers_overlap(buf, 16, buf + 8, 16), "pointers_overlap detects overlap");
	check(!udec_cuda::pointers_overlap(buf, 16, buf + 16, 16), "pointers_overlap rejects adjacent disjoint");
	check(!udec_cuda::pointers_overlap(buf, 0, buf, 16), "pointers_overlap ignores zero length");
}


// Audit regression: udec2_div_rem_batch with outR == nullptr (quotients and flags only),
// across Scalar, AVX2, and AVX-512 backend requests, including divide-by-zero,
// exact and inexact quotients, negative operands, and a partial final 16-lane chunk.
void test_div_rem_batch_null_remainder() {
	const UDecBackend prev = udec_get_backend();
	constexpr size_t N = 37;
	std::vector<UDecimal<2, 2>> a(N), b(N);
	const char* av[] = {"12.5000", "-7.2500", "0.0000", "9999.9999", "1.0000", "-3.3333", "100.0000", "0.0001"};
	const char* bv[] = {"2.5000", "0.0000", "0.0000", "3.0000", "3.0000", "-1.1000", "-0.0007", "7.0000"};
	for (size_t i = 0; i < N; ++i) {
		a[i] = UDecimal<2, 2>(av[i % 8]);
		b[i] = UDecimal<2, 2>(bv[(i / 2) % 8]);
	}
	b[5] = UDecimal<2, 2>("0.0000");
	std::vector<UDecimal<2, 2>> qRef(N);
	std::vector<UDecimal<4, 4>> rRef(N);
	bool exRef[N]{}, satRef[N]{}, dzRef[N]{};
	udec_set_backend(UDecBackend::Scalar);
	udec2_div_rem_batch(a.data(), b.data(), qRef.data(), rRef.data(), exRef, satRef, dzRef, N);

	bool sawDbz = false, sawExact = false, sawInexact = false;
	for (size_t i = 0; i < N; ++i) {
		if (dzRef[i]) sawDbz = true;
		else if (exRef[i]) sawExact = true;
		else sawInexact = true;
	}
	check(sawDbz && sawExact && sawInexact, "div_rem null-remainder inputs cover divide-by-zero, exact, and inexact quotients");

	for (UDecBackend bk : {UDecBackend::Scalar, UDecBackend::Avx2, UDecBackend::Avx512, UDecBackend::Auto}) {
		udec_set_backend(bk);
		std::vector<UDecimal<2, 2>> q(N, UDecimal<2, 2>("1.0000"));
		bool ex[N]{}, sat[N]{}, dz[N]{};
		udec2_div_rem_batch(a.data(), b.data(), q.data(), nullptr, ex, sat, dz, N);
		bool ok = true;
		for (size_t i = 0; i < N; ++i) {
			if (q[i] != qRef[i] || ex[i] != exRef[i] || sat[i] != satRef[i] || dz[i] != dzRef[i]) ok = false;
		}
		check(ok, "udec2_div_rem_batch with outR == nullptr matches scalar quotients and flags");

		// Remainder output still matches when a buffer is supplied.
		std::vector<UDecimal<2, 2>> q2(N);
		std::vector<UDecimal<4, 4>> r2(N);
		udec2_div_rem_batch(a.data(), b.data(), q2.data(), r2.data(), nullptr, nullptr, nullptr, N);
		bool okR = true;
		for (size_t i = 0; i < N; ++i) if (q2[i] != qRef[i] || r2[i] != rRef[i]) okR = false;
		check(okR, "udec2_div_rem_batch with remainder buffer still matches scalar");
	}
	udec_set_backend(prev);
}

// Audit regression: UMatrix::quantizeInto status output and zero-dimension binary round-trip.
void test_umatrix_quantize_and_zero_dim_binary() {
	UMatrix<2, 3> src(1, 3);
	src(0, 0) = UDecimal<2, 3>("9999.999901");
	src(0, 1) = UDecimal<2, 3>("1.234449");
	src(0, 2) = UDecimal<2, 3>("-2.500000");
	UMatrix<2, 2> dst(1, 3);
	std::vector<UDecimalQuantizationStatus> st;
	src.quantizeInto(dst, &st);
	check(st.size() == 3, "quantizeInto sizes the status vector to the element count");
	check(st.size() == 3 && st[0].saturated, "quantizeInto reports saturated for 9999.999901 narrowed <2,3> -> <2,2>");
	check(dst(0, 0) == UDecimal<2, 2>("9999.9999"), "quantizeInto saturates 9999.999901 to 9999.9999");
	check(st.size() == 3 && !st[2].saturated && dst(0, 2) == UDecimal<2, 2>("-2.5000"), "quantizeInto keeps an exactly representable negative value unsaturated");
	UMatrix<2, 2> dst2(1, 3);
	src.quantizeInto(dst2);
	check(dst2 == dst, "quantizeInto without status output matches the status-reporting call");

	const char* path = "udec_zero_dim_roundtrip.umat";
	for (auto shape : {std::pair<size_t, size_t>{0, 5}, std::pair<size_t, size_t>{5, 0}}) {
		UMatrix<2, 2> m(shape.first, shape.second);
		check(m.saveBinary(path), "saveBinary writes a zero-dimension matrix");
		UMatrix<2, 2> loaded(1, 1);
		const bool ok = loaded.loadBinary(path);
		check(ok && loaded.rows() == shape.first && loaded.cols() == shape.second,
		      "loadBinary round-trips a zero-dimension matrix shape");
	}
	std::remove(path);
}


// Round 4 audit regressions: stale invalid flag, oversized fromDouble rounding flag,
// DAZ-immune fromDouble/fromFloat, moved-from UMatrix shape, CPU wide cancellation.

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

void test_round4_audit() {
	// 2. quantizeExact clears a reused status (stale invalid from fromDouble(NaN)).
	{
		UDecimal<2, 2>::QuantizationStatus s;
		const UDecimal<2, 2> nan = UDecimal<2, 2>::fromDouble(std::numeric_limits<double>::quiet_NaN(), s);
		check(nan.isZero() && s.invalid, "fromDouble(NaN) reports invalid");
		s.rounded = s.saturated = s.underflow = s.invalid = true;
		const UDecimal<2, 2> one = UDecimal<2, 2>::quantizeExact(UDecimal<2, 2>(1).exact(), s);
		check(one == UDecimal<2, 2>(1) && s.exact(), "quantizeExact resets a reused status before writing flags");
	}
	// 3. Oversized fromDouble: on-grid 10000.5 is saturated but not rounded; off-grid 10000.03125 is both.
	for (double sign : {1.0, -1.0}) {
		UDecimal<2, 2>::QuantizationStatus s;
		const UDecimal<2, 2> v = UDecimal<2, 2>::fromDouble(sign * 10000.5, s);
		check(v == UDecimal<2, 2>(sign > 0 ? "9999.9999" : "-9999.9999") && s.saturated && !s.rounded,
		      "fromDouble(+/-10000.5) saturates with rounded == false");
		const UDecimal<2, 2> w = UDecimal<2, 2>::fromDouble(sign * 10000.03125, s);
		check(w == v && s.saturated && s.rounded, "fromDouble(+/-10000.03125) saturates with rounded == true");
	}
	// 4. Subnormal inputs survive MXCSR denormals-are-zero.
	{
		const double tiny = std::numeric_limits<double>::denorm_min();
		const float ftiny = std::numeric_limits<float>::denorm_min();
		UDecimal<1, 162>::QuantizationStatus sd0, sd1, sf0, sf1;
		const UDecimal<1, 162> dPos0 = UDecimal<1, 162>::fromDouble(tiny, sd0);
		const UDecimal<1, 162> dNeg0 = UDecimal<1, 162>::fromDouble(-tiny);
		const UDecimal<1, 162> fPos0 = UDecimal<1, 162>::fromFloat(ftiny, sf0);
		const UDecimal<1, 162> fNeg0 = UDecimal<1, 162>::fromFloat(-ftiny);
		check(!dPos0.isZero() && dPos0.rightPair(161) == 5 && dNeg0 == -dPos0,
		      "DBL_TRUE_MIN converts to 5 ticks of 10^-324 for both signs");
		check(!fPos0.isZero() && fNeg0 == -fPos0, "FLT_TRUE_MIN converts to a nonzero value for both signs");
#if defined(__x86_64__) || defined(_M_X64)
		const unsigned csr = _mm_getcsr();
		_mm_setcsr(csr | 0x40u);
		const UDecimal<1, 162> dPos1 = UDecimal<1, 162>::fromDouble(tiny, sd1);
		const UDecimal<1, 162> dNeg1 = UDecimal<1, 162>::fromDouble(-tiny);
		UDecimal<1, 162>::QuantizationStatus sf1Ptr{};
		const UDecimal<1, 162> fPos1 = UDecimal<1, 162>::fromFloat(ftiny, sf1);
		const UDecimal<1, 162> fPos1Ptr = UDecimal<1, 162>::fromFloat(ftiny, &sf1Ptr);
		const UDecimal<1, 162> fNeg1 = UDecimal<1, 162>::fromFloat(-ftiny);
		const unsigned csrAfter = _mm_getcsr();
		_mm_setcsr(csr);
		check((csrAfter & 0x40u) != 0u, "MXCSR DAZ was enabled for the subnormal checks");
		check(dPos1 == dPos0 && dNeg1 == dNeg0 && sd1.rounded == sd0.rounded && sd1.underflow == sd0.underflow,
		      "fromDouble(+/-DBL_TRUE_MIN) is unchanged with DAZ enabled");
		check(fPos1 == fPos0 && fPos1Ptr == fPos0 && !fPos1.isZero() && fNeg1 == fNeg0 &&
		      sf1.rounded == sf0.rounded && sf1.underflow == sf0.underflow &&
		      sf1Ptr.rounded == sf0.rounded && sf1Ptr.underflow == sf0.underflow,
		      "fromFloat(+/-FLT_TRUE_MIN) reference and pointer overloads are unchanged with DAZ enabled");
#endif
		// Signed zeros, infinities, and NaN keep their classification through the bit decode.
		UDecimal<2, 2>::QuantizationStatus s;
		const UDecimal<2, 2> nz = UDecimal<2, 2>::fromDouble(-0.0, s);
		check(nz.isZero() && !nz.getSign() && s.exact(), "fromDouble(-0.0) is canonical +0");
		const UDecimal<2, 2> ni = UDecimal<2, 2>::fromDouble(-std::numeric_limits<double>::infinity(), s);
		check(ni == UDecimal<2, 2>("-9999.9999") && s.saturated, "fromDouble(-inf) saturates negative");
		const UDecimal<2, 2> pf = UDecimal<2, 2>::fromFloat(std::numeric_limits<float>::infinity(), s);
		check(pf == UDecimal<2, 2>("9999.9999") && s.saturated, "fromFloat(+inf) saturates positive");
		const UDecimal<2, 2> fn = UDecimal<2, 2>::fromFloat(std::numeric_limits<float>::quiet_NaN(), s);
		check(fn.isZero() && s.invalid, "fromFloat(NaN) reports invalid");
		const UDecimal<2, 2> fs = UDecimal<2, 2>::fromFloat(-0.1f, s);
		check(fs == UDecimal<2, 2>::fromDouble(static_cast<double>(-0.1f)), "fromFloat(-0.1f) matches exact widening");
	}
	// 5. Moved-from UMatrix is 0 x 0; copies still work; self-move keeps the value.
	{
		UMatrix<2, 2> src(2, 3, UDecimal<2, 2>("1.2500"));
		UMatrix<2, 2> dst(std::move(src));
		check(dst.rows() == 2 && dst.cols() == 3 && dst(1, 2) == UDecimal<2, 2>("1.2500"), "move constructor transfers the matrix");
		check(src.rows() == 0 && src.cols() == 0 && src.size() == 0, "moved-from matrix is 0 x 0 after move construction");
		bool threw = false;
		try { (void)src.at(0, 0); } catch (const std::out_of_range&) { threw = true; }
		check(threw, "moved-from matrix at(0, 0) throws std::out_of_range");
		UMatrix<2, 2> other(1, 1);
		other = std::move(dst);
		check(other.rows() == 2 && other.cols() == 3 && dst.rows() == 0 && dst.cols() == 0,
		      "move assignment transfers the matrix and resets the source to 0 x 0");
		UMatrix<2, 2> copy(other);
		UMatrix<2, 2> assigned;
		assigned = other;
		check(copy == other && assigned == other && other.rows() == 2, "copy constructor and copy assignment are preserved");
		UMatrix<2, 2>* alias = &other;
		other = std::move(*alias);
		check(other.rows() == 2 && other.cols() == 3 && other(0, 0) == UDecimal<2, 2>("1.2500"), "self-move assignment keeps the matrix");
	}
	// 1 (CPU side). Wide cancellation with K = 20,002 on the CPU reference.
	{
		constexpr size_t K = 20002;
		const UDecimal<2, 2> mx("9999.9999");
		for (int pattern = 0; pattern < 3; ++pattern) {
			UMatrix<2, 2> a(1, K), b(K, 1, mx);
			for (size_t k = 0; k < K; ++k) {
				bool neg;
				if (pattern == 0) neg = (k >= K / 2);        // positives first
				else if (pattern == 1) neg = (k < K / 2);    // negatives first
				else neg = ((k & 1u) != 0u);                 // interleaved
				a(0, k) = neg ? -mx : mx;
			}
			check(a.matVecWide(b)(0, 0).isZero() && a.matMulWide(b)(0, 0).isZero(),
			      "CPU wide matVec/matMul cancel exactly for K = 20,002");
		}
	}
}

void test_gz_u01_rounded_mode_contract() {
	// GZ-U01 (Gizmo, 2026-12-30): pin the precise UDecRoundedMode contract at
	// <1,1>. The mode affects exactly fromDouble's two finite integer-path
	// saturation exits; a non-integer input that saturates through the
	// fractional path (100.5: its integer part alone exceeds the format)
	// reports rounded only for a discarded off-grid remainder, under BOTH
	// modes, even though the stored value differs from the input. The mode
	// changes status reporting only, never a returned value.
	const double inputs[5] = {100.0, -100.0, 100.5, -100.5, 100.125};
	const char* stored[5] = {"99.99", "-99.99", "99.99", "-99.99", "99.99"};
	// Expected rounded flag under OffGridRemainder / IntegerSaturationSetsRounded.
	const bool roundedDefault[5] = {false, false, false, false, true};
	const bool roundedSwitched[5] = {true, true, false, false, true};
	check(udec_get_rounded_mode() == UDecRoundedMode::OffGridRemainder,
	      "GZ-U01 rounded mode defaults to OffGridRemainder");
	UDecimal<1, 1> defaultValues[5];
	for (int mode = 0; mode < 2; ++mode) {
		const UDecRoundedMode want = (mode == 0) ? UDecRoundedMode::OffGridRemainder
		                                         : UDecRoundedMode::IntegerSaturationSetsRounded;
		udec_set_rounded_mode(want);
		check(udec_get_rounded_mode() == want, "GZ-U01 udec_get_rounded_mode round-trips the set mode");
		const bool* wantRounded = (mode == 0) ? roundedDefault : roundedSwitched;
		for (size_t i = 0; i < 5; ++i) {
			UDecimal<1, 1>::QuantizationStatus s;
			const UDecimal<1, 1> v = UDecimal<1, 1>::fromDouble(inputs[i], s);
			check(v == UDecimal<1, 1>(stored[i]) && s.saturated && s.rounded == wantRounded[i],
			      "GZ-U01 fromDouble saturation status matches the mode contract at <1,1>");
			if (mode == 0) defaultValues[i] = v;
			else check(v == defaultValues[i], "GZ-U01 rounded mode never changes a returned value");
		}
	}
	// The 958abcf enumerator name remains available as a deprecated alias
	// with the same value; the pragma keeps this deliberate use warning-free.
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
	check(static_cast<int>(UDecRoundedMode::StoredValueDiffers) ==
	          static_cast<int>(UDecRoundedMode::IntegerSaturationSetsRounded),
	      "GZ-U01 StoredValueDiffers alias keeps the mode value");
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
	udec_set_rounded_mode(UDecRoundedMode::OffGridRemainder);
	check(udec_get_rounded_mode() == UDecRoundedMode::OffGridRemainder,
	      "GZ-U01 rounded mode restored to the default for later tests");
}

static void test_elfie_review_regressions() {
	// F2: Constructed FP64 boundary inputs near .00005 midpoints must match scalar dyadic_to_udec2_tick bit-for-bit.
	{
		const double boundaryVals[16] = {
			std::nextafter(0.00005, 0.0),
			0.00005,
			std::nextafter(0.00005, 1.0),
			std::nextafter(0.00015, 0.0),
			std::nextafter(1234.56785, 0.0),
			1234.56785,
			std::nextafter(1234.56785, 2000.0),
			std::nextafter(-1234.56785, 0.0),
			std::nextafter(9999.99985, 0.0),
			std::nextafter(9999.99995, 0.0),
			std::nextafter(0.50005, 0.0),
			std::nextafter(1.00005, 0.0),
			std::nextafter(100.00005, 0.0),
			std::nextafter(4096.00005, 0.0),
			std::nextafter(-0.00005, 0.0),
			std::nextafter(-9999.99985, 0.0)
		};
		uint64_t bits[16]{};
		for (size_t i = 0; i < 16; ++i) std::memcpy(&bits[i], &boundaryVals[i], sizeof(uint64_t));
		UDecimal<2, 2> out[16]{};
		const UDecBackend saved = udec_get_backend();
		const UDecBackend backends[3] = { UDecBackend::Scalar, UDecBackend::Avx2, UDecBackend::Avx512 };
		for (UDecBackend b : backends) {
			udec_set_backend(b);
			udec_conv::fp64_bits_to_udec2_batch(bits, out, 16);
			bool allMatch = true;
			for (size_t i = 0; i < 16; ++i) {
				const UDecimal<2, 2> expected = udec_conv::fp64_bits_to_udec2_scalar(bits[i]);
				if (!(out[i] == expected)) allMatch = false;
			}
			check(allMatch, "F2 fp64_bits_to_udec2_batch matches scalar on .00005 midpoint boundaries");
		}
		udec_set_backend(saved);
	}

	// F3: u128_shl / u128_shr guard s <= 0 and s >= 128 without UB (matching portable fallback).
	{
		using namespace udec_conv::detail;
		const u128 one = u128_from_u64(1ULL);
		check(u128_lo(u128_shl(one, 0)) == 1ULL, "F3 u128_shl(1, 0) == 1");
		check(u128_lo(u128_shl(one, -5)) == 1ULL, "F3 u128_shl(1, -5) == 1");
		check(u128_is_zero(u128_shl(one, 128)), "F3 u128_shl(1, 128) == 0");
		check(u128_is_zero(u128_shl(one, 1074)), "F3 u128_shl(1, 1074) == 0");
		check(u128_lo(u128_shr(one, 0)) == 1ULL, "F3 u128_shr(1, 0) == 1");
		check(u128_lo(u128_shr(one, -5)) == 1ULL, "F3 u128_shr(1, -5) == 1");
		check(u128_is_zero(u128_shr(one, 128)), "F3 u128_shr(1, 128) == 0");
		check(u128_is_zero(u128_shr(one, 1074)), "F3 u128_shr(1, 1074) == 0");
	}

	// F4: Symmetric (udec_conv) vs asymmetric (udec_bitconv::toInt8Asym / toInt4Asym) negative extreme.
	{
		const UDecimal<2, 2> negBig("-500.0000");
		check(udec_conv::udec2_to_int8_scalar(negBig, 1, 1) == -127, "F4 udec_conv symmetric INT8 clamps at -127");
		check(udec_bitconv::toInt8Asym(negBig) == -128, "F4 udec_bitconv::toInt8Asym clamps at -128");
		check(udec_conv::udec2_to_int4_scalar(negBig, 1, 1) == -7, "F4 udec_conv symmetric INT4 clamps at -7");
		check(udec_bitconv::toInt4Asym(negBig) == 0x08u, "F4 udec_bitconv::toInt4Asym clamps at -8 (0x08)");
	}

	// F8: saveBinary with fsync durability leaves no .tmp file and round-trips cleanly.
	{
		UMatrix<2, 2> m(2, 2);
		m(0, 0) = UDecimal<2, 2>("1.2500");
		m(0, 1) = UDecimal<2, 2>("-3.5000");
		m(1, 0) = UDecimal<2, 2>("9999.9999");
		m(1, 1) = UDecimal<2, 2>("0.0001");
		const std::string pathStr = portable_temp_path("udec_f8_fsync_test.umat");
		const char* path = pathStr.c_str();
		const std::filesystem::path fsPath(pathStr);
		const std::string tmpPrefix = fsPath.filename().string() + ".tmp";
		auto findTempFiles = [&]() {
			std::vector<std::filesystem::path> found;
			const std::filesystem::path dir = fsPath.parent_path().empty() ? std::filesystem::path(".") : fsPath.parent_path();
			for (const auto& entry : std::filesystem::directory_iterator(dir)) {
				const std::string name = entry.path().filename().string();
				if (name.compare(0, tmpPrefix.size(), tmpPrefix) == 0) found.push_back(entry.path());
			}
			return found;
		};
		auto removeTempFiles = [&]() {
			for (const auto& p : findTempFiles()) {
				std::error_code ec;
				std::filesystem::remove(p, ec);
			}
		};
		std::remove(path);
		removeTempFiles();
		const std::filesystem::path planted(pathStr + ".tmp.0.0");
		std::filesystem::create_directory(planted);
		check(findTempFiles().size() == 1u, "F8 directory scan detects a leftover temporary file");
		std::filesystem::remove(planted);
		check(findTempFiles().empty(), "F8 starts with no temporary files");
		check(m.saveBinary(path), "F8 saveBinary succeeds with fsync");
		check(findTempFiles().empty(), "F8 saveBinary leaves no temporary file behind");
		UMatrix<2, 2> loaded;
		check(loaded.loadBinary(path) && loaded == m, "F8 loadBinary round-trips fsynced checkpoint");
		check(m.saveBinary(path), "F8 saveBinary replaces an existing checkpoint");
		check(findTempFiles().empty(), "F8 replacing a checkpoint leaves no temporary file behind");
		removeTempFiles();
		std::remove(path);
	}
}

} // namespace

int main() {
	test_bf16_6_fixtures();
	test_fesetround_independence();
	test_to_double_zero_ulp();
	test_generic_bitconv();
	test_cuda_direct_fp64_narrowing();
	test_keyes_seven_kelly();
	test_div_rem_batch_null_remainder();
	test_umatrix_quantize_and_zero_dim_binary();
	test_round4_audit();
	test_gz_u01_rounded_mode_contract();
	test_elfie_review_regressions();

	std::printf("udecimal_test_conv_regression: %s (checks=%d fails=%d)\n",
	            (g_fails == 0) ? "PASS" : "FAIL", g_checks, g_fails);
	return (g_fails == 0) ? 0 : 1;
}
