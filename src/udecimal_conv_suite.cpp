// udecimal_conv_suite.cpp
// Bit-exact exhaustive verification & throughput benchmark for UDecimalConv.h (10 LLM formats).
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
// Implementation: Master Chief (suite), Commander Keyes (pure-integer AVX-512 INT8/INT4).

#include "UDecimalConv.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace udec_conv;

namespace {

uint64_t splitmix64(uint64_t& state) noexcept {
	uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
	z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
	return z ^ (z >> 31);
}

int32_t to_tick(const UDecimal<2, 2>& v) noexcept {
	return detail::udec2_to_tick(v);
}

UDecimal<2, 2> from_tick(int32_t t) noexcept {
	return detail::tick_to_udec2(t);
}

template <typename Fn>
double bench_m_elem_per_s(size_t n, int iters, Fn&& fn) {
	fn(); // warmup
	const auto t0 = std::chrono::steady_clock::now();
	for (int it = 0; it < iters; ++it) fn();
	const auto t1 = std::chrono::steady_clock::now();
	const double sec = std::chrono::duration<double>(t1 - t0).count();
	return (static_cast<double>(n) * static_cast<double>(iters)) / (sec * 1e6);
}

} // namespace

int main() {
	int fails = 0;
	auto check = [&](bool cond, const char* msg) {
		if (!cond) {
			std::printf("FAIL: %s\n", msg);
			++fails;
		}
	};

	std::printf("UDecimalConv Suite | CPU AVX2=%d AVX512=%d\n",
		udec_cpu_has_avx2() ? 1 : 0, udec_cpu_has_avx512() ? 1 : 0);

	// ------------------------------------------------------------------------
	//  1. Exhaustive bit-pattern tests for 16-bit, 8-bit, and 4-bit formats
	// ------------------------------------------------------------------------
	{
		// Exhaustive BF16 (65,536 patterns): bf16 -> udec2 -> check NaN/Inf/finite
		size_t bf16InRangeExact = 0;
		for (uint32_t b = 0; b < 65536u; ++b) {
			ConvStatus st = ConvStatus::Exact;
			const UDecimal<2, 2> u = bf16_bits_to_udec2_scalar(static_cast<uint16_t>(b), &st);
			check(!(u.isZero() && u.getSign()), "bf16->udec2 produced -0");
			const uint32_t exp = (b >> 7) & 0xFFu;
			const uint32_t mant = b & 0x7Fu;
			if (exp == 0xFFu && mant != 0) {
				check(st == ConvStatus::SpecialNaN && u.isZero(), "bf16 NaN");
			} else if (exp == 0xFFu && mant == 0) {
				check(st == ConvStatus::SpecialInf &&
					to_tick(u) == ((b >> 15) ? UDEC2_MIN_TICK : UDEC2_MAX_TICK), "bf16 Inf");
			} else if (st == ConvStatus::Exact && !u.isZero()) {
				const uint16_t rt = udec2_to_bf16_bits_scalar(u);
				check(rt == static_cast<uint16_t>(b), "bf16 exact round-trip");
				++bf16InRangeExact;
			}
		}
		std::printf("  [OK] Exhaustive BF16 65,536 patterns (exact round-trips: %zu)\n", bf16InRangeExact);

		// Exhaustive FP16 (65,536 patterns)
		size_t fp16InRangeExact = 0;
		for (uint32_t b = 0; b < 65536u; ++b) {
			ConvStatus st = ConvStatus::Exact;
			const UDecimal<2, 2> u = fp16_bits_to_udec2_scalar(static_cast<uint16_t>(b), &st);
			check(!(u.isZero() && u.getSign()), "fp16->udec2 produced -0");
			const uint32_t exp = (b >> 10) & 0x1Fu;
			const uint32_t mant = b & 0x3FFu;
			if (exp == 0x1Fu && mant != 0) {
				check(st == ConvStatus::SpecialNaN && u.isZero(), "fp16 NaN");
			} else if (exp == 0x1Fu && mant == 0) {
				check(st == ConvStatus::SpecialInf &&
					to_tick(u) == ((b >> 15) ? UDEC2_MIN_TICK : UDEC2_MAX_TICK), "fp16 Inf");
			} else if (st == ConvStatus::Exact && !u.isZero()) {
				const uint16_t rt = udec2_to_fp16_bits_scalar(u);
				check(rt == static_cast<uint16_t>(b), "fp16 exact round-trip");
				++fp16InRangeExact;
			}
		}
		std::printf("  [OK] Exhaustive FP16 65,536 patterns (exact round-trips: %zu)\n", fp16InRangeExact);

		// Exhaustive FP8 E4M3 (256 patterns)
		size_t e4m3Exact = 0;
		for (uint32_t b = 0; b < 256u; ++b) {
			ConvStatus st = ConvStatus::Exact;
			const UDecimal<2, 2> u = fp8_e4m3_bits_to_udec2_scalar(static_cast<uint8_t>(b), &st);
			check(!(u.isZero() && u.getSign()), "e4m3->udec2 produced -0");
			if ((b & 0x7Fu) == 0x7Fu) {
				check(st == ConvStatus::SpecialNaN && u.isZero(), "e4m3 NaN");
			} else if (st == ConvStatus::Exact && !u.isZero()) {
				const uint8_t rt = udec2_to_fp8_e4m3_bits_scalar(u);
				check(rt == static_cast<uint8_t>(b), "e4m3 exact round-trip");
				++e4m3Exact;
			}
		}
		// Check E4M3FN finite saturation (> 448.0 saturates to 0x7E / 0xFE, never NaN)
		check(udec2_to_fp8_e4m3_bits_scalar(from_tick(99999999)) == 0x7Eu, "e4m3 +sat");
		check(udec2_to_fp8_e4m3_bits_scalar(from_tick(-99999999)) == 0xFEu, "e4m3 -sat");
		std::printf("  [OK] Exhaustive FP8 E4M3 256 patterns (exact round-trips: %zu, sat=0x7E/0xFE)\n", e4m3Exact);

		// Exhaustive FP8 E5M2 (256 patterns)
		size_t e5m2Exact = 0;
		for (uint32_t b = 0; b < 256u; ++b) {
			ConvStatus st = ConvStatus::Exact;
			const UDecimal<2, 2> u = fp8_e5m2_bits_to_udec2_scalar(static_cast<uint8_t>(b), &st);
			check(!(u.isZero() && u.getSign()), "e5m2->udec2 produced -0");
			const uint32_t exp = (b >> 2) & 0x1Fu;
			const uint32_t mant = b & 0x03u;
			if (exp == 0x1Fu && mant != 0) {
				check(st == ConvStatus::SpecialNaN && u.isZero(), "e5m2 NaN");
			} else if (exp == 0x1Fu && mant == 0) {
				check(st == ConvStatus::SpecialInf, "e5m2 Inf");
			} else if (st == ConvStatus::Exact && !u.isZero()) {
				const uint8_t rt = udec2_to_fp8_e5m2_bits_scalar(u);
				check(rt == static_cast<uint8_t>(b), "e5m2 exact round-trip");
				++e5m2Exact;
			}
		}
		std::printf("  [OK] Exhaustive FP8 E5M2 256 patterns (exact round-trips: %zu)\n", e5m2Exact);

		// Exhaustive FP4 E2M1 (16 patterns)
		for (uint8_t b = 0; b < 16u; ++b) {
			const UDecimal<2, 2> u = fp4_e2m1_bits_to_udec2_scalar(b);
			const uint8_t rt = udec2_to_fp4_e2m1_bits_scalar(u);
			const uint8_t expected = ((b & 0x07u) == 0) ? 0u : b; // -0 canonicalizes to +0
			check(rt == expected, "fp4 e2m1 round-trip");
		}
		check(udec2_to_fp4_e2m1_bits_scalar(from_tick(99999999)) == 0x07u, "fp4 +sat");
		check(udec2_to_fp4_e2m1_bits_scalar(from_tick(-99999999)) == 0x0Fu, "fp4 -sat");
		std::printf("  [OK] Exhaustive FP4 E2M1 16 patterns + saturation\n");

		// Exhaustive INT8, INT4, Ternary
		for (int i = -127; i <= 127; ++i) {
			const UDecimal<2, 2> u = int8_to_udec2_scalar(static_cast<int8_t>(i));
			check(udec2_to_int8_scalar(u) == static_cast<int8_t>(i), "int8 round-trip");
		}
		for (int i = -7; i <= 7; ++i) {
			const UDecimal<2, 2> u = int4_to_udec2_scalar(static_cast<int8_t>(i));
			const int8_t q = udec2_to_int4_scalar(u);
			check(q == static_cast<int8_t>(i), "int4 round-trip");
			const uint8_t pk = pack_int4_pair(q, static_cast<int8_t>(-q));
			check(unpack_int4_lo(pk) == q && unpack_int4_hi(pk) == static_cast<int8_t>(-q), "int4 pack/unpack");
		}
		check(udec2_to_ternary_scalar(from_tick(5000)) == 1, "ternary +thresh");
		check(udec2_to_ternary_scalar(from_tick(4999)) == 0, "ternary +below");
		check(udec2_to_ternary_scalar(from_tick(-5000)) == -1, "ternary -thresh");
		check(udec2_to_ternary_scalar(from_tick(-4999)) == 0, "ternary -above");
		check(pack_ternary4(0, 1, -1, 1) == static_cast<uint8_t>(0u | (1u << 2) | (3u << 4) | (1u << 6)), "ternary pack4");
		std::printf("  [OK] Exhaustive INT8 [-127..127], INT4 [-7..7]+pack, Ternary {-1,0,+1}+pack\n");
	}

	// ------------------------------------------------------------------------
	//  2. Bit-for-bit Parity across Scalar vs AVX2 vs AVX-512 (1,048,576 values)
	// ------------------------------------------------------------------------
	const size_t N = 1048576;
	std::vector<UDecimal<2, 2>> vals(N);
	uint64_t rng = 0xDEADBEEFCAFEBABEULL;
	// Include critical edge ticks first
	const int32_t edges[] = {
		0, 1, -1, 5000, -5000, 10000, -10000, 15000, -15000, 25000, -25000,
		99999999, -99999999, 99999998, -99999998, 1275000, -1275000, 75000, -75000,
		4480000, -4480000, 4480001, -4480001, 573440000 > UDEC2_MAX_TICK ? UDEC2_MAX_TICK : 573440000
	};
	size_t idx = 0;
	for (int32_t e : edges) vals[idx++] = from_tick(e);
	// Sweep dense small ticks [-50000..50000]
	for (int32_t t = -50000; t <= 50000 && idx < N; ++t) vals[idx++] = from_tick(t);
	// Fill rest with uniform random ticks across full [-99999999, +99999999]
	for (; idx < N; ++idx) {
		const uint64_t r = splitmix64(rng);
		const int32_t t = static_cast<int32_t>(r % (2ULL * static_cast<uint64_t>(UDEC2_MAX_TICK) + 1ULL)) - UDEC2_MAX_TICK;
		vals[idx] = from_tick(t);
	}

	std::vector<uint64_t> fp64_sc(N), fp64_s4(N), fp64_a1(N), fp64_a2(N), fp64_a5(N);
	std::vector<uint32_t> fp32_sc(N), fp32_s4(N), fp32_a1(N), fp32_a2(N), fp32_a5(N);
	std::vector<uint16_t> bf16_sc(N), bf16_s4(N), bf16_a1(N), bf16_a2(N), bf16_a5(N);
	std::vector<int8_t>   i8_sc(N),   i8_s4(N),   i8_a1(N),   i8_a2(N),   i8_a5(N);
	std::vector<int8_t>   i4_sc(N),   i4_s4(N),   i4_a1(N),   i4_a2(N),   i4_a5(N);
	std::vector<int8_t>   tr_sc(N),   tr_s4(N),   tr_a1(N),   tr_a2(N),   tr_a5(N);

	udec_set_backend(UDecBackend::Scalar);
	udec2_to_fp64_bits_batch(vals.data(), fp64_sc.data(), N);
	udec2_to_fp32_bits_batch(vals.data(), fp32_sc.data(), N);
	udec2_to_bf16_bits_batch(vals.data(), bf16_sc.data(), N);
	udec2_to_int8_batch(vals.data(), i8_sc.data(), N);
	udec2_to_int4_batch(vals.data(), i4_sc.data(), N);
	udec2_to_ternary_batch(vals.data(), tr_sc.data(), N);

	udec_set_backend(UDecBackend::Sse42);
	udec2_to_fp64_bits_batch(vals.data(), fp64_s4.data(), N);
	udec2_to_fp32_bits_batch(vals.data(), fp32_s4.data(), N);
	udec2_to_bf16_bits_batch(vals.data(), bf16_s4.data(), N);
	udec2_to_int8_batch(vals.data(), i8_s4.data(), N);
	udec2_to_int4_batch(vals.data(), i4_s4.data(), N);
	udec2_to_ternary_batch(vals.data(), tr_s4.data(), N);

	udec_set_backend(UDecBackend::Avx);
	udec2_to_fp64_bits_batch(vals.data(), fp64_a1.data(), N);
	udec2_to_fp32_bits_batch(vals.data(), fp32_a1.data(), N);
	udec2_to_bf16_bits_batch(vals.data(), bf16_a1.data(), N);
	udec2_to_int8_batch(vals.data(), i8_a1.data(), N);
	udec2_to_int4_batch(vals.data(), i4_a1.data(), N);
	udec2_to_ternary_batch(vals.data(), tr_a1.data(), N);

	udec_set_backend(UDecBackend::Avx2);
	udec2_to_fp64_bits_batch(vals.data(), fp64_a2.data(), N);
	udec2_to_fp32_bits_batch(vals.data(), fp32_a2.data(), N);
	udec2_to_bf16_bits_batch(vals.data(), bf16_a2.data(), N);
	udec2_to_int8_batch(vals.data(), i8_a2.data(), N);
	udec2_to_int4_batch(vals.data(), i4_a2.data(), N);
	udec2_to_ternary_batch(vals.data(), tr_a2.data(), N);

	udec_set_backend(UDecBackend::Avx512);
	udec2_to_fp64_bits_batch(vals.data(), fp64_a5.data(), N);
	udec2_to_fp32_bits_batch(vals.data(), fp32_a5.data(), N);
	udec2_to_bf16_bits_batch(vals.data(), bf16_a5.data(), N);
	udec2_to_int8_batch(vals.data(), i8_a5.data(), N);
	udec2_to_int4_batch(vals.data(), i4_a5.data(), N);
	udec2_to_ternary_batch(vals.data(), tr_a5.data(), N);

	size_t mm_fp64_s4 = 0, mm_fp64_a1 = 0, mm_fp64_a2 = 0, mm_fp64_a5 = 0;
	size_t mm_fp32_s4 = 0, mm_fp32_a1 = 0, mm_fp32_a2 = 0, mm_fp32_a5 = 0;
	size_t mm_bf16_s4 = 0, mm_bf16_a1 = 0, mm_bf16_a2 = 0, mm_bf16_a5 = 0;
	size_t mm_i8_s4   = 0, mm_i8_a1   = 0, mm_i8_a2   = 0, mm_i8_a5   = 0;
	size_t mm_i4_s4   = 0, mm_i4_a1   = 0, mm_i4_a2   = 0, mm_i4_a5   = 0;
	size_t mm_tr_s4   = 0, mm_tr_a1   = 0, mm_tr_a2   = 0, mm_tr_a5   = 0;
	for (size_t i = 0; i < N; ++i) {
		if (fp64_sc[i] != fp64_s4[i]) ++mm_fp64_s4;
		if (fp64_sc[i] != fp64_a1[i]) ++mm_fp64_a1;
		if (fp64_sc[i] != fp64_a2[i]) ++mm_fp64_a2;
		if (fp64_sc[i] != fp64_a5[i]) ++mm_fp64_a5;
		if (fp32_sc[i] != fp32_s4[i]) ++mm_fp32_s4;
		if (fp32_sc[i] != fp32_a1[i]) ++mm_fp32_a1;
		if (fp32_sc[i] != fp32_a2[i]) ++mm_fp32_a2;
		if (fp32_sc[i] != fp32_a5[i]) ++mm_fp32_a5;
		if (bf16_sc[i] != bf16_s4[i]) ++mm_bf16_s4;
		if (bf16_sc[i] != bf16_a1[i]) ++mm_bf16_a1;
		if (bf16_sc[i] != bf16_a2[i]) ++mm_bf16_a2;
		if (bf16_sc[i] != bf16_a5[i]) ++mm_bf16_a5;
		if (i8_sc[i]   != i8_s4[i])   ++mm_i8_s4;
		if (i8_sc[i]   != i8_a1[i])   ++mm_i8_a1;
		if (i8_sc[i]   != i8_a2[i])   ++mm_i8_a2;
		if (i8_sc[i]   != i8_a5[i])   ++mm_i8_a5;
		if (i4_sc[i]   != i4_s4[i])   ++mm_i4_s4;
		if (i4_sc[i]   != i4_a1[i])   ++mm_i4_a1;
		if (i4_sc[i]   != i4_a2[i])   ++mm_i4_a2;
		if (i4_sc[i]   != i4_a5[i])   ++mm_i4_a5;
		if (tr_sc[i]   != tr_s4[i])   ++mm_tr_s4;
		if (tr_sc[i]   != tr_a1[i])   ++mm_tr_a1;
		if (tr_sc[i]   != tr_a2[i])   ++mm_tr_a2;
		if (tr_sc[i]   != tr_a5[i])   ++mm_tr_a5;
	}
	std::printf("  Parity (N=%zu) vs Pure-Int Scalar:\n", N);
	std::printf("    FP64:    SSE42=%zu  AVX=%zu  AVX2=%zu  AVX512=%zu\n", mm_fp64_s4, mm_fp64_a1, mm_fp64_a2, mm_fp64_a5);
	std::printf("    FP32:    SSE42=%zu  AVX=%zu  AVX2=%zu  AVX512=%zu\n", mm_fp32_s4, mm_fp32_a1, mm_fp32_a2, mm_fp32_a5);
	std::printf("    BF16:    SSE42=%zu  AVX=%zu  AVX2=%zu  AVX512=%zu\n", mm_bf16_s4, mm_bf16_a1, mm_bf16_a2, mm_bf16_a5);
	std::printf("    INT8:    SSE42=%zu  AVX=%zu  AVX2=%zu  AVX512=%zu\n", mm_i8_s4,   mm_i8_a1,   mm_i8_a2,   mm_i8_a5);
	std::printf("    INT4:    SSE42=%zu  AVX=%zu  AVX2=%zu  AVX512=%zu\n", mm_i4_s4,   mm_i4_a1,   mm_i4_a2,   mm_i4_a5);
	std::printf("    Ternary: SSE42=%zu  AVX=%zu  AVX2=%zu  AVX512=%zu\n", mm_tr_s4,   mm_tr_a1,   mm_tr_a2,   mm_tr_a5);

	if (mm_bf16_s4 != 0 || mm_bf16_a1 != 0 || mm_bf16_a2 != 0 || mm_bf16_a5 != 0) {
		std::printf("  [DIAG] BF16 mismatch detected (compiler=");
#if defined(__clang__)
		std::printf("clang %d.%d.%d", __clang_major__, __clang_minor__, __clang_patchlevel__);
#elif defined(__GNUC__)
		std::printf("gcc %d.%d.%d", __GNUC__, __GNUC_MINOR__, __GNUC_PATCHLEVEL__);
#elif defined(_MSC_VER)
		std::printf("msvc %d", _MSC_VER);
#else
		std::printf("unknown");
#endif
		std::printf(", avx_supported=%d, sse42_supported=%d, avx2_supported=%d, avx512_supported=%d)\n",
		            udec_backend_supported(UDecBackend::Avx) ? 1 : 0,
		            udec_backend_supported(UDecBackend::Sse42) ? 1 : 0,
		            udec_backend_supported(UDecBackend::Avx2) ? 1 : 0,
		            udec_backend_supported(UDecBackend::Avx512) ? 1 : 0);
		if (mm_bf16_a1 != 0) {
			size_t shown = 0;
			for (size_t i = 0; i < N && shown < 12; ++i) {
				if (bf16_sc[i] == bf16_a1[i]) continue;
				const int32_t tk = udec::conv::detail::udec2_to_tick(vals[i]);
				uint16_t directOut = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && defined(UDEC_ENABLE_AVX)
				if (udec_backend_supported(UDecBackend::Avx)) {
					const size_t base = (i / 4u) * 4u;
					alignas(16) int32_t tb[4] = {0, 0, 0, 0};
					uint16_t ob[4] = {0, 0, 0, 0};
					for (size_t k = 0; k < 4u && base + k < N; ++k) tb[k] = udec::conv::detail::udec2_to_tick(vals[base + k]);
					udec::conv::asm_kernels::ticks4_to_bf16_bits_avx_unguarded(tb, ob);
					directOut = ob[i - base];
				}
#endif
				std::printf("    [BF16 AVX diag #%zu] idx=%zu lane=%zu tick=%d scalar=0x%04X avx_batch=0x%04X avx_direct=0x%04X sse42=0x%04X\n",
				            shown, i, i & 3u, tk, bf16_sc[i], bf16_a1[i], directOut, bf16_s4[i]);
				++shown;
			}
		}
	}
	check(mm_fp64_s4 == 0 && mm_fp64_a1 == 0 && mm_fp64_a2 == 0 && mm_fp64_a5 == 0, "FP64 parity");
	check(mm_fp32_s4 == 0 && mm_fp32_a1 == 0 && mm_fp32_a2 == 0 && mm_fp32_a5 == 0, "FP32 parity");
	check(mm_bf16_s4 == 0 && mm_bf16_a1 == 0 && mm_bf16_a2 == 0 && mm_bf16_a5 == 0, "BF16 parity");
	check(mm_i8_s4   == 0 && mm_i8_a1   == 0 && mm_i8_a2   == 0 && mm_i8_a5   == 0, "INT8 parity");
	check(mm_i4_s4   == 0 && mm_i4_a1   == 0 && mm_i4_a2   == 0 && mm_i4_a5   == 0, "INT4 parity");
	check(mm_tr_s4   == 0 && mm_tr_a1   == 0 && mm_tr_a2   == 0 && mm_tr_a5   == 0, "Ternary parity");

	// Reverse parity: FP64 -> UDecimal<2,2> (including NaN, +/-Inf, +/-0, subnormals, overflow)
	std::vector<uint64_t> fp64_in = fp64_sc;
	fp64_in[0] = 0x7FF8000000000001ULL; // qNaN
	fp64_in[1] = 0x7FF0000000000000ULL; // +Inf
	fp64_in[2] = 0xFFF0000000000000ULL; // -Inf
	fp64_in[3] = 0x8000000000000000ULL; // -0.0
	fp64_in[4] = 0x0000000000000001ULL; // min subnormal
	fp64_in[5] = 0x4300000000000000ULL; // huge finite > MAX

	std::vector<UDecimal<2, 2>> rt_sc(N), rt_a2(N), rt_a5(N);
	udec_set_backend(UDecBackend::Scalar);
	fp64_bits_to_udec2_batch(fp64_in.data(), rt_sc.data(), N);
	udec_set_backend(UDecBackend::Avx2);
	fp64_bits_to_udec2_batch(fp64_in.data(), rt_a2.data(), N);
	udec_set_backend(UDecBackend::Avx512);
	fp64_bits_to_udec2_batch(fp64_in.data(), rt_a5.data(), N);

	size_t mm_rev_a2 = 0, mm_rev_a5 = 0;
	for (size_t i = 0; i < N; ++i) {
		if (std::memcmp(&rt_sc[i], &rt_a2[i], sizeof(UDecimal<2, 2>)) != 0) ++mm_rev_a2;
		if (std::memcmp(&rt_sc[i], &rt_a5[i], sizeof(UDecimal<2, 2>)) != 0) ++mm_rev_a5;
	}
	std::printf("    FP64->UDec2 (incl. NaN/Inf/-0/subnormal): AVX2=%zu  AVX512=%zu\n", mm_rev_a2, mm_rev_a5);
	check(mm_rev_a2 == 0 && mm_rev_a5 == 0, "FP64->UDec2 reverse parity");

	// ------------------------------------------------------------------------
	//  3. Throughput Benchmark (M elem/s) across Scalar / AVX2 / AVX-512
	// ------------------------------------------------------------------------
	const int iters = 10;
	std::printf("\n  Throughput Benchmark (N=%zu, %d iters, M elem/s):\n", N, iters);
	auto run_bench = [&](const char* name, auto fn) {
		udec_set_backend(UDecBackend::Scalar);
		const double sc = bench_m_elem_per_s(N, iters, fn);
		udec_set_backend(UDecBackend::Sse42);
		const double s4 = bench_m_elem_per_s(N, iters, fn);
		udec_set_backend(UDecBackend::Avx);
		const double a1 = bench_m_elem_per_s(N, iters, fn);
		udec_set_backend(UDecBackend::Avx2);
		const double a2 = bench_m_elem_per_s(N, iters, fn);
		udec_set_backend(UDecBackend::Avx512);
		const double a5 = bench_m_elem_per_s(N, iters, fn);
		std::printf("    %-14s | Scalar: %7.1f | SSE4.2: %7.1f | AVX: %7.1f | AVX2: %7.1f | AVX512: %7.1f M elem/s\n",
			name, sc, s4, a1, a2, a5);
	};

	run_bench("UDec2->FP64",    [&]() { udec2_to_fp64_bits_batch(vals.data(), fp64_a5.data(), N); });
	run_bench("FP64->UDec2",    [&]() { fp64_bits_to_udec2_batch(fp64_in.data(), rt_a5.data(), N); });
	run_bench("UDec2->FP32",    [&]() { udec2_to_fp32_bits_batch(vals.data(), fp32_a5.data(), N); });
	run_bench("UDec2->BF16",    [&]() { udec2_to_bf16_bits_batch(vals.data(), bf16_a5.data(), N); });
	run_bench("UDec2->INT8",    [&]() { udec2_to_int8_batch(vals.data(), i8_a5.data(), N); });
	run_bench("UDec2->INT4",    [&]() { udec2_to_int4_batch(vals.data(), i4_a5.data(), N); });
	run_bench("UDec2->Ternary", [&]() { udec2_to_ternary_batch(vals.data(), tr_a5.data(), N); });

	udec_set_backend(UDecBackend::Auto);
	std::printf("\nResult: %s (fails=%d)\n", fails == 0 ? "PASS" : "FAIL", fails);
	return fails == 0 ? 0 : 1;
}
