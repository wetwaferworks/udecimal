// test_uheaders.cpp
// Dedicated test suite for lightweight C-style AVX/CUDA headers:
// UTraits.h, UMemory.h, UMath.h, UAlgorithm.h, and UVector.h.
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

#include "UAlgorithm.h"
#include "UDecimal.h"
#include "UMath.h"
#include "UMemory.h"
#include "UTraits.h"
#include "UVector.h"
#include "UDecimal.h"
#include "UDecimalConv.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <string>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
	++g_checks;
	if (!cond) {
		++g_fails;
		std::printf("  [FAIL] %s\n", msg);
	}
}

void test_utraits() {
	static_assert(u_is_same_v<int, int>, "u_is_same int");
	static_assert(!u_is_same_v<int, long>, "u_is_same int vs long");
	static_assert(u_is_integral_v<uint8_t>, "u_is_integral uint8_t");
	static_assert(u_is_integral_v<const int32_t>, "u_is_integral const int32_t");
	static_assert(!u_is_integral_v<double>, "u_is_integral double false");
	static_assert(u_is_floating_point_v<double> && u_is_floating_point_v<float>, "u_is_floating_point");
	static_assert(u_is_signed_v<int32_t> && !u_is_signed_v<uint32_t>, "u_is_signed");
	static_assert(u_is_trivially_copyable_v<UDecimal<2, 2>>, "UDecimal<2,2> trivially copyable");
	static_assert(sizeof(UDecimal<2, 2>) == 5, "sizeof(UDecimal<2,2>) == 5");
	check(UTraits::maxSize() == SIZE_MAX, "UTraits::maxSize == SIZE_MAX");
	check(UTraits::maxI32() == INT32_MAX && UTraits::minI32() == INT32_MIN, "UTraits i32 bounds");
}

void test_umemory() {
	void* p64 = UMemory::alignedAlloc(513u, 64u);
	check(p64 != nullptr, "UMemory::alignedAlloc(513, 64) succeeds");
	check((reinterpret_cast<uintptr_t>(p64) & 63u) == 0u, "UMemory::alignedAlloc 64B aligned");
	UMemory::alignedFree(p64);

	check(UMemory::alignedAlloc(0u, 64u) == nullptr, "UMemory::alignedAlloc(0) returns nullptr");
	check(UMemory::alignedAlloc(64u, 48u) == nullptr, "UMemory::alignedAlloc non-pow2 returns nullptr");

	// Bulk copy/fill/zero/equal across AVX-512 (64B), AVX2 (32B), and tail lengths
	const size_t lengths[6] = { 0u, 1u, 31u, 64u, 129u, 1027u };
	for (size_t n : lengths) {
		UVector<uint8_t> a(n), b(n);
		for (size_t i = 0; i < n; ++i) a[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
		UMemory::copyBytes(b.data(), a.data(), n);
		check(UMemory::equalBytes(a.data(), b.data(), n), "UMemory copyBytes + equalBytes parity");
		if (n > 0u) {
			b[n - 1u] ^= 1u;
			check(!UMemory::equalBytes(a.data(), b.data(), n), "UMemory equalBytes detects tail mismatch");
			b[n - 1u] ^= 1u;
			b[0] ^= 1u;
			check(!UMemory::equalBytes(a.data(), b.data(), n), "UMemory equalBytes detects head mismatch");
		}
		UMemory::fillBytes(b.data(), 0xA5u, n);
		bool fillOk = true;
		for (size_t i = 0; i < n; ++i) if (b[i] != 0xA5u) fillOk = false;
		check(fillOk, "UMemory fillBytes sets all bytes");
		UMemory::zeroBytes(b.data(), n);
		bool zeroOk = true;
		for (size_t i = 0; i < n; ++i) if (b[i] != 0u) zeroOk = false;
		check(zeroOk, "UMemory zeroBytes clears all bytes");
	}
}

void test_umath() {
	// IEEE-754 bit classification (NaN, Inf, finite, subnormal, -0.0)
	const double nanD = std::numeric_limits<double>::quiet_NaN();
	const double infD = std::numeric_limits<double>::infinity();
	const double subD = std::numeric_limits<double>::denorm_min();
	const float nanF = std::numeric_limits<float>::quiet_NaN();
	const float infF = std::numeric_limits<float>::infinity();

	check(UMath::isNaN(nanD) && !UMath::isFinite(nanD) && !UMath::isInf(nanD), "UMath::isNaN(double)");
	check(UMath::isNaN(nanF) && !UMath::isFinite(nanF) && !UMath::isInf(nanF), "UMath::isNaN(float)");
	check(UMath::isInf(infD) && UMath::isInf(-infD) && !UMath::isFinite(infD), "UMath::isInf(double)");
	check(UMath::isInf(infF) && UMath::isInf(-infF) && !UMath::isFinite(infF), "UMath::isInf(float)");
	check(UMath::isFinite(0.0) && UMath::isFinite(subD) && UMath::isFinite(-subD), "UMath::isFinite(subnormal)");
	check(UMath::signBit(-0.0) && !UMath::signBit(0.0), "UMath::signBit(-0.0)");
	check(UMath::fabs(-42.5) == 42.5 && !UMath::signBit(UMath::fabs(-0.0)), "UMath::fabs(double)");
	check(UMath::fabs(-3.25f) == 3.25f, "UMath::fabs(float)");

	// trunc / floor / ceil / rintRne
	const double samples[] = { -3.5, -2.5, -1.5, -0.5, -0.25, -0.0, 0.0, 0.25, 0.5, 1.5, 2.5, 3.5, 1e16 + 0.0 };
	for (double x : samples) {
		check(UMath::trunc(x) == std::trunc(x), "UMath::trunc matches std::trunc");
		check(UMath::floor(x) == std::floor(x), "UMath::floor matches std::floor");
		check(UMath::ceil(x) == std::ceil(x), "UMath::ceil matches std::ceil");
		check(UMath::rintRne(x) == std::nearbyint(x), "UMath::rintRne matches RNE");
	}
	check(UMath::rintRne(0.5) == 0.0 && UMath::rintRne(1.5) == 2.0 && UMath::rintRne(2.5) == 2.0,
	      "UMath::rintRne ties-to-even");
	check(UMath::sqrt(9.0) == 3.0 && UMath::sqrt(2.0) == std::sqrt(2.0), "UMath::sqrt parity");
	check(UMath::clz32(1u) == 31 && UMath::clz32(0u) == 32, "UMath::clz32");
	check(UMath::clz64(1ULL) == 63 && UMath::clz64(0ULL) == 64, "UMath::clz64");
	check(UMath::ctz64(8ULL) == 3 && UMath::ctz64(0ULL) == 64, "UMath::ctz64");
	check(UMath::popcnt64(0xF0F00F0FULL) == 16, "UMath::popcnt64");

	// AVX-512 / AVX2 batch parity vs scalar (N = 37 covers 16-wide, 8-wide, 4-wide, and tails)
	constexpr size_t N = 37u;
	UVector<int32_t> iIn(N), iOut(N);
	for (size_t i = 0; i < N; ++i) iIn[i] = static_cast<int32_t>(i) * 7 - 120;
	UMath::absBatchI32(iIn.data(), iOut.data(), N);
	bool absI32Ok = true;
	for (size_t i = 0; i < N; ++i) if (iOut[i] != UMath::absI32(iIn[i])) absI32Ok = false;
	check(absI32Ok, "UMath::absBatchI32 SIMD vs scalar parity");

	UMath::clampBatchI32(iIn.data(), iOut.data(), N, -50, 50);
	bool clampI32Ok = true;
	for (size_t i = 0; i < N; ++i) if (iOut[i] != UMath::clamp(iIn[i], -50, 50)) clampI32Ok = false;
	check(clampI32Ok, "UMath::clampBatchI32 SIMD vs scalar parity");

	UVector<double> da(N), db(N), dc(N), dout(N);
	for (size_t i = 0; i < N; ++i) {
		da[i] = (static_cast<double>(i) - 18.0) * 0.5;
		db[i] = 1.25 + static_cast<double>(i) * 0.1;
		dc[i] = -3.5 + static_cast<double>(i) * 0.25;
	}
	UMath::absBatchF64(da.data(), dout.data(), N);
	bool absF64Ok = true;
	for (size_t i = 0; i < N; ++i) if (dout[i] != UMath::fabs(da[i])) absF64Ok = false;
	check(absF64Ok, "UMath::absBatchF64 SIMD vs scalar parity");

	UMath::fmaBatchF64(da.data(), db.data(), dc.data(), dout.data(), N);
	bool fmaOk = true;
	for (size_t i = 0; i < N; ++i) {
		const double ref = std::fma(da[i], db[i], dc[i]);
		if (UMath::doubleToBits(dout[i]) != UMath::doubleToBits(ref)) fmaOk = false;
	}
	check(fmaOk, "UMath::fmaBatchF64 exact parity vs std::fma");

	for (size_t i = 0; i < N; ++i) da[i] = static_cast<double>(i) * 2.25;
	UMath::sqrtBatchF64(da.data(), dout.data(), N);
	bool sqrtOk = true;
	for (size_t i = 0; i < N; ++i) if (dout[i] != UMath::sqrt(da[i])) sqrtOk = false;
	check(sqrtOk, "UMath::sqrtBatchF64 SIMD vs scalar parity");

	for (size_t i = 0; i < N; ++i) da[i] = (static_cast<double>(i) - 18.0) * 0.5;
	UMath::roundRneBatchF64(da.data(), dout.data(), N);
	bool rndOk = true;
	for (size_t i = 0; i < N; ++i) if (dout[i] != UMath::rintRne(da[i])) rndOk = false;
	check(rndOk, "UMath::roundRneBatchF64 SIMD vs scalar parity");
}

void test_ualgorithm() {
	constexpr size_t N = 53u;
	UVector<int32_t> v(N);
	UAlgorithm::fill(v.begin(), v.end(), -77);
	bool fillOk = true;
	for (size_t i = 0; i < N; ++i) if (v[i] != -77) fillOk = false;
	check(fillOk, "UAlgorithm::fill int32 SIMD path");

	int64_t expectedSum = 0;
	int32_t expectedMin = INT32_MAX;
	int32_t expectedMax = INT32_MIN;
	for (size_t i = 0; i < N; ++i) {
		const int32_t val = static_cast<int32_t>((i * 31u) % 97u) - 48;
		v[i] = val;
		expectedSum += val;
		if (val < expectedMin) expectedMin = val;
		if (val > expectedMax) expectedMax = val;
	}
	check(UAlgorithm::sumI32(v.data(), N) == expectedSum, "UAlgorithm::sumI32 SIMD parity");
	check(UAlgorithm::minElementI32(v.data(), N) == expectedMin, "UAlgorithm::minElementI32 SIMD parity");
	check(UAlgorithm::maxElementI32(v.data(), N) == expectedMax, "UAlgorithm::maxElementI32 SIMD parity");

	UVector<int32_t> sorted = v;
	UAlgorithm::sort(sorted.begin(), sorted.end());
	bool isSorted = true;
	for (size_t i = 1; i < N; ++i) if (sorted[i] < sorted[i - 1u]) isSorted = false;
	check(isSorted, "UAlgorithm::sort ascending order");
	check(UAlgorithm::sumI32(sorted.data(), N) == expectedSum, "UAlgorithm::sort preserves elements");

	const int32_t* lb = UAlgorithm::lowerBound(sorted.begin(), sorted.end(), 0);
	const int32_t* ub = UAlgorithm::upperBound(sorted.begin(), sorted.end(), 0);
	check(lb <= ub && (lb == sorted.end() || *lb >= 0) && (ub == sorted.end() || *ub > 0),
	      "UAlgorithm::lowerBound / upperBound");

	UAlgorithm::reverse(sorted.begin(), sorted.end());
	check(sorted.front() == expectedMax && sorted.back() == expectedMin, "UAlgorithm::reverse");
}

void test_uvector() {
	UVector<int32_t> a;
	check(a.empty() && a.size() == 0u, "UVector default empty");
	for (int32_t i = 0; i < 100; ++i) a.push_back(i * 3);
	check(a.size() == 100u && a[0] == 0 && a[99] == 297, "UVector push_back growth");
	check((reinterpret_cast<uintptr_t>(a.data()) & 63u) == 0u, "UVector 64-byte SIMD alignment");

	// Self-aliasing push_back during growth
	a.reserve(a.size());
	const int32_t firstVal = a[0];
	a.push_back(a[0]);
	check(a.back() == firstVal, "UVector push_back self-alias safe");

	// Copy, move, USpan
	UVector<int32_t> b(a);
	check(b == a, "UVector copy ctor + operator==");
	USpan<const int32_t> sp = b.span();
	check(sp.size() == b.size() && sp[50] == b[50], "USpan view");
	UVector<int32_t> c(u_move(b));
	check(b.empty() && c == a, "UVector move ctor resets source");

	// Non-trivial element type (std::string)
	UVector<std::string> sv;
	sv.push_back("alpha");
	sv.push_back("beta");
	sv.resize(5, "gamma");
	check(sv.size() == 5u && sv[0] == "alpha" && sv[1] == "beta" && sv[4] == "gamma",
	      "UVector non-trivial type support");
	sv.pop_back();
	check(sv.size() == 4u, "UVector pop_back");

	// Out-of-range check
	bool threw = false;
	try { (void)sv.at(99); } catch (const std::out_of_range&) { threw = true; }
	check(threw, "UVector::at throws std::out_of_range");
}

} // namespace

void test_sse42_avx_runtime_parity() {
	const size_t N = 257;
	UVector<UDecimal<2, 2>> a(N), b(N), refAdd(N), refSub(N), refMul(N), refDiv(N);
	UVector<UDecimal<2, 2>> gotAdd(N), gotSub(N), gotMul(N), gotDiv(N);
	UVector<int32_t> refTicks(N), gotTicks(N);
	UVector<uint32_t> fp32In(N);
	UVector<UDecimal<2, 2>> refFp32(N), gotFp32(N);

	for (size_t i = 0; i < N; ++i) {
		const int32_t ta = static_cast<int32_t>((static_cast<int64_t>(i) * 777777 - 50000000) % 99999999);
		const int32_t tb = (i % 19 == 0) ? 0 : static_cast<int32_t>((static_cast<int64_t>(i) * 333333 - 25000000) % 99999999);
		a[i] = udec_conv::detail::tick_to_udec2(ta);
		b[i] = udec_conv::detail::tick_to_udec2(tb);
		const float fv = static_cast<float>(ta) / 10000.0f;
		fp32In[i] = UMath::floatToBits(fv);
	}
	// Edge cases: max, min, div by zero, midpoint ties, NaN, +/-Inf, -0.0
	a[0] = UDecimal<2, 2>("9999.9999"); b[0] = UDecimal<2, 2>("9999.9999");
	a[1] = UDecimal<2, 2>("-9999.9999"); b[1] = UDecimal<2, 2>("9999.9999");
	a[2] = UDecimal<2, 2>("1.0005"); b[2] = UDecimal<2, 2>("2.0000");
	a[3] = UDecimal<2, 2>("0.0000"); b[3] = UDecimal<2, 2>("0.0000");
	fp32In[0] = 0x7FC00000u; // qNaN
	fp32In[1] = 0x7F800000u; // +Inf
	fp32In[2] = 0xFF800000u; // -Inf
	fp32In[3] = 0x80000000u; // -0.0

	const UDecBackend prev = udec_get_backend();
	udec_set_backend(UDecBackend::Scalar);
	udec2_to_ticks_batch(a.data(), refTicks.data(), N);
	udec2_add_batch(a.data(), b.data(), refAdd.data(), N);
	udec2_sub_batch(a.data(), b.data(), refSub.data(), N);
	udec2_mul_batch(a.data(), b.data(), refMul.data(), N);
	udec2_div_batch(a.data(), b.data(), refDiv.data(), N);
	udec_conv::fp32_bits_to_udec2_batch(fp32In.data(), refFp32.data(), N);

	const UDecBackend candidates[4] = {
		UDecBackend::Sse42, UDecBackend::Avx, UDecBackend::Avx2, UDecBackend::Avx512
	};
	for (UDecBackend bk : candidates) {
		udec_set_backend(bk);
		udec2_to_ticks_batch(a.data(), gotTicks.data(), N);
		udec2_add_batch(a.data(), b.data(), gotAdd.data(), N);
		udec2_sub_batch(a.data(), b.data(), gotSub.data(), N);
		udec2_mul_batch(a.data(), b.data(), gotMul.data(), N);
		udec2_div_batch(a.data(), b.data(), gotDiv.data(), N);
		udec_conv::fp32_bits_to_udec2_batch(fp32In.data(), gotFp32.data(), N);

		check(UMemory::equalBytes(refTicks.data(), gotTicks.data(), N * sizeof(int32_t)), "to_ticks parity");
		check(UMemory::equalBytes(refAdd.data(), gotAdd.data(), N * sizeof(UDecimal<2, 2>)), "add_batch parity");
		check(UMemory::equalBytes(refSub.data(), gotSub.data(), N * sizeof(UDecimal<2, 2>)), "sub_batch parity");
		check(UMemory::equalBytes(refMul.data(), gotMul.data(), N * sizeof(UDecimal<2, 2>)), "mul_batch parity");
		check(UMemory::equalBytes(refDiv.data(), gotDiv.data(), N * sizeof(UDecimal<2, 2>)), "div_batch parity");
		check(UMemory::equalBytes(refFp32.data(), gotFp32.data(), N * sizeof(UDecimal<2, 2>)), "fp32_to_udec2 parity");
	}
	udec_set_backend(prev);
}

// fmaBatchF64 must return the fused, single-rounding result bit for bit on
// every backend rung (N1): hardware FMA rungs and the exact software core
// behind the AVX / SSE4.2 / scalar rungs alike. NaN results are compared by
// class only (payloads of invalid-operation NaNs are not part of the
// contract); everything else must match std::fma exactly.
bool fmaSameResult(double x, double y) {
	if (std::isnan(x) || std::isnan(y)) return std::isnan(x) && std::isnan(y);
	return UMath::doubleToBits(x) == UMath::doubleToBits(y);
}

void test_umath_fma_cross_rung() {
	// Directed edge cases first: fused-only rescues, exact cancellation,
	// subnormal products, RNE ties, signed zeros, overflow.
	struct Triple { double a, b, c; };
	const Triple directed[] = {
		{1.0 + 0x1p-52, 1.0 + 0x1p-52, -(1.0 + 0x1p-51)}, // product residue 2^-104 survives only fused
		{0x1.8p1023, 2.0, -0x1.8p1023},                    // unfused overflows to Inf; fused stays finite
		{3.0, 2.0, -6.0},                                 // exact cancellation -> +0
		{1.0 + 0x1p-52, 1.0, 0x1p-53},                    // tie between neighbours -> even
		{0x1p-600, 0x1p-500, 0x1p-1074},                  // product underflows; c is the min subnormal
		{0x1p-537, 0x1p-537, 0.0},                        // product is exactly the min subnormal
		{0.0, 5.0, -0.0},                                 // (+0) + (-0) -> +0
		{-0.0, 5.0, -0.0},                                // (-0) + (-0) -> -0
		{1e308, 10.0, 0.0},                               // overflow -> +Inf
		{-1e308, 10.0, -0.0},                             // overflow -> -Inf
		{std::numeric_limits<double>::infinity(), 2.0, 1.0},   // Inf product
		{std::numeric_limits<double>::infinity(), 0.0, 1.0},   // Inf * 0 -> NaN
		{std::numeric_limits<double>::infinity(), 2.0,
		 -std::numeric_limits<double>::infinity()},            // Inf - Inf -> NaN
	};
	constexpr size_t D = sizeof(directed) / sizeof(directed[0]);
	// Randomized triples: wild bit patterns, near-cancellation, clustered exponents.
	constexpr size_t R = 8192;
	const size_t M = D + R;
	UVector<double> ta(M), tb(M), tc(M), ref(M), out(M);
	for (size_t i = 0; i < D; ++i) { ta[i] = directed[i].a; tb[i] = directed[i].b; tc[i] = directed[i].c; }
	uint64_t rng = 0x5EED4B0120261227ULL;
	auto nextBits = [&rng]() {
		rng += 0x9E3779B97F4A7C15ULL;
		uint64_t z = rng;
		z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
		z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
		return z ^ (z >> 31);
	};
	auto finiteFromBits = [&nextBits]() {
		for (;;) {
			const uint64_t bits = nextBits();
			if (((bits >> 52) & 0x7FFULL) != 0x7FFULL) return UMath::bitsToDouble(bits);
		}
	};
	for (size_t i = D; i < M; ++i) {
		const size_t kind = i % 3;
		if (kind == 0) {
			ta[i] = finiteFromBits(); tb[i] = finiteFromBits(); tc[i] = finiteFromBits();
		} else if (kind == 1) {
			ta[i] = finiteFromBits(); tb[i] = finiteFromBits();
			const double p = ta[i] * tb[i];
			if (std::isfinite(p)) {
				uint64_t pb = UMath::doubleToBits(p);
				pb += static_cast<uint64_t>(static_cast<int64_t>(nextBits() % 9) - 4);
				const double pc = UMath::bitsToDouble(pb);
				tc[i] = std::isfinite(pc) ? -pc : 0.0;
			} else {
				tc[i] = finiteFromBits();
			}
		} else {
			auto clustered = [&nextBits]() {
				const uint64_t mant = nextBits() & 0x000FFFFFFFFFFFFFULL;
				const uint64_t exp = 1000 + (nextBits() % 47); // exponents within +/-23 of 1023
				const uint64_t sign = (nextBits() & 1ULL) << 63;
				return UMath::bitsToDouble(sign | (exp << 52) | mant);
			};
			ta[i] = clustered(); tb[i] = clustered(); tc[i] = clustered();
		}
	}
	for (size_t i = 0; i < M; ++i) ref[i] = std::fma(ta[i], tb[i], tc[i]);
	auto runAndCompare = [&](const char* name, auto&& kernel) {
		kernel(ta.data(), tb.data(), tc.data(), out.data(), M);
		bool ok = true;
		for (size_t i = 0; i < M; ++i) if (!fmaSameResult(out[i], ref[i])) ok = false;
		check(ok, name);
	};
	runAndCompare("fma exact core vs std::fma (bit-exact)", [](const double* a, const double* b, const double* c, double* o, size_t n) {
		for (size_t i = 0; i < n; ++i) o[i] = u_math_detail::fma_exact(a[i], b[i], c[i]);
	});
	runAndCompare("fma dispatch vs std::fma (bit-exact)", [](const double* a, const double* b, const double* c, double* o, size_t n) {
		UMath::fmaBatchF64(a, b, c, o, n);
	});
#if U_MATH_HAS_AVX512
	if (u_mem_detail::has_avx512())
		runAndCompare("fma avx512 kernel vs std::fma (bit-exact)", [](const double* a, const double* b, const double* c, double* o, size_t n) {
			u_math_detail::fma_batch_f64_avx512(a, b, c, o, n);
		});
#endif
#if U_MATH_HAS_AVX2
	if (u_mem_detail::has_avx2_fma())
		runAndCompare("fma avx2 kernel vs std::fma (bit-exact)", [](const double* a, const double* b, const double* c, double* o, size_t n) {
			u_math_detail::fma_batch_f64_avx2(a, b, c, o, n);
		});
#endif
#if U_MATH_HAS_AVX
	if (u_mem_detail::has_avx())
		runAndCompare("fma avx kernel vs std::fma (bit-exact)", [](const double* a, const double* b, const double* c, double* o, size_t n) {
			u_math_detail::fma_batch_f64_avx(a, b, c, o, n);
		});
#endif
#if U_MATH_HAS_SSE42
	if (u_mem_detail::has_sse42())
		runAndCompare("fma sse42 kernel vs std::fma (bit-exact)", [](const double* a, const double* b, const double* c, double* o, size_t n) {
			u_math_detail::fma_batch_f64_sse42(a, b, c, o, n);
		});
#endif
}

int main() {
	test_utraits();
	test_umemory();
	test_umath();
	test_umath_fma_cross_rung();
	test_ualgorithm();
	test_uvector();
	test_sse42_avx_runtime_parity();
	std::printf("udecimal_test_uheaders: %s (checks=%d fails=%d)\n",
	            (g_fails == 0) ? "PASS" : "FAIL", g_checks, g_fails);
	return (g_fails == 0) ? 0 : 1;
}
