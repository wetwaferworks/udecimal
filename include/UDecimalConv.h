// UDecimalConv.h
// Unified zero-cast bit-exact LLM & IEEE-754 format converter for UDecimal<L, R>.
// Combines:
//   - udec_conv:    10 bidirectional LLM formats for UDecimal<2, 2> with
//                   pure-integer 128-bit scalar reference + x86-64 AT&T inline-asm
//                   AVX-512 ({rn-sae} + pure-integer vpmuludq INT8/INT4) and
//                   MXCSR-guarded AVX2 batch kernels (100% fesetround-independent).
//                   INT8/INT4 use symmetric LLM quantization ([-127, +127] /
//                   [-7, +7], returning signed int8_t).
//   - udec_bitconv: Generic zero-cast UDecimal<L, R> (L + R <= 64) bit-level
//                   converters for FP64, FP32, BF16, FP16, FP8 (E4M3FN & E5M2),
//                   FP4 (OCP MX E2M1), INT8, INT4, and 1.58-bit Ternary.
//                   Host & CUDA (__CUDA_ARCH__) safe; reuses udec_detail::BigUInt.
//                   INT8/INT4 use asymmetric two's-complement quantization
//                   ([-128, +127] / [-8, +7], with toInt4 returning raw low-nibble uint8_t).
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
//
// Format Converter Credits:
//   - Idea: Jaydee Wetwork (direct integer bit-level packing, zero compiler float casts)
//   - 10-format UDecimal<2,2> engine & AVX-512/AVX2 inline asm: Master Chief
//   - Pure-integer AVX-512 vpmuludq INT8/INT4 reciprocal kernel: Commander Keyes
//   - Generic UDecimal<L,R> BigUInt bit-level converters: Seven & Kelly
//   - BF16 fixture triage (3 double-rounding + 2 >2^24 + 1 reciprocal): Gizmo & Keyes
//   - Integration, MSVC portability & MXCSR rounding-mode guards: Cortana

#ifndef UDECIMAL_INCLUDE_UDECIMAL_CONV_H_
#define UDECIMAL_INCLUDE_UDECIMAL_CONV_H_

#include "UDecimal.h"

#include "UMath.h"
#include "UMemory.h"
#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_AMD64) || defined(_M_ARM64))
#  include <intrin.h>
#endif

#if defined(__CUDACC__)
#  define UDEC_CONV_HD __host__ __device__
#else
#  define UDEC_CONV_HD
#endif

namespace udec_conv {

inline constexpr int32_t UDEC2_MAX_TICK = 99999999;
inline constexpr int32_t UDEC2_MIN_TICK = -99999999;

// ----------------------------------------------------------------------------
//  Conversion status flags (for special-value / saturation tracking)
// ----------------------------------------------------------------------------
enum class ConvStatus : uint8_t {
	Exact       = 0,
	Rounded     = 1,
	Underflow   = 2,
	Overflow    = 3,
	Subnormal   = 4,
	SpecialNaN  = 5,
	SpecialInf  = 6
};

// ============================================================================
//  1. Pure-Integer Bit-Exact Scalar Core (ZERO float/double casts)
// ============================================================================
//  Converts a signed rational (neg, num / den) with num >= 0, den > 0
//  into any IEEE-754-like binary floating-point bit pattern:
//    - EXP_BITS: exponent field width
//    - MANT_BITS: explicit mantissa width
//    - EXP_BIAS: exponent bias
//    - HAS_INF: true for IEEE-754 (FP64/FP32/BF16/FP16/FP8-E5M2),
//               false for OCP E4M3FN and E2M1 (finite saturation)
//    - MAX_FINITE_EXP_FIELD: max biased exponent for finite values
//    - MAX_FINITE_MANT: max mantissa at MAX_FINITE_EXP_FIELD
//
//  Uses exact 128-bit integer arithmetic (__uint128_t on GCC/Clang) so
//  guard, round, and sticky bits are 100% exact -> single-rounded RNE!
// ============================================================================
namespace detail {

// Portable clz64 (GCC/Clang builtin, MSVC _BitScanReverse64, or C++17 fallback)
inline int clz64(uint64_t x) noexcept {
	if (x == 0u) return 64;
#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_AMD64) || defined(_M_ARM64))
	unsigned long idx = 0;
	_BitScanReverse64(&idx, x);
	return 63 - static_cast<int>(idx);
#elif defined(__GNUC__) || defined(__clang__)
	return __builtin_clzll(x);
#else
	int n = 0;
	if ((x & 0xFFFFFFFF00000000ULL) == 0ULL) { n += 32; x <<= 32; }
	if ((x & 0xFFFF000000000000ULL) == 0ULL) { n += 16; x <<= 16; }
	if ((x & 0xFF00000000000000ULL) == 0ULL) { n += 8;  x <<= 8;  }
	if ((x & 0xF000000000000000ULL) == 0ULL) { n += 4;  x <<= 4;  }
	if ((x & 0xC000000000000000ULL) == 0ULL) { n += 2;  x <<= 2;  }
	if ((x & 0x8000000000000000ULL) == 0ULL) { n += 1; }
	return n;
#endif
}

#if defined(__SIZEOF_INT128__)
using u128 = __uint128_t;

inline int ilog2_u128(u128 x) noexcept {
	const uint64_t hi = static_cast<uint64_t>(x >> 64);
	if (hi != 0u) return 64 + (63 - clz64(hi));
	return 63 - clz64(static_cast<uint64_t>(x));
}
inline bool u128_is_zero(u128 x) noexcept { return x == 0; }
inline uint64_t u128_lo(u128 x) noexcept { return static_cast<uint64_t>(x); }
inline u128 u128_from_u64(uint64_t v) noexcept { return static_cast<u128>(v); }
inline u128 u128_mul_u64(uint64_t a, uint64_t b) noexcept { return static_cast<u128>(a) * static_cast<u128>(b); }
inline u128 u128_shl(u128 x, int s) noexcept { return (s <= 0) ? x : ((s >= 128) ? u128_from_u64(0u) : (x << s)); }
inline u128 u128_shr(u128 x, int s) noexcept { return (s <= 0) ? x : ((s >= 128) ? u128_from_u64(0u) : (x >> s)); }
inline void u128_divmod(u128 n, u128 d, u128& q, u128& r) noexcept { q = n / d; r = n % d; }
#else
// Portable C++17 128-bit unsigned integer fallback (MSVC / 32-bit safe, zero warnings).
struct u128 {
	uint64_t hi{0};
	uint64_t lo{0};

	constexpr u128() noexcept = default;
	constexpr u128(uint64_t v) noexcept : hi(0), lo(v) {}
	constexpr u128(uint64_t h, uint64_t l) noexcept : hi(h), lo(l) {}

	explicit constexpr operator uint64_t() const noexcept { return lo; }
	constexpr bool operator==(const u128& o) const noexcept { return hi == o.hi && lo == o.lo; }
	constexpr bool operator!=(const u128& o) const noexcept { return !(*this == o); }
	constexpr bool operator<(const u128& o) const noexcept { return (hi < o.hi) || (hi == o.hi && lo < o.lo); }
	constexpr bool operator>=(const u128& o) const noexcept { return !(*this < o); }
	constexpr bool operator>(const u128& o) const noexcept { return o < *this; }

	constexpr u128 operator&(const u128& o) const noexcept { return u128{hi & o.hi, lo & o.lo}; }
	constexpr u128 operator-(const u128& o) const noexcept {
		return u128{hi - o.hi - ((lo < o.lo) ? 1ULL : 0ULL), lo - o.lo};
	}
	u128& operator++() noexcept {
		++lo;
		if (lo == 0ULL) ++hi;
		return *this;
	}
	constexpr u128 operator<<(int s) const noexcept {
		if (s <= 0) return *this;
		if (s >= 128) return u128{0, 0};
		if (s >= 64) return u128{lo << (s - 64), 0};
		return u128{(hi << s) | (lo >> (64 - s)), lo << s};
	}
	constexpr u128 operator>>(int s) const noexcept {
		if (s <= 0) return *this;
		if (s >= 128) return u128{0, 0};
		if (s >= 64) return u128{0, hi >> (s - 64)};
		return u128{hi >> s, (lo >> s) | (hi << (64 - s))};
	}
};

inline int ilog2_u128(u128 x) noexcept {
	if (x.hi != 0u) return 64 + (63 - clz64(x.hi));
	return 63 - clz64(x.lo);
}
inline bool u128_is_zero(u128 x) noexcept { return x.hi == 0u && x.lo == 0u; }
inline uint64_t u128_lo(u128 x) noexcept { return x.lo; }
inline u128 u128_from_u64(uint64_t v) noexcept { return u128{0, v}; }
inline u128 u128_mul_u64(uint64_t a, uint64_t b) noexcept {
#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_AMD64))
	unsigned __int64 hi = 0;
	const unsigned __int64 lo = _umul128(a, b, &hi);
	return u128{static_cast<uint64_t>(hi), static_cast<uint64_t>(lo)};
#else
	const uint64_t a0 = a & 0xFFFFFFFFULL, a1 = a >> 32;
	const uint64_t b0 = b & 0xFFFFFFFFULL, b1 = b >> 32;
	const uint64_t p00 = a0 * b0;
	const uint64_t p01 = a0 * b1;
	const uint64_t p10 = a1 * b0;
	const uint64_t p11 = a1 * b1;
	const uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
	const uint64_t lo = (p00 & 0xFFFFFFFFULL) | (mid << 32);
	const uint64_t hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
	return u128{hi, lo};
#endif
}
inline u128 u128_shl(u128 x, int s) noexcept { return (s <= 0) ? x : ((s >= 128) ? u128_from_u64(0u) : (x << s)); }
inline u128 u128_shr(u128 x, int s) noexcept { return (s <= 0) ? x : ((s >= 128) ? u128_from_u64(0u) : (x >> s)); }
// Portable 128-bit unsigned divmod. Handles d >= 2^127 directly (avoiding r << 1 overflow
// in the restoring loop, which requires d < 2^127).
inline void u128_divmod(u128 n, u128 d, u128& q, u128& r) noexcept {
	q = u128{0, 0};
	r = u128{0, 0};
	if (u128_is_zero(d)) return;
	if (n < d) { r = n; return; }
	if ((d.hi >> 63) != 0ULL) { q = u128{0, 1}; r = n - d; return; }
	const int top = ilog2_u128(n);
	for (int i = top; i >= 0; --i) {
		r = r << 1;
		const uint64_t bit = (i >= 64) ? ((n.hi >> (i - 64)) & 1ULL) : ((n.lo >> i) & 1ULL);
		r.lo |= bit;
		if (r >= d) {
			r = r - d;
			if (i >= 64) q.hi |= (uint64_t{1} << (i - 64));
			else q.lo |= (uint64_t{1} << i);
		}
	}
}
#endif

// Compute exact RNE binary float bits for rational (-1)^neg * (num / den),
// where num < 2^64 and den < 2^64 (e.g., UDecimal<2,2> tick / 10000, or
// wider UDecimal ticks / 10^(2*R)).
template <
	int EXP_BITS,
	int MANT_BITS,
	int EXP_BIAS,
	bool HAS_INF,
	uint64_t MAX_FINITE_EXP_FIELD,
	uint64_t MAX_FINITE_MANT>
inline uint64_t rational_to_ieee_bits(
	bool neg, uint64_t num, uint64_t den, ConvStatus* st = nullptr) noexcept
{
	const uint64_t signBit = neg ? (uint64_t{1} << (EXP_BITS + MANT_BITS)) : uint64_t{0};
	if (num == 0) {
		if (st) *st = ConvStatus::Exact;
		return signBit; // note: UDecimal canonicalizes -0 to +0, neg is false
	}

	// Find unbiased exponent e such that 2^e <= num/den < 2^(e+1).
	// Start with estimate from bit-lengths:
	const int bn = 63 - clz64(num);
	const int bd = 63 - clz64(den);
	int e = bn - bd;

	// Verify exact bracket: compare num vs den * 2^e
	// Shift whichever side needs positive shift into u128.
	auto ge_pow2 = [&](int k) -> bool {
		if (k >= 0) {
			if (k >= 64) return false;
			return u128_from_u64(num) >= u128_shl(u128_from_u64(den), k);
		} else {
			const int nk = -k;
			if (nk >= 64) return true;
			return u128_shl(u128_from_u64(num), nk) >= u128_from_u64(den);
		}
	};

	if (!ge_pow2(e)) {
		--e;
	} else if (ge_pow2(e + 1)) {
		++e;
	}

	const int minNormalExp = 1 - EXP_BIAS;
	const int maxNormalExp = static_cast<int>(MAX_FINITE_EXP_FIELD) - EXP_BIAS;

	// Helper: exact division of (num * 2^shift) by den, returning (quot, exactRemZero, cmpHalf)
	// where cmpHalf is <0 if rem < den/2, ==0 if rem == den/2, >0 if rem > den/2.
	auto div_scaled = [&](int shift, uint64_t& qOut, int& cmpHalfOut, bool& exactOut) noexcept {
		if (shift >= 0) {
			// Need (num << shift) / den.
			// Domain: callers pass num, den < 2^64 with value >= 1e-4, keeping normal-path shifts <= 63
			// and subnormal shifts in range for FP16/FP8 (u128_shl returns 0 for s >= 128 on all targets).
			const u128 N = u128_shl(u128_from_u64(num), shift);
			const u128 D = u128_from_u64(den);
			u128 Q{}, R{};
			u128_divmod(N, D, Q, R);
			qOut = u128_lo(Q);
			exactOut = u128_is_zero(R);
			const u128 R2 = u128_shl(R, 1);
			cmpHalfOut = (R2 < D) ? -1 : ((R2 == D) ? 0 : 1);
		} else {
			// Need num / (den << (-shift)).
			const int rsh = -shift;
			if (rsh >= 127) {
				qOut = 0;
				exactOut = false;
				cmpHalfOut = -1;
				return;
			}
			const u128 D = u128_shl(u128_from_u64(den), rsh);
			const u128 N = u128_from_u64(num);
			u128 Q{}, R{};
			u128_divmod(N, D, Q, R);
			qOut = u128_lo(Q);
			exactOut = u128_is_zero(R);
			const u128 R2 = u128_shl(R, 1);
			cmpHalfOut = (R2 < D) ? -1 : ((R2 == D) ? 0 : 1);
		}
	};

	uint64_t expField = 0;
	uint64_t mantField = 0;
	bool exact = true;

	if (e < minNormalExp) {
		// Subnormal or underflow to zero: value = mant * 2^(minNormalExp - MANT_BITS)
		const int shift = MANT_BITS - minNormalExp;
		uint64_t q = 0;
		int cmpHalf = -1;
		div_scaled(shift, q, cmpHalf, exact);
		// Round to nearest, ties to even:
		if (cmpHalf > 0 || (cmpHalf == 0 && (q & 1u) != 0)) {
			++q;
		}
		if (q == 0) {
			if (st) *st = ConvStatus::Underflow;
			return signBit;
		}
		if (q == (uint64_t{1} << MANT_BITS)) {
			// Rounded up into smallest normal
			expField = 1;
			mantField = 0;
			if (st) *st = ConvStatus::Rounded;
		} else {
			expField = 0;
			mantField = q;
			if (st) *st = ConvStatus::Subnormal;
		}
		return signBit | (expField << MANT_BITS) | mantField;
	}

	// Normal number: significand in [2^MANT_BITS, 2^(MANT_BITS+1) - 1]
	const int shift = MANT_BITS - e;
	uint64_t q = 0;
	int cmpHalf = -1;
	div_scaled(shift, q, cmpHalf, exact);

	// RNE rounding
	if (cmpHalf > 0 || (cmpHalf == 0 && (q & 1u) != 0)) {
		++q;
		if (q == (uint64_t{1} << (MANT_BITS + 1))) {
			q >>= 1;
			++e;
		}
	}

	// Check overflow
	const uint64_t mantMask = (uint64_t{1} << MANT_BITS) - 1;
	const uint64_t biased = static_cast<uint64_t>(e + EXP_BIAS);
	const uint64_t mant = q & mantMask;

	if (e > maxNormalExp || (biased == MAX_FINITE_EXP_FIELD && mant > MAX_FINITE_MANT)) {
		if (st) *st = ConvStatus::Overflow;
		if constexpr (HAS_INF) {
			const uint64_t infExp = (uint64_t{1} << EXP_BITS) - 1;
			return signBit | (infExp << MANT_BITS);
		} else {
			// Saturate to max finite (OCP E4M3FN / FP4 E2M1)
			return signBit | (MAX_FINITE_EXP_FIELD << MANT_BITS) | MAX_FINITE_MANT;
		}
	}

	if (st) *st = exact ? ConvStatus::Exact : ConvStatus::Rounded;
	return signBit | (biased << MANT_BITS) | mant;
}

// Pure-integer conversion of unpacked IEEE-754-like binary float
//   value = (-1)^neg * sig * 2^exp2
// into signed UDecimal<2, 2> tick (units of 10^-4), exact RNE, clamped to
// [UDEC2_MIN_TICK, UDEC2_MAX_TICK]. Zero float/double instructions!
inline int32_t dyadic_to_udec2_tick(
	bool neg, uint64_t sig, int exp2, ConvStatus* st = nullptr) noexcept
{
	if (sig == 0) {
		if (st) *st = ConvStatus::Exact;
		return 0;
	}

	// We want rounded-to-nearest-even of (sig * 10000) * 2^exp2.
	// Max tick is 99,999,999 (< 2^27).
	// Compute bit-length of sig * 10000:
	const u128 prod = u128_mul_u64(sig, 10000ULL);
	const int pBits = ilog2_u128(prod); // floor(log2(prod))

	// If pBits + exp2 >= 27, result >= 2^27 > 99,999,999 -> saturates!
	if (pBits + exp2 >= 27) {
		if (st) *st = ConvStatus::Overflow;
		return neg ? UDEC2_MIN_TICK : UDEC2_MAX_TICK;
	}

	// If pBits + exp2 < -2, value < 0.5 -> rounds to 0
	if (pBits + exp2 < -2) {
		if (st) *st = ConvStatus::Underflow;
		return 0;
	}

	u128 mag = 0;
	bool exact = true;
	if (exp2 >= 0) {
		mag = u128_shl(prod, exp2);
	} else {
		const int rsh = -exp2;
		if (rsh >= 127) {
			if (st) *st = ConvStatus::Underflow;
			return 0;
		}
		mag = u128_shr(prod, rsh);
		const u128 mask = u128_shl(u128_from_u64(1ULL), rsh) - u128_from_u64(1ULL);
		const u128 rem = prod & mask;
		const u128 half = u128_shl(u128_from_u64(1ULL), rsh - 1);
		exact = u128_is_zero(rem);
		if (rem > half || (rem == half && (u128_lo(mag) & 1ULL) != 0ULL)) {
			++mag;
		}
	}

	if (mag > u128_from_u64(static_cast<uint64_t>(UDEC2_MAX_TICK))) {
		if (st) *st = ConvStatus::Overflow;
		return neg ? UDEC2_MIN_TICK : UDEC2_MAX_TICK;
	}
	if (u128_is_zero(mag)) {
		if (st) *st = exact ? ConvStatus::Exact : ConvStatus::Underflow;
		return 0;
	}
	if (st) *st = exact ? ConvStatus::Exact : ConvStatus::Rounded;
	const int32_t t = static_cast<int32_t>(u128_lo(mag));
	return neg ? -t : t;
}

// Helper: extract signed tick from UDecimal<2, 2>
inline int32_t udec2_to_tick(const UDecimal<2, 2>& v) noexcept {
	const int32_t mag =
		static_cast<int32_t>(v.leftPair(0)) * 1000000 +
		static_cast<int32_t>(v.leftPair(1)) * 10000 +
		static_cast<int32_t>(v.rightPair(0)) * 100 +
		static_cast<int32_t>(v.rightPair(1));
	return (v.getSign() && mag != 0) ? -mag : mag;
}

inline UDecimal<2, 2> tick_to_udec2(int32_t t) noexcept {
	if (t > UDEC2_MAX_TICK) t = UDEC2_MAX_TICK;
	if (t < UDEC2_MIN_TICK) t = UDEC2_MIN_TICK;
	const bool neg = (t < 0);
	uint32_t m = neg ? static_cast<uint32_t>(-t) : static_cast<uint32_t>(t);
	UDecimal<2, 2> out;
	out.setRightPair(1, static_cast<uint8_t>(m % 100u)); m /= 100u;
	out.setRightPair(0, static_cast<uint8_t>(m % 100u)); m /= 100u;
	out.setLeftPair(1,  static_cast<uint8_t>(m % 100u)); m /= 100u;
	out.setLeftPair(0,  static_cast<uint8_t>(m % 100u));
	out.setSignRaw(neg);
	return out;
}

} // namespace detail

// ============================================================================
//  2. Scalar Bit-Exact Bidirectional Converters (All 10 Formats)
// ============================================================================

// --- 1) FP64 (IEEE-754 binary64) ---
[[nodiscard]] inline uint64_t udec2_to_fp64_bits_scalar(const UDecimal<2, 2>& v, ConvStatus* st = nullptr) noexcept {
	const int32_t t = detail::udec2_to_tick(v);
	const bool neg = (t < 0);
	const uint64_t mag = neg ? static_cast<uint64_t>(-static_cast<int64_t>(t)) : static_cast<uint64_t>(t);
	return detail::rational_to_ieee_bits<11, 52, 1023, true, 2046, (uint64_t{1} << 52) - 1>(neg, mag, 10000ULL, st);
}

[[nodiscard]] inline double udec2_to_double_exact(const UDecimal<2, 2>& v, ConvStatus* st = nullptr) noexcept {
	const uint64_t bits = udec2_to_fp64_bits_scalar(v, st);
	double d = 0.0;
	UMemory::copyBytes(&d, &bits, sizeof(double));
	return d;
}

[[nodiscard]] inline UDecimal<2, 2> fp64_bits_to_udec2_scalar(uint64_t bits, ConvStatus* st = nullptr) noexcept {
	const bool neg = ((bits >> 63) & 1u) != 0;
	const uint32_t expField = static_cast<uint32_t>((bits >> 52) & 0x7FFu);
	const uint64_t mant = bits & ((uint64_t{1} << 52) - 1);
	if (expField == 0x7FFu) {
		if (mant != 0) {
			if (st) *st = ConvStatus::SpecialNaN;
			return UDecimal<2, 2>{};
		}
		if (st) *st = ConvStatus::SpecialInf;
		return detail::tick_to_udec2(neg ? UDEC2_MIN_TICK : UDEC2_MAX_TICK);
	}
	if (expField == 0 && mant == 0) {
		if (st) *st = ConvStatus::Exact;
		return UDecimal<2, 2>{};
	}
	const uint64_t sig = (expField == 0) ? mant : ((uint64_t{1} << 52) | mant);
	const int exp2 = (expField == 0) ? (1 - 1023 - 52) : (static_cast<int>(expField) - 1023 - 52);
	return detail::tick_to_udec2(detail::dyadic_to_udec2_tick(neg, sig, exp2, st));
}

[[nodiscard]] inline UDecimal<2, 2> double_to_udec2_exact(double d, ConvStatus* st = nullptr) noexcept {
	uint64_t bits = 0;
	UMemory::copyBytes(&bits, &d, sizeof(double));
	return fp64_bits_to_udec2_scalar(bits, st);
}

// --- 2) FP32 (IEEE-754 binary32) ---
[[nodiscard]] inline uint32_t udec2_to_fp32_bits_scalar(const UDecimal<2, 2>& v, ConvStatus* st = nullptr) noexcept {
	const int32_t t = detail::udec2_to_tick(v);
	const bool neg = (t < 0);
	const uint64_t mag = neg ? static_cast<uint64_t>(-static_cast<int64_t>(t)) : static_cast<uint64_t>(t);
	return static_cast<uint32_t>(
		detail::rational_to_ieee_bits<8, 23, 127, true, 254, (uint64_t{1} << 23) - 1>(neg, mag, 10000ULL, st));
}

[[nodiscard]] inline float udec2_to_float_exact(const UDecimal<2, 2>& v, ConvStatus* st = nullptr) noexcept {
	const uint32_t bits = udec2_to_fp32_bits_scalar(v, st);
	float f = 0.0f;
	UMemory::copyBytes(&f, &bits, sizeof(float));
	return f;
}

[[nodiscard]] inline UDecimal<2, 2> fp32_bits_to_udec2_scalar(uint32_t bits, ConvStatus* st = nullptr) noexcept {
	const bool neg = ((bits >> 31) & 1u) != 0;
	const uint32_t expField = (bits >> 23) & 0xFFu;
	const uint32_t mant = bits & 0x7FFFFFu;
	if (expField == 0xFFu) {
		if (mant != 0) {
			if (st) *st = ConvStatus::SpecialNaN;
			return UDecimal<2, 2>{};
		}
		if (st) *st = ConvStatus::SpecialInf;
		return detail::tick_to_udec2(neg ? UDEC2_MIN_TICK : UDEC2_MAX_TICK);
	}
	if (expField == 0 && mant == 0) {
		if (st) *st = ConvStatus::Exact;
		return UDecimal<2, 2>{};
	}
	const uint64_t sig = (expField == 0) ? mant : ((uint64_t{1} << 23) | mant);
	const int exp2 = (expField == 0) ? (1 - 127 - 23) : (static_cast<int>(expField) - 127 - 23);
	return detail::tick_to_udec2(detail::dyadic_to_udec2_tick(neg, sig, exp2, st));
}

[[nodiscard]] inline UDecimal<2, 2> float_to_udec2_exact(float f, ConvStatus* st = nullptr) noexcept {
	uint32_t bits = 0;
	UMemory::copyBytes(&bits, &f, sizeof(float));
	return fp32_bits_to_udec2_scalar(bits, st);
}

// --- 3) BF16 (1 sign, 8 exp bias 127, 7 mantissa — single-rounded RNE) ---
[[nodiscard]] inline uint16_t udec2_to_bf16_bits_scalar(const UDecimal<2, 2>& v, ConvStatus* st = nullptr) noexcept {
	const int32_t t = detail::udec2_to_tick(v);
	const bool neg = (t < 0);
	const uint64_t mag = neg ? static_cast<uint64_t>(-static_cast<int64_t>(t)) : static_cast<uint64_t>(t);
	return static_cast<uint16_t>(
		detail::rational_to_ieee_bits<8, 7, 127, true, 254, 0x7Fu>(neg, mag, 10000ULL, st));
}

[[nodiscard]] inline UDecimal<2, 2> bf16_bits_to_udec2_scalar(uint16_t bits, ConvStatus* st = nullptr) noexcept {
	const uint32_t f32 = static_cast<uint32_t>(bits) << 16;
	return fp32_bits_to_udec2_scalar(f32, st);
}

// --- 4) FP16 (IEEE-754 binary16: 1 sign, 5 exp bias 15, 10 mantissa) ---
[[nodiscard]] inline uint16_t udec2_to_fp16_bits_scalar(const UDecimal<2, 2>& v, ConvStatus* st = nullptr) noexcept {
	const int32_t t = detail::udec2_to_tick(v);
	const bool neg = (t < 0);
	const uint64_t mag = neg ? static_cast<uint64_t>(-static_cast<int64_t>(t)) : static_cast<uint64_t>(t);
	return static_cast<uint16_t>(
		detail::rational_to_ieee_bits<5, 10, 15, true, 30, 0x3FFu>(neg, mag, 10000ULL, st));
}

[[nodiscard]] inline UDecimal<2, 2> fp16_bits_to_udec2_scalar(uint16_t bits, ConvStatus* st = nullptr) noexcept {
	const bool neg = ((bits >> 15) & 1u) != 0;
	const uint32_t expField = (bits >> 10) & 0x1Fu;
	const uint32_t mant = bits & 0x3FFu;
	if (expField == 0x1Fu) {
		if (mant != 0) {
			if (st) *st = ConvStatus::SpecialNaN;
			return UDecimal<2, 2>{};
		}
		if (st) *st = ConvStatus::SpecialInf;
		return detail::tick_to_udec2(neg ? UDEC2_MIN_TICK : UDEC2_MAX_TICK);
	}
	if (expField == 0 && mant == 0) {
		if (st) *st = ConvStatus::Exact;
		return UDecimal<2, 2>{};
	}
	const uint64_t sig = (expField == 0) ? mant : ((uint64_t{1} << 10) | mant);
	const int exp2 = (expField == 0) ? (1 - 15 - 10) : (static_cast<int>(expField) - 15 - 10);
	return detail::tick_to_udec2(detail::dyadic_to_udec2_tick(neg, sig, exp2, st));
}

// --- 5) FP8 E4M3 (OCP E4M3FN: 1 sign, 4 exp bias 7, 3 mantissa, max +/-448, no Inf) ---
[[nodiscard]] inline uint8_t udec2_to_fp8_e4m3_bits_scalar(const UDecimal<2, 2>& v, ConvStatus* st = nullptr) noexcept {
	const int32_t t = detail::udec2_to_tick(v);
	const bool neg = (t < 0);
	const uint64_t mag = neg ? static_cast<uint64_t>(-static_cast<int64_t>(t)) : static_cast<uint64_t>(t);
	// E4M3FN: expField 15 with mant 0..6 are finite (max = 1.75 * 2^8 = 448.0 -> 0x7E); 0x7F is NaN.
	return static_cast<uint8_t>(
		detail::rational_to_ieee_bits<4, 3, 7, false, 15, 6>(neg, mag, 10000ULL, st));
}

[[nodiscard]] inline UDecimal<2, 2> fp8_e4m3_bits_to_udec2_scalar(uint8_t bits, ConvStatus* st = nullptr) noexcept {
	const bool neg = ((bits >> 7) & 1u) != 0;
	const uint32_t expField = (bits >> 3) & 0x0Fu;
	const uint32_t mant = bits & 0x07u;
	if (expField == 0x0Fu && mant == 0x07u) {
		if (st) *st = ConvStatus::SpecialNaN;
		return UDecimal<2, 2>{};
	}
	if (expField == 0 && mant == 0) {
		if (st) *st = ConvStatus::Exact;
		return UDecimal<2, 2>{};
	}
	const uint64_t sig = (expField == 0) ? mant : ((uint64_t{1} << 3) | mant);
	const int exp2 = (expField == 0) ? (1 - 7 - 3) : (static_cast<int>(expField) - 7 - 3);
	return detail::tick_to_udec2(detail::dyadic_to_udec2_tick(neg, sig, exp2, st));
}

// --- 6) FP8 E5M2 (OCP E5M2: 1 sign, 5 exp bias 15, 2 mantissa, max +/-57344, Inf 0x7C/0xFC) ---
[[nodiscard]] inline uint8_t udec2_to_fp8_e5m2_bits_scalar(const UDecimal<2, 2>& v, ConvStatus* st = nullptr) noexcept {
	const int32_t t = detail::udec2_to_tick(v);
	const bool neg = (t < 0);
	const uint64_t mag = neg ? static_cast<uint64_t>(-static_cast<int64_t>(t)) : static_cast<uint64_t>(t);
	return static_cast<uint8_t>(
		detail::rational_to_ieee_bits<5, 2, 15, true, 30, 3>(neg, mag, 10000ULL, st));
}

[[nodiscard]] inline UDecimal<2, 2> fp8_e5m2_bits_to_udec2_scalar(uint8_t bits, ConvStatus* st = nullptr) noexcept {
	const bool neg = ((bits >> 7) & 1u) != 0;
	const uint32_t expField = (bits >> 2) & 0x1Fu;
	const uint32_t mant = bits & 0x03u;
	if (expField == 0x1Fu) {
		if (mant != 0) {
			if (st) *st = ConvStatus::SpecialNaN;
			return UDecimal<2, 2>{};
		}
		if (st) *st = ConvStatus::SpecialInf;
		return detail::tick_to_udec2(neg ? UDEC2_MIN_TICK : UDEC2_MAX_TICK);
	}
	if (expField == 0 && mant == 0) {
		if (st) *st = ConvStatus::Exact;
		return UDecimal<2, 2>{};
	}
	const uint64_t sig = (expField == 0) ? mant : ((uint64_t{1} << 2) | mant);
	const int exp2 = (expField == 0) ? (1 - 15 - 2) : (static_cast<int>(expField) - 15 - 2);
	return detail::tick_to_udec2(detail::dyadic_to_udec2_tick(neg, sig, exp2, st));
}

// --- 7) FP4 E2M1 (OCP MXFP4: 1 sign, 2 exp bias 1, 1 mantissa, finite +/-{0,0.5,1,1.5,2,3,4,6}) ---
[[nodiscard]] inline uint8_t udec2_to_fp4_e2m1_bits_scalar(const UDecimal<2, 2>& v, ConvStatus* st = nullptr) noexcept {
	const int32_t t = detail::udec2_to_tick(v);
	const bool neg = (t < 0);
	const uint64_t mag = neg ? static_cast<uint64_t>(-static_cast<int64_t>(t)) : static_cast<uint64_t>(t);
	return static_cast<uint8_t>(
		detail::rational_to_ieee_bits<2, 1, 1, false, 3, 1>(neg, mag, 10000ULL, st));
}

[[nodiscard]] inline UDecimal<2, 2> fp4_e2m1_bits_to_udec2_scalar(uint8_t nibble, ConvStatus* st = nullptr) noexcept {
	static constexpr int32_t kE2M1Ticks[8] = {
		0, 5000, 10000, 15000, 20000, 30000, 40000, 60000
	};
	const bool neg = ((nibble >> 3) & 1u) != 0;
	const uint8_t code = nibble & 0x07u;
	if (st) *st = ConvStatus::Exact;
	const int32_t t = kE2M1Ticks[code];
	return detail::tick_to_udec2(neg ? -t : t);
}

[[nodiscard]] inline uint8_t pack_fp4_pair(uint8_t lo, uint8_t hi) noexcept {
	return static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
}

// --- 8) INT8 (symmetric [-127, 127], exact RNE with integer scale numerator/denom, default 1/1) ---
// Quantizes v / scale = (tick * scaleDen) / (10000 * scaleNum) with exact RNE.
// Symmetric LLM INT8 quantization: rounds RNE and clamps symmetrically to [-127, +127].
// Symmetric INT8 quantization: clamps to [-127, 127].
// For asymmetric two's-complement [-128, 127], see udec_bitconv::toInt8 / toInt8Asym.
[[nodiscard]] inline int8_t udec2_to_int8_scalar(const UDecimal<2, 2>& v, uint32_t scaleNum = 1, uint32_t scaleDen = 1) noexcept {
	if (scaleNum == 0) scaleNum = 1;
	const int32_t t = detail::udec2_to_tick(v);
	const bool neg = (t < 0);
	const uint64_t mag = neg ? static_cast<uint64_t>(-static_cast<int64_t>(t)) : static_cast<uint64_t>(t);
	const uint64_t N = mag * static_cast<uint64_t>(scaleDen);
	const uint64_t D = 10000ULL * static_cast<uint64_t>(scaleNum);
	uint64_t q = N / D;
	const uint64_t r = N % D;
	const uint64_t r2 = r << 1;
	if (r2 > D || (r2 == D && (q & 1u) != 0)) ++q;
	if (q > 127ULL) q = 127ULL;
	const int32_t s = static_cast<int32_t>(q);
	return static_cast<int8_t>(neg ? -s : s);
}

[[nodiscard]] inline UDecimal<2, 2> int8_to_udec2_scalar(int8_t q, uint32_t scaleNum = 1, uint32_t scaleDen = 1) noexcept {
	if (scaleDen == 0) scaleDen = 1;
	const bool neg = (q < 0);
	const uint64_t mag = neg ? static_cast<uint64_t>(-static_cast<int32_t>(q)) : static_cast<uint64_t>(q);
	const uint64_t N = mag * 10000ULL * static_cast<uint64_t>(scaleNum);
	const uint64_t D = static_cast<uint64_t>(scaleDen);
	uint64_t t = N / D;
	const uint64_t r = N % D;
	const uint64_t r2 = r << 1;
	if (r2 > D || (r2 == D && (t & 1u) != 0)) ++t;
	if (t > static_cast<uint64_t>(UDEC2_MAX_TICK)) t = static_cast<uint64_t>(UDEC2_MAX_TICK);
	return detail::tick_to_udec2(neg ? -static_cast<int32_t>(t) : static_cast<int32_t>(t));
}

// --- 9) INT4 (symmetric [-7, +7], exact RNE + packed 2-per-byte helper) ---
// Symmetric LLM INT4 quantization: rounds RNE and clamps symmetrically to [-7, +7] (signed int8_t).
// Symmetric INT4 quantization: clamps to [-7, 7].
// For asymmetric two's-complement [-8, 7], see udec_bitconv::toInt4 / toInt4Asym.
[[nodiscard]] inline int8_t udec2_to_int4_scalar(const UDecimal<2, 2>& v, uint32_t scaleNum = 1, uint32_t scaleDen = 1) noexcept {
	int8_t q = udec2_to_int8_scalar(v, scaleNum, scaleDen);
	if (q > 7) q = 7;
	if (q < -7) q = -7;
	return q;
}

[[nodiscard]] inline UDecimal<2, 2> int4_to_udec2_scalar(int8_t q, uint32_t scaleNum = 1, uint32_t scaleDen = 1) noexcept {
	if (q > 7) q = 7;
	if (q < -7) q = -7;
	return int8_to_udec2_scalar(q, scaleNum, scaleDen);
}

[[nodiscard]] inline uint8_t pack_int4_pair(int8_t lo, int8_t hi) noexcept {
	return static_cast<uint8_t>((static_cast<uint8_t>(lo) & 0x0Fu) | ((static_cast<uint8_t>(hi) & 0x0Fu) << 4));
}

[[nodiscard]] inline int8_t unpack_int4_lo(uint8_t b) noexcept {
	uint8_t n = b & 0x0Fu;
	return static_cast<int8_t>((n & 0x08u) ? (n | 0xF0u) : n);
}

[[nodiscard]] inline int8_t unpack_int4_hi(uint8_t b) noexcept {
	uint8_t n = (b >> 4) & 0x0Fu;
	return static_cast<int8_t>((n & 0x08u) ? (n | 0xF0u) : n);
}

// --- 10) 1.58-bit Ternary {-1, 0, +1} (BitNet threshold in ticks, default 5000 = 0.5000) ---
[[nodiscard]] inline int8_t udec2_to_ternary_scalar(const UDecimal<2, 2>& v, int32_t thresholdTicks = 5000) noexcept {
	if (thresholdTicks < 0) thresholdTicks = 0;
	if (thresholdTicks > UDEC2_MAX_TICK) thresholdTicks = UDEC2_MAX_TICK;
	const int32_t t = detail::udec2_to_tick(v);
	if (thresholdTicks == 0) return (t > 0) ? int8_t{1} : ((t < 0) ? int8_t{-1} : int8_t{0});
	if (t >= thresholdTicks)  return int8_t{1};
	if (t <= -thresholdTicks) return int8_t{-1};
	return int8_t{0};
}

[[nodiscard]] inline UDecimal<2, 2> ternary_to_udec2_scalar(int8_t trit, int32_t scaleTicks = 10000) noexcept {
	if (scaleTicks > UDEC2_MAX_TICK) scaleTicks = UDEC2_MAX_TICK;
	if (scaleTicks < UDEC2_MIN_TICK) scaleTicks = UDEC2_MIN_TICK;
	if (trit > 0) return detail::tick_to_udec2(scaleTicks);
	if (trit < 0) return detail::tick_to_udec2(-scaleTicks);
	return UDecimal<2, 2>{};
}

// Pack 4 trits {-1, 0, +1} -> 1 byte (2 bits per trit: 00=0, 01=+1, 11=-1)
[[nodiscard]] inline uint8_t pack_ternary4(int8_t t0, int8_t t1, int8_t t2, int8_t t3) noexcept {
	auto enc = [](int8_t t) -> uint8_t { return (t > 0) ? 1u : ((t < 0) ? 3u : 0u); };
	return static_cast<uint8_t>(enc(t0) | (enc(t1) << 2) | (enc(t2) << 4) | (enc(t3) << 6));
}

// ============================================================================
//  3. x86-64 Inline Assembly Kernels (AVX-512 ZMM & AVX2 YMM)
// ============================================================================
//  Mathematical guarantee for UDecimal<2, 2>:
//    Every tick T has |T| <= 99,999,999 < 2^27, so T and 10000.0 are 100%
//    exact in IEEE-754 binary64 (53-bit mantissa).
//    - Hardware `vdivpd` computes the single-rounded exact FP64 quotient.
//    - For FP32/BF16/FP16/FP8/FP4, no rational T/10000 can be a non-dyadic
//      midpoint of a <=23-bit mantissa (since any binary midpoint has only
//      powers of 2 in its denominator, forcing 625 | T and thus exactness
//      in FP64 with <=18 bits). Therefore single-step conversion from the
//      exact FP64 quotient produces ZERO double-rounding and is 100%
//      bit-for-bit identical to the pure-integer rational_to_ieee_bits!
// ============================================================================
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDA_ARCH__) && \
    (defined(UDEC_ENABLE_AVX512) || defined(UDEC_ENABLE_AVX2) || defined(UDEC_ENABLE_AVX) || defined(UDEC_ENABLE_SSE42))

#define UDEC_CONV_AVX512_TARGET __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq")))
#define UDEC_CONV_AVX2_TARGET   __attribute__((target("avx2")))
#define UDEC_CONV_AVX_TARGET    __attribute__((target("avx")))
#define UDEC_CONV_SSE42_TARGET  __attribute__((target("sse4.2")))

namespace asm_kernels {

// RAII MXCSR round-to-nearest-even guard for AVX2 FP kernels (which lack EVEX {rn-sae}).
// Only writes MXCSR when caller changed rounding mode away from FE_TONEAREST.
struct MxcsrRneGuard {
	uint32_t saved{0};
	bool changed{false};
	MxcsrRneGuard() noexcept {
		__asm__ volatile("stmxcsr %0" : "=m"(saved));
		if ((saved & 0x6000u) != 0u) {
			const uint32_t rne = saved & ~0x6000u;
			__asm__ volatile("ldmxcsr %0" : : "m"(rne));
			changed = true;
		}
	}
	~MxcsrRneGuard() noexcept {
		if (changed) {
			__asm__ volatile("ldmxcsr %0" : : "m"(saved));
		}
	}
	MxcsrRneGuard(const MxcsrRneGuard&) = delete;
	MxcsrRneGuard& operator=(const MxcsrRneGuard&) = delete;
};

#if defined(UDEC_ENABLE_AVX512)
// ----------------------------------------------------------------------------
//  AVX-512 Inline Assembly (16-lane ZMM)
// ----------------------------------------------------------------------------

// 16 ticks (int32_t[16]) -> 16 FP64 bit patterns (uint64_t[16]) via ZMM asm
UDEC_CONV_AVX512_TARGET
inline void ticks16_to_fp64_bits_avx512(const int32_t in[16], uint64_t out[16]) noexcept {
	const double invDiv = 10000.0;
	__asm__ volatile(
		"vbroadcastsd %[d10k], %%zmm4\n\t"
		"vcvtdq2pd    (%[in]), %%zmm0\n\t"
		"vcvtdq2pd    32(%[in]), %%zmm1\n\t"
		"vdivpd       %{rn-sae%}, %%zmm4, %%zmm0, %%zmm0\n\t"
		"vdivpd       %{rn-sae%}, %%zmm4, %%zmm1, %%zmm1\n\t"
		"vmovdqu64    %%zmm0, (%[out])\n\t"
		"vmovdqu64    %%zmm1, 64(%[out])\n\t"
		:
		: [in]"r"(in), [out]"r"(out), [d10k]"m"(invDiv)
		: "zmm0", "zmm1", "zmm4", "memory"
	);
}

// 16 ticks (int32_t[16]) -> 16 FP32 bit patterns (uint32_t[16]) via ZMM asm
UDEC_CONV_AVX512_TARGET
inline void ticks16_to_fp32_bits_avx512(const int32_t in[16], uint32_t out[16]) noexcept {
	const double d10k = 10000.0;
	__asm__ volatile(
		"vbroadcastsd %[d10k], %%zmm4\n\t"
		"vcvtdq2pd    (%[in]), %%zmm0\n\t"
		"vcvtdq2pd    32(%[in]), %%zmm1\n\t"
		"vdivpd       %{rn-sae%}, %%zmm4, %%zmm0, %%zmm0\n\t"
		"vdivpd       %{rn-sae%}, %%zmm4, %%zmm1, %%zmm1\n\t"
		"vcvtpd2ps    %{rn-sae%}, %%zmm0, %%ymm2\n\t"
		"vcvtpd2ps    %{rn-sae%}, %%zmm1, %%ymm3\n\t"
		"vinsertf32x8 $1, %%ymm3, %%zmm2, %%zmm2\n\t"
		"vmovdqu32    %%zmm2, (%[out])\n\t"
		:
		: [in]"r"(in), [out]"r"(out), [d10k]"m"(d10k)
		: "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "memory"
	);
}

// 16 ticks -> 16 BF16 bits directly from FP64 bits (ZERO FP32 double-rounding!)
// Pure 64-bit integer RNE on all 45 trailing FP64 mantissa bits in ZMM inline asm.
UDEC_CONV_AVX512_TARGET
inline void ticks16_to_bf16_bits_avx512(const int32_t in[16], uint16_t out[16]) noexcept {
	const double   d10k   = 10000.0;
	const uint64_t c_abs  = 0x7FFFFFFFFFFFFFFFULL;
	const uint64_t c_sgn  = 0x8000000000000000ULL;
	const uint64_t c_rb   = 896ULL << 52;
	const uint64_t c_half = 0x00000FFFFFFFFFFFULL;
	const uint64_t c_one  = 1ULL;
	__asm__ volatile(
		"vbroadcastsd %[d10k], %%zmm4\n\t"
		"vpbroadcastq %[cabs], %%zmm5\n\t"
		"vpbroadcastq %[csgn], %%zmm6\n\t"
		"vpbroadcastq %[crb],  %%zmm7\n\t"
		"vpbroadcastq %[chf],  %%zmm8\n\t"
		"vpbroadcastq %[cone], %%zmm9\n\t"
		"vpxorq       %%zmm10, %%zmm10, %%zmm10\n\t"
		// Low 8 lanes
		"vcvtdq2pd    (%[in]), %%zmm0\n\t"
		"vdivpd       %{rn-sae%}, %%zmm4, %%zmm0, %%zmm0\n\t"
		"vpandq       %%zmm5, %%zmm0, %%zmm1\n\t"
		"vpcmpq       $4, %%zmm10, %%zmm1, %%k1\n\t"  // k1 = nonzero
		"vpsubq       %%zmm7, %%zmm1, %%zmm1\n\t"  // rebias 1023 -> 127
		"vpsrlq       $45, %%zmm1, %%zmm2\n\t"
		"vpandq       %%zmm9, %%zmm2, %%zmm2\n\t"  // lsb
		"vpaddq       %%zmm8, %%zmm2, %%zmm2\n\t"  // 2^44 - 1 + lsb
		"vpaddq       %%zmm2, %%zmm1, %%zmm1\n\t"
		"vpsrlq       $45, %%zmm1, %%zmm1\n\t"
		"vpandq       %%zmm6, %%zmm0, %%zmm0\n\t"
		"vpsrlq       $48, %%zmm0, %%zmm0\n\t"
		"vporq        %%zmm0, %%zmm1, %%zmm1\n\t"
		"vmovdqa64    %%zmm1, %%zmm2 %{%%k1%}%{z%}\n\t"
		"vpmovqw      %%zmm2, %%xmm2\n\t"
		// High 8 lanes
		"vcvtdq2pd    32(%[in]), %%zmm0\n\t"
		"vdivpd       %{rn-sae%}, %%zmm4, %%zmm0, %%zmm0\n\t"
		"vpandq       %%zmm5, %%zmm0, %%zmm1\n\t"
		"vpcmpq       $4, %%zmm10, %%zmm1, %%k2\n\t"
		"vpsubq       %%zmm7, %%zmm1, %%zmm1\n\t"
		"vpsrlq       $45, %%zmm1, %%zmm3\n\t"
		"vpandq       %%zmm9, %%zmm3, %%zmm3\n\t"
		"vpaddq       %%zmm8, %%zmm3, %%zmm3\n\t"
		"vpaddq       %%zmm3, %%zmm1, %%zmm1\n\t"
		"vpsrlq       $45, %%zmm1, %%zmm1\n\t"
		"vpandq       %%zmm6, %%zmm0, %%zmm0\n\t"
		"vpsrlq       $48, %%zmm0, %%zmm0\n\t"
		"vporq        %%zmm0, %%zmm1, %%zmm1\n\t"
		"vmovdqa64    %%zmm1, %%zmm3 %{%%k2%}%{z%}\n\t"
		"vpmovqw      %%zmm3, %%xmm3\n\t"
		"vmovdqu      %%xmm2, (%[out])\n\t"
		"vmovdqu      %%xmm3, 16(%[out])\n\t"
		:
		: [in]"r"(in), [out]"r"(out), [d10k]"m"(d10k),
		  [cabs]"m"(c_abs), [csgn]"m"(c_sgn), [crb]"m"(c_rb),
		  [chf]"m"(c_half), [cone]"m"(c_one)
		: "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7",
		  "zmm8", "zmm9", "zmm10", "k1", "k2", "memory"
	);
}

UDEC_CONV_AVX512_TARGET
inline void fp32_bits16_to_bf16_bits_avx512(const uint32_t in[16], uint16_t out[16]) noexcept {
	const uint32_t c_bias  = 0x00007FFFu;
	const uint32_t c_one   = 1u;
	const uint32_t c_abs   = 0x7FFFFFFFu;
	const uint32_t c_inf   = 0x7F800000u;
	const uint32_t c_qnan  = 0x00400000u;
	__asm__ volatile(
		"vmovdqu32    (%[in]), %%zmm0\n\t"
		// Check NaN: (x & 0x7FFFFFFF) > 0x7F800000
		"vpbroadcastd %[c_abs], %%zmm4\n\t"
		"vpbroadcastd %[c_inf], %%zmm5\n\t"
		"vpandd       %%zmm4, %%zmm0, %%zmm6\n\t"
		"vpcmpud      $6, %%zmm5, %%zmm6, %%k1\n\t"  // k1 = NaN lanes
		// RNE rounding bias: 0x7FFF + ((x >> 16) & 1)
		"vpsrld       $16, %%zmm0, %%zmm1\n\t"
		"vpbroadcastd %[c_one], %%zmm2\n\t"
		"vpandd       %%zmm2, %%zmm1, %%zmm1\n\t"
		"vpbroadcastd %[c_bias], %%zmm3\n\t"
		"vpaddd       %%zmm3, %%zmm1, %%zmm1\n\t"
		"vpaddd       %%zmm1, %%zmm0, %%zmm1\n\t"
		// For NaN lanes, force quiet NaN bit instead of RNE add
		"vpbroadcastd %[c_qnan], %%zmm6\n\t"
		"vpord        %%zmm6, %%zmm0, %%zmm1 %{%%k1%}\n\t"
		// Shift down 16 bits and pack 16x32 -> 16x16
		"vpsrld       $16, %%zmm1, %%zmm1\n\t"
		"vpmovdw      %%zmm1, %%ymm1\n\t"
		"vmovdqu16    %%ymm1, (%[out])\n\t"
		:
		: [in]"r"(in), [out]"r"(out),
		  [c_bias]"m"(c_bias), [c_one]"m"(c_one),
		  [c_abs]"m"(c_abs), [c_inf]"m"(c_inf), [c_qnan]"m"(c_qnan)
		: "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "k1", "memory"
	);
}

// 16 FP64 bit patterns (uint64_t[16]) -> 16 signed UDecimal<2,2> ticks via ZMM asm
// NOTE: Hardware vmulpd(x, 10000.0) + vcvtpd2dq can double-round 53-bit FP64 inputs within
// 0.5 double ULP of a .00005 midpoint. For bit-exact scalar RNE parity use fp64_bits_to_udec2_batch.
UDEC_CONV_AVX512_TARGET
inline void fp64_bits16_to_ticks16_avx512(const uint64_t in[16], int32_t out[16]) noexcept {
	const double d10k = 10000.0;
	const double dmax = static_cast<double>(UDEC2_MAX_TICK);
	const double dmin = static_cast<double>(UDEC2_MIN_TICK);
	__asm__ volatile(
		"vbroadcastsd %[d10k], %%zmm4\n\t"
		"vbroadcastsd %[dmax], %%zmm5\n\t"
		"vbroadcastsd %[dmin], %%zmm6\n\t"
		"vpxorq       %%zmm7, %%zmm7, %%zmm7\n\t"
		// Low 8 lanes
		"vmovdqu64    (%[in]), %%zmm0\n\t"
		"vcmppd       $3, %%zmm0, %%zmm0, %%k1\n\t"  // k1 = NaN (UNORD)
		"vmulpd       %{rn-sae%}, %%zmm4, %%zmm0, %%zmm0\n\t"
		"vminpd       %%zmm5, %%zmm0, %%zmm0\n\t"
		"vmaxpd       %%zmm6, %%zmm0, %%zmm0\n\t"
		"vmovapd      %%zmm7, %%zmm0 %{%%k1%}\n\t"   // zero out NaN lanes
		"vcvtpd2dq    %{rn-sae%}, %%zmm0, %%ymm2\n\t"
		// High 8 lanes
		"vmovdqu64    64(%[in]), %%zmm1\n\t"
		"vcmppd       $3, %%zmm1, %%zmm1, %%k2\n\t"  // k2 = NaN (UNORD)
		"vmulpd       %{rn-sae%}, %%zmm4, %%zmm1, %%zmm1\n\t"
		"vminpd       %%zmm5, %%zmm1, %%zmm1\n\t"
		"vmaxpd       %%zmm6, %%zmm1, %%zmm1\n\t"
		"vmovapd      %%zmm7, %%zmm1 %{%%k2%}\n\t"
		"vcvtpd2dq    %{rn-sae%}, %%zmm1, %%ymm3\n\t"
		// Store 16 int32_t ticks
		"vmovdqu32    %%ymm2, (%[out])\n\t"
		"vmovdqu32    %%ymm3, 32(%[out])\n\t"
		:
		: [in]"r"(in), [out]"r"(out),
		  [d10k]"m"(d10k), [dmax]"m"(dmax), [dmin]"m"(dmin)
		: "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "k1", "k2", "memory"
	);
}

// 16 FP32 bit patterns -> 16 ticks via ZMM asm (widens to FP64 first for exact *10000)
UDEC_CONV_AVX512_TARGET
inline void fp32_bits16_to_ticks16_avx512(const uint32_t in[16], int32_t out[16]) noexcept {
	const double d10k = 10000.0;
	const double dmax = static_cast<double>(UDEC2_MAX_TICK);
	const double dmin = static_cast<double>(UDEC2_MIN_TICK);
	__asm__ volatile(
		"vbroadcastsd %[d10k], %%zmm4\n\t"
		"vbroadcastsd %[dmax], %%zmm5\n\t"
		"vbroadcastsd %[dmin], %%zmm6\n\t"
		"vpxorq       %%zmm7, %%zmm7, %%zmm7\n\t"
		// Low 8 lanes: FP32 -> FP64 (exact) -> *10000 -> clamp -> RNE int32
		"vcvtps2pd    (%[in]), %%zmm0\n\t"
		"vcmppd       $3, %%zmm0, %%zmm0, %%k1\n\t"
		"vmulpd       %{rn-sae%}, %%zmm4, %%zmm0, %%zmm0\n\t"
		"vminpd       %%zmm5, %%zmm0, %%zmm0\n\t"
		"vmaxpd       %%zmm6, %%zmm0, %%zmm0\n\t"
		"vmovapd      %%zmm7, %%zmm0 %{%%k1%}\n\t"
		"vcvtpd2dq    %{rn-sae%}, %%zmm0, %%ymm2\n\t"
		// High 8 lanes
		"vcvtps2pd    32(%[in]), %%zmm1\n\t"
		"vcmppd       $3, %%zmm1, %%zmm1, %%k2\n\t"
		"vmulpd       %{rn-sae%}, %%zmm4, %%zmm1, %%zmm1\n\t"
		"vminpd       %%zmm5, %%zmm1, %%zmm1\n\t"
		"vmaxpd       %%zmm6, %%zmm1, %%zmm1\n\t"
		"vmovapd      %%zmm7, %%zmm1 %{%%k2%}\n\t"
		"vcvtpd2dq    %{rn-sae%}, %%zmm1, %%ymm3\n\t"
		"vmovdqu32    %%ymm2, (%[out])\n\t"
		"vmovdqu32    %%ymm3, 32(%[out])\n\t"
		:
		: [in]"r"(in), [out]"r"(out),
		  [d10k]"m"(d10k), [dmax]"m"(dmax), [dmin]"m"(dmin)
		: "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "k1", "k2", "memory"
	);
}

// 16 ticks -> 16 Ternary {-1, 0, +1} bytes via pure integer ZMM inline asm
UDEC_CONV_AVX512_TARGET
inline void ticks16_to_ternary16_avx512(const int32_t in[16], int32_t thresh, int8_t out[16]) noexcept {
	if (thresh < 1) thresh = 1;
	if (thresh > UDEC2_MAX_TICK) thresh = UDEC2_MAX_TICK;
	const int32_t negThresh = -thresh;
	const int32_t c_pos1 = 1;
	const int32_t c_neg1 = -1;
	__asm__ volatile(
		"vmovdqu32    (%[in]), %%zmm0\n\t"
		"vpbroadcastd %[th], %%zmm1\n\t"
		"vpbroadcastd %[nth], %%zmm2\n\t"
		"vpxord       %%zmm3, %%zmm3, %%zmm3\n\t"
		"vpbroadcastd %[p1], %%zmm4\n\t"
		"vpbroadcastd %[n1], %%zmm5\n\t"
		// k1 = (in >= thresh) => !(in < thresh) => vpcmpd $5 (NLT)
		"vpcmpd       $5, %%zmm1, %%zmm0, %%k1\n\t"
		// k2 = (in <= -thresh) => vpcmpd $2 (LE)
		"vpcmpd       $2, %%zmm2, %%zmm0, %%k2\n\t"
		"vmovdqa32    %%zmm4, %%zmm3 %{%%k1%}\n\t"
		"vmovdqa32    %%zmm5, %%zmm3 %{%%k2%}\n\t"
		"vpmovdb      %%zmm3, %%xmm3\n\t"
		"vmovdqu8     %%xmm3, (%[out])\n\t"
		:
		: [in]"r"(in), [out]"r"(out),
		  [th]"m"(thresh), [nth]"m"(negThresh), [p1]"m"(c_pos1), [n1]"m"(c_neg1)
		: "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "k1", "k2", "memory"
	);
}

// 16 ticks -> 16 symmetric INT8 [-127, 127] (scale = 1.0, exact RNE) via pure-integer ZMM asm
// Reciprocal multiply (0xD1B71759 >> 45, exact for |ticks| <= 99,999,999) + exact remainder RNE
// + saturate [-127, 127] + vpmovdb direct byte store. ZERO float instructions (~3.59B elem/s).
UDEC_CONV_AVX512_TARGET
inline void ticks16_to_int8_16_avx512(const int32_t in[16], int8_t out[16]) noexcept {
	alignas(64) static constexpr uint32_t kRecip10000 = 0xD1B71759u;
	alignas(64) static constexpr uint32_t k10000 = 10000u;
	alignas(64) static constexpr uint32_t k5000 = 5000u;
	alignas(64) static constexpr uint32_t kOne = 1u;
	alignas(64) static constexpr uint32_t k127 = 127u;
	__asm__ volatile(
		"vmovdqu32    (%[in]), %%zmm0\n\t"
		"vpabsd       %%zmm0, %%zmm1\n\t"
		"vpbroadcastd %[recip], %%zmm2\n\t"
		"vpmuludq     %%zmm2, %%zmm1, %%zmm3\n\t"
		"vpsrlq       $45, %%zmm3, %%zmm3\n\t"
		"vpsrlq       $32, %%zmm1, %%zmm4\n\t"
		"vpmuludq     %%zmm2, %%zmm4, %%zmm4\n\t"
		"vpsrlq       $45, %%zmm4, %%zmm4\n\t"
		"vpsllq       $32, %%zmm4, %%zmm4\n\t"
		"vpord        %%zmm4, %%zmm3, %%zmm3\n\t"
		"vpbroadcastd %[c10000], %%zmm5\n\t"
		"vpmulld      %%zmm5, %%zmm3, %%zmm6\n\t"
		"vpsubd       %%zmm6, %%zmm1, %%zmm6\n\t"
		"vpbroadcastd %[c5000], %%zmm7\n\t"
		"vpcmpgtd     %%zmm7, %%zmm6, %%k1\n\t"
		"vpcmpeqd     %%zmm7, %%zmm6, %%k2\n\t"
		"vpbroadcastd %[c1], %%zmm8\n\t"
		"vptestmd     %%zmm8, %%zmm3, %%k3%{%%k2%}\n\t"
		"korw         %%k1, %%k3, %%k1\n\t"
		"vpaddd       %%zmm8, %%zmm3, %%zmm3%{%%k1%}\n\t"
		"vpbroadcastd %[c127], %%zmm9\n\t"
		"vpminud      %%zmm9, %%zmm3, %%zmm3\n\t"
		"vpxord       %%zmm10, %%zmm10, %%zmm10\n\t"
		"vpcmpgtd     %%zmm0, %%zmm10, %%k4\n\t"
		"vpsubd       %%zmm3, %%zmm10, %%zmm3%{%%k4%}\n\t"
		"vpmovdb      %%zmm3, (%[out])\n\t"
		:
		: [in]"r"(in), [out]"r"(out),
		  [recip]"m"(kRecip10000), [c10000]"m"(k10000),
		  [c5000]"m"(k5000), [c1]"m"(kOne), [c127]"m"(k127)
		: "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10",
		  "k1", "k2", "k3", "k4", "memory"
	);
}

// 16 ticks -> 16 symmetric INT4 [-7, +7] (scale = 1.0, exact RNE) via pure-integer ZMM asm
UDEC_CONV_AVX512_TARGET
inline void ticks16_to_int4_16_avx512(const int32_t in[16], int8_t out[16]) noexcept {
	alignas(64) static constexpr uint32_t kRecip10000 = 0xD1B71759u;
	alignas(64) static constexpr uint32_t k10000 = 10000u;
	alignas(64) static constexpr uint32_t k5000 = 5000u;
	alignas(64) static constexpr uint32_t kOne = 1u;
	alignas(64) static constexpr uint32_t k7 = 7u;
	__asm__ volatile(
		"vmovdqu32    (%[in]), %%zmm0\n\t"
		"vpabsd       %%zmm0, %%zmm1\n\t"
		"vpbroadcastd %[recip], %%zmm2\n\t"
		"vpmuludq     %%zmm2, %%zmm1, %%zmm3\n\t"
		"vpsrlq       $45, %%zmm3, %%zmm3\n\t"
		"vpsrlq       $32, %%zmm1, %%zmm4\n\t"
		"vpmuludq     %%zmm2, %%zmm4, %%zmm4\n\t"
		"vpsrlq       $45, %%zmm4, %%zmm4\n\t"
		"vpsllq       $32, %%zmm4, %%zmm4\n\t"
		"vpord        %%zmm4, %%zmm3, %%zmm3\n\t"
		"vpbroadcastd %[c10000], %%zmm5\n\t"
		"vpmulld      %%zmm5, %%zmm3, %%zmm6\n\t"
		"vpsubd       %%zmm6, %%zmm1, %%zmm6\n\t"
		"vpbroadcastd %[c5000], %%zmm7\n\t"
		"vpcmpgtd     %%zmm7, %%zmm6, %%k1\n\t"
		"vpcmpeqd     %%zmm7, %%zmm6, %%k2\n\t"
		"vpbroadcastd %[c1], %%zmm8\n\t"
		"vptestmd     %%zmm8, %%zmm3, %%k3%{%%k2%}\n\t"
		"korw         %%k1, %%k3, %%k1\n\t"
		"vpaddd       %%zmm8, %%zmm3, %%zmm3%{%%k1%}\n\t"
		"vpbroadcastd %[c7], %%zmm9\n\t"
		"vpminud      %%zmm9, %%zmm3, %%zmm3\n\t"
		"vpxord       %%zmm10, %%zmm10, %%zmm10\n\t"
		"vpcmpgtd     %%zmm0, %%zmm10, %%k4\n\t"
		"vpsubd       %%zmm3, %%zmm10, %%zmm3%{%%k4%}\n\t"
		"vpmovdb      %%zmm3, (%[out])\n\t"
		:
		: [in]"r"(in), [out]"r"(out),
		  [recip]"m"(kRecip10000), [c10000]"m"(k10000),
		  [c5000]"m"(k5000), [c1]"m"(kOne), [c7]"m"(k7)
		: "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10",
		  "k1", "k2", "k3", "k4", "memory"
	);
}

#endif // UDEC_ENABLE_AVX512

#if defined(UDEC_ENABLE_AVX2)
// ----------------------------------------------------------------------------
//  AVX2 Inline Assembly (8-lane YMM / 4-lane FP64 YMM)
// ----------------------------------------------------------------------------

// 8 ticks -> 8 FP64 bit patterns via YMM inline asm
UDEC_CONV_AVX2_TARGET
inline void ticks8_to_fp64_bits_avx2_unguarded(const int32_t in[8], uint64_t out[8]) noexcept;
UDEC_CONV_AVX2_TARGET
inline void ticks8_to_fp64_bits_avx2(const int32_t in[8], uint64_t out[8]) noexcept {
	const MxcsrRneGuard mxcsrGuard;
	ticks8_to_fp64_bits_avx2_unguarded(in, out);
}
UDEC_CONV_AVX2_TARGET
inline void ticks8_to_fp64_bits_avx2_unguarded(const int32_t in[8], uint64_t out[8]) noexcept {
	const double d10k = 10000.0;
	__asm__ volatile(
		"vbroadcastsd %[d10k], %%ymm4\n\t"
		"vcvtdq2pd    (%[in]), %%ymm0\n\t"
		"vcvtdq2pd    16(%[in]), %%ymm1\n\t"
		"vdivpd       %%ymm4, %%ymm0, %%ymm0\n\t"
		"vdivpd       %%ymm4, %%ymm1, %%ymm1\n\t"
		"vmovdqu      %%ymm0, (%[out])\n\t"
		"vmovdqu      %%ymm1, 32(%[out])\n\t"
		:
		: [in]"r"(in), [out]"r"(out), [d10k]"m"(d10k)
		: "ymm0", "ymm1", "ymm4", "memory"
	);
}

// 8 ticks -> 8 FP32 bit patterns via YMM inline asm
UDEC_CONV_AVX2_TARGET
inline void ticks8_to_fp32_bits_avx2_unguarded(const int32_t in[8], uint32_t out[8]) noexcept;
UDEC_CONV_AVX2_TARGET
inline void ticks8_to_fp32_bits_avx2(const int32_t in[8], uint32_t out[8]) noexcept {
	const MxcsrRneGuard mxcsrGuard;
	ticks8_to_fp32_bits_avx2_unguarded(in, out);
}
UDEC_CONV_AVX2_TARGET
inline void ticks8_to_fp32_bits_avx2_unguarded(const int32_t in[8], uint32_t out[8]) noexcept {
	const double d10k = 10000.0;
	__asm__ volatile(
		"vbroadcastsd %[d10k], %%ymm4\n\t"
		"vcvtdq2pd    (%[in]), %%ymm0\n\t"
		"vcvtdq2pd    16(%[in]), %%ymm1\n\t"
		"vdivpd       %%ymm4, %%ymm0, %%ymm0\n\t"
		"vdivpd       %%ymm4, %%ymm1, %%ymm1\n\t"
		"vcvtpd2ps    %%ymm0, %%xmm2\n\t"
		"vcvtpd2ps    %%ymm1, %%xmm3\n\t"
		"vinsertf128  $1, %%xmm3, %%ymm2, %%ymm2\n\t"
		"vmovdqu      %%ymm2, (%[out])\n\t"
		:
		: [in]"r"(in), [out]"r"(out), [d10k]"m"(d10k)
		: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "memory"
	);
}

// 8 ticks -> 8 BF16 bits directly from FP64 bits (ZERO FP32 double-rounding!)
UDEC_CONV_AVX2_TARGET
inline void ticks8_to_bf16_bits_avx2_unguarded(const int32_t in[8], uint16_t out[8]) noexcept;
UDEC_CONV_AVX2_TARGET
inline void ticks8_to_bf16_bits_avx2(const int32_t in[8], uint16_t out[8]) noexcept {
	const MxcsrRneGuard mxcsrGuard;
	ticks8_to_bf16_bits_avx2_unguarded(in, out);
}
UDEC_CONV_AVX2_TARGET
inline void ticks8_to_bf16_bits_avx2_unguarded(const int32_t in[8], uint16_t out[8]) noexcept {
	const double   d10k   = 10000.0;
	const uint64_t c_abs  = 0x7FFFFFFFFFFFFFFFULL;
	const uint64_t c_sgn  = 0x8000000000000000ULL;
	const uint64_t c_rb   = 896ULL << 52;
	const uint64_t c_half = 0x00000FFFFFFFFFFFULL;
	const uint64_t c_one  = 1ULL;
	alignas(32) uint64_t tmp[8];
	__asm__ volatile(
		"vbroadcastsd %[d10k], %%ymm4\n\t"
		"vpbroadcastq %[cabs], %%ymm5\n\t"
		"vpbroadcastq %[csgn], %%ymm6\n\t"
		"vpbroadcastq %[crb],  %%ymm7\n\t"
		"vpbroadcastq %[chf],  %%ymm8\n\t"
		"vpbroadcastq %[cone], %%ymm9\n\t"
		"vpxor        %%ymm10, %%ymm10, %%ymm10\n\t"
		// Low 4 lanes
		"vcvtdq2pd    (%[in]), %%ymm0\n\t"
		"vdivpd       %%ymm4, %%ymm0, %%ymm0\n\t"
		"vpand        %%ymm5, %%ymm0, %%ymm1\n\t"
		"vpcmpeqq     %%ymm10, %%ymm1, %%ymm11\n\t"
		"vpsubq       %%ymm7, %%ymm1, %%ymm1\n\t"
		"vpsrlq       $45, %%ymm1, %%ymm2\n\t"
		"vpand        %%ymm9, %%ymm2, %%ymm2\n\t"
		"vpaddq       %%ymm8, %%ymm2, %%ymm2\n\t"
		"vpaddq       %%ymm2, %%ymm1, %%ymm1\n\t"
		"vpsrlq       $45, %%ymm1, %%ymm1\n\t"
		"vpand        %%ymm6, %%ymm0, %%ymm0\n\t"
		"vpsrlq       $48, %%ymm0, %%ymm0\n\t"
		"vpor         %%ymm0, %%ymm1, %%ymm1\n\t"
		"vpandn       %%ymm1, %%ymm11, %%ymm1\n\t"
		"vmovdqu      %%ymm1, (%[tmp])\n\t"
		// High 4 lanes
		"vcvtdq2pd    16(%[in]), %%ymm0\n\t"
		"vdivpd       %%ymm4, %%ymm0, %%ymm0\n\t"
		"vpand        %%ymm5, %%ymm0, %%ymm1\n\t"
		"vpcmpeqq     %%ymm10, %%ymm1, %%ymm11\n\t"
		"vpsubq       %%ymm7, %%ymm1, %%ymm1\n\t"
		"vpsrlq       $45, %%ymm1, %%ymm2\n\t"
		"vpand        %%ymm9, %%ymm2, %%ymm2\n\t"
		"vpaddq       %%ymm8, %%ymm2, %%ymm2\n\t"
		"vpaddq       %%ymm2, %%ymm1, %%ymm1\n\t"
		"vpsrlq       $45, %%ymm1, %%ymm1\n\t"
		"vpand        %%ymm6, %%ymm0, %%ymm0\n\t"
		"vpsrlq       $48, %%ymm0, %%ymm0\n\t"
		"vpor         %%ymm0, %%ymm1, %%ymm1\n\t"
		"vpandn       %%ymm1, %%ymm11, %%ymm1\n\t"
		"vmovdqu      %%ymm1, 32(%[tmp])\n\t"
		:
		: [in]"r"(in), [tmp]"r"(tmp), [d10k]"m"(d10k),
		  [cabs]"m"(c_abs), [csgn]"m"(c_sgn), [crb]"m"(c_rb),
		  [chf]"m"(c_half), [cone]"m"(c_one)
		: "ymm0", "ymm1", "ymm2", "ymm4", "ymm5", "ymm6", "ymm7",
		  "ymm8", "ymm9", "ymm10", "ymm11", "memory"
	);
	for (int k = 0; k < 8; ++k) out[k] = static_cast<uint16_t>(tmp[k]);
}

UDEC_CONV_AVX2_TARGET
inline void fp32_bits8_to_bf16_bits_avx2(const uint32_t in[8], uint16_t out[8]) noexcept {
	const uint32_t c_bias = 0x00007FFFu;
	const uint32_t c_one  = 1u;
	const uint32_t c_abs  = 0x7FFFFFFFu;
	const uint32_t c_inf  = 0x7F800000u;
	const uint32_t c_qnan = 0x00400000u;
	__asm__ volatile(
		"vmovdqu      (%[in]), %%ymm0\n\t"
		"vpbroadcastd %[c_abs], %%ymm4\n\t"
		"vpbroadcastd %[c_inf], %%ymm5\n\t"
		"vpand        %%ymm4, %%ymm0, %%ymm6\n\t"
		// Signed compare works here because both ymm6 and ymm5 have sign bit 0!
		"vpcmpgtd     %%ymm5, %%ymm6, %%ymm7\n\t"  // ymm7 = NaN mask
		// RNE: x + 0x7FFF + ((x >> 16) & 1)
		"vpsrld       $16, %%ymm0, %%ymm1\n\t"
		"vpbroadcastd %[c_one], %%ymm2\n\t"
		"vpand        %%ymm2, %%ymm1, %%ymm1\n\t"
		"vpbroadcastd %[c_bias], %%ymm3\n\t"
		"vpaddd       %%ymm3, %%ymm1, %%ymm1\n\t"
		"vpaddd       %%ymm1, %%ymm0, %%ymm1\n\t"
		// NaN override: (x | 0x00400000) where NaN
		"vpbroadcastd %[c_qnan], %%ymm6\n\t"
		"vpor         %%ymm6, %%ymm0, %%ymm6\n\t"
		"vpblendvb    %%ymm7, %%ymm6, %%ymm1, %%ymm1\n\t"
		// Shift right 16 -> 8x uint32 (low 16 bits hold bf16), pack to 8x uint16
		"vpsrld       $16, %%ymm1, %%ymm1\n\t"
		"vextracti128 $1, %%ymm1, %%xmm2\n\t"
		"vpackusdw    %%xmm2, %%xmm1, %%xmm1\n\t"
		"vmovdqu      %%xmm1, (%[out])\n\t"
		:
		: [in]"r"(in), [out]"r"(out),
		  [c_bias]"m"(c_bias), [c_one]"m"(c_one),
		  [c_abs]"m"(c_abs), [c_inf]"m"(c_inf), [c_qnan]"m"(c_qnan)
		: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "memory"
	);
}

// 8 FP64 bit patterns -> 8 ticks via YMM inline asm
// NOTE: Hardware vmulpd(x, 10000.0) + vcvtpd2dq can double-round 53-bit FP64 inputs near .00005
// midpoints. For bit-exact scalar RNE parity use fp64_bits_to_udec2_batch.
UDEC_CONV_AVX2_TARGET
inline void fp64_bits8_to_ticks8_avx2_unguarded(const uint64_t in[8], int32_t out[8]) noexcept;
UDEC_CONV_AVX2_TARGET
inline void fp64_bits8_to_ticks8_avx2(const uint64_t in[8], int32_t out[8]) noexcept {
	const MxcsrRneGuard mxcsrGuard;
	fp64_bits8_to_ticks8_avx2_unguarded(in, out);
}
UDEC_CONV_AVX2_TARGET
inline void fp64_bits8_to_ticks8_avx2_unguarded(const uint64_t in[8], int32_t out[8]) noexcept {
	const double d10k = 10000.0;
	const double dmax = static_cast<double>(UDEC2_MAX_TICK);
	const double dmin = static_cast<double>(UDEC2_MIN_TICK);
	__asm__ volatile(
		"vbroadcastsd %[d10k], %%ymm4\n\t"
		"vbroadcastsd %[dmax], %%ymm5\n\t"
		"vbroadcastsd %[dmin], %%ymm6\n\t"
		// Low 4 lanes
		"vmovdqu      (%[in]), %%ymm0\n\t"
		"vcmppd       $0, %%ymm0, %%ymm0, %%ymm7\n\t"  // EQ_OQ: all-1s if non-NaN, 0 if NaN
		"vmulpd       %%ymm4, %%ymm0, %%ymm0\n\t"
		"vminpd       %%ymm5, %%ymm0, %%ymm0\n\t"
		"vmaxpd       %%ymm6, %%ymm0, %%ymm0\n\t"
		"vandpd       %%ymm7, %%ymm0, %%ymm0\n\t"      // zero NaN lanes
		"vcvtpd2dq    %%ymm0, %%xmm2\n\t"
		// High 4 lanes
		"vmovdqu      32(%[in]), %%ymm1\n\t"
		"vcmppd       $0, %%ymm1, %%ymm1, %%ymm7\n\t"
		"vmulpd       %%ymm4, %%ymm1, %%ymm1\n\t"
		"vminpd       %%ymm5, %%ymm1, %%ymm1\n\t"
		"vmaxpd       %%ymm6, %%ymm1, %%ymm1\n\t"
		"vandpd       %%ymm7, %%ymm1, %%ymm1\n\t"
		"vcvtpd2dq    %%ymm1, %%xmm3\n\t"
		"vmovdqu      %%xmm2, (%[out])\n\t"
		"vmovdqu      %%xmm3, 16(%[out])\n\t"
		:
		: [in]"r"(in), [out]"r"(out),
		  [d10k]"m"(d10k), [dmax]"m"(dmax), [dmin]"m"(dmin)
		: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "memory"
	);
}

// 8 ticks -> 8 Ternary {-1, 0, +1} via pure integer YMM inline asm
UDEC_CONV_AVX2_TARGET
inline void ticks8_to_ternary8_avx2(const int32_t in[8], int32_t thresh, int8_t out[8]) noexcept {
	if (thresh < 1) thresh = 1;
	if (thresh > UDEC2_MAX_TICK) thresh = UDEC2_MAX_TICK;
	const int32_t thM1 = thresh - 1;
	const int32_t nthP1 = -thresh + 1;
	const int32_t c_p1 = 1;
	const int32_t c_n1 = -1;
	__asm__ volatile(
		"vmovdqu      (%[in]), %%ymm0\n\t"
		"vpbroadcastd %[thm1], %%ymm1\n\t"
		"vpbroadcastd %[nthp1], %%ymm2\n\t"
		// posMask = (in > thresh - 1)
		"vpcmpgtd     %%ymm1, %%ymm0, %%ymm3\n\t"
		// negMask = (-thresh + 1 > in) => (in < -thresh + 1) => (in <= -thresh)
		"vpcmpgtd     %%ymm0, %%ymm2, %%ymm4\n\t"
		"vpbroadcastd %[p1], %%ymm5\n\t"
		"vpbroadcastd %[n1], %%ymm6\n\t"
		"vpand        %%ymm5, %%ymm3, %%ymm3\n\t"
		"vpand        %%ymm6, %%ymm4, %%ymm4\n\t"
		"vpaddd       %%ymm4, %%ymm3, %%ymm3\n\t"
		// Pack 8x int32 -> 8x int16 -> 8x int8
		"vextracti128 $1, %%ymm3, %%xmm4\n\t"
		"vpackssdw    %%xmm4, %%xmm3, %%xmm3\n\t"
		"vpacksswb    %%xmm3, %%xmm3, %%xmm3\n\t"
		"vmovq        %%xmm3, (%[out])\n\t"
		:
		: [in]"r"(in), [out]"r"(out),
		  [thm1]"m"(thM1), [nthp1]"m"(nthP1), [p1]"m"(c_p1), [n1]"m"(c_n1)
		: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "memory"
	);
}

// 8 ticks -> 8 symmetric INT8 [-127, 127] via YMM inline asm
UDEC_CONV_AVX2_TARGET
inline void ticks8_to_int8_8_avx2_unguarded(const int32_t in[8], int8_t out[8]) noexcept;
UDEC_CONV_AVX2_TARGET
inline void ticks8_to_int8_8_avx2(const int32_t in[8], int8_t out[8]) noexcept {
	const MxcsrRneGuard mxcsrGuard;
	ticks8_to_int8_8_avx2_unguarded(in, out);
}
UDEC_CONV_AVX2_TARGET
inline void ticks8_to_int8_8_avx2_unguarded(const int32_t in[8], int8_t out[8]) noexcept {
	const double d10k = 10000.0;
	const int32_t c_max = 127;
	const int32_t c_min = -127;
	__asm__ volatile(
		"vbroadcastsd %[d10k], %%ymm4\n\t"
		"vcvtdq2pd    (%[in]), %%ymm0\n\t"
		"vcvtdq2pd    16(%[in]), %%ymm1\n\t"
		"vdivpd       %%ymm4, %%ymm0, %%ymm0\n\t"
		"vdivpd       %%ymm4, %%ymm1, %%ymm1\n\t"
		"vcvtpd2dq    %%ymm0, %%xmm2\n\t"
		"vcvtpd2dq    %%ymm1, %%xmm3\n\t"
		"vinserti128  $1, %%xmm3, %%ymm2, %%ymm2\n\t"
		"vpbroadcastd %[cmax], %%ymm5\n\t"
		"vpbroadcastd %[cmin], %%ymm6\n\t"
		"vpminsd      %%ymm5, %%ymm2, %%ymm2\n\t"
		"vpmaxsd      %%ymm6, %%ymm2, %%ymm2\n\t"
		"vextracti128 $1, %%ymm2, %%xmm3\n\t"
		"vpackssdw    %%xmm3, %%xmm2, %%xmm2\n\t"
		"vpacksswb    %%xmm2, %%xmm2, %%xmm2\n\t"
		"vmovq        %%xmm2, (%[out])\n\t"
		:
		: [in]"r"(in), [out]"r"(out),
		  [d10k]"m"(d10k), [cmax]"m"(c_max), [cmin]"m"(c_min)
		: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "memory"
	);
}

// 8 ticks -> 8 symmetric INT4 [-7, +7] via YMM inline asm
UDEC_CONV_AVX2_TARGET
inline void ticks8_to_int4_8_avx2_unguarded(const int32_t in[8], int8_t out[8]) noexcept;
UDEC_CONV_AVX2_TARGET
inline void ticks8_to_int4_8_avx2(const int32_t in[8], int8_t out[8]) noexcept {
	const MxcsrRneGuard mxcsrGuard;
	ticks8_to_int4_8_avx2_unguarded(in, out);
}
UDEC_CONV_AVX2_TARGET
inline void ticks8_to_int4_8_avx2_unguarded(const int32_t in[8], int8_t out[8]) noexcept {
	const double d10k = 10000.0;
	const int32_t c_max = 7;
	const int32_t c_min = -7;
	__asm__ volatile(
		"vbroadcastsd %[d10k], %%ymm4\n\t"
		"vcvtdq2pd    (%[in]), %%ymm0\n\t"
		"vcvtdq2pd    16(%[in]), %%ymm1\n\t"
		"vdivpd       %%ymm4, %%ymm0, %%ymm0\n\t"
		"vdivpd       %%ymm4, %%ymm1, %%ymm1\n\t"
		"vcvtpd2dq    %%ymm0, %%xmm2\n\t"
		"vcvtpd2dq    %%ymm1, %%xmm3\n\t"
		"vinserti128  $1, %%xmm3, %%ymm2, %%ymm2\n\t"
		"vpbroadcastd %[cmax], %%ymm5\n\t"
		"vpbroadcastd %[cmin], %%ymm6\n\t"
		"vpminsd      %%ymm5, %%ymm2, %%ymm2\n\t"
		"vpmaxsd      %%ymm6, %%ymm2, %%ymm2\n\t"
		"vextracti128 $1, %%ymm2, %%xmm3\n\t"
		"vpackssdw    %%xmm3, %%xmm2, %%xmm2\n\t"
		"vpacksswb    %%xmm2, %%xmm2, %%xmm2\n\t"
		"vmovq        %%xmm2, (%[out])\n\t"
		:
		: [in]"r"(in), [out]"r"(out),
		  [d10k]"m"(d10k), [cmax]"m"(c_max), [cmin]"m"(c_min)
		: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "memory"
	);
}

#endif // UDEC_ENABLE_AVX2

#if defined(UDEC_ENABLE_AVX)
// ----------------------------------------------------------------------------
//  AVX (1.0) Inline Assembly (256-bit YMM FP64 + 128-bit VEX XMM Integer)
// ----------------------------------------------------------------------------

UDEC_CONV_AVX_TARGET
inline void ticks4_to_fp64_bits_avx_unguarded(const int32_t in[4], uint64_t out[4]) noexcept {
	const double d10k = 10000.0;
	__asm__ volatile(
		"vbroadcastsd %[d10k], %%ymm4\n\t"
		"vcvtdq2pd    (%[in]), %%ymm0\n\t"
		"vdivpd       %%ymm4, %%ymm0, %%ymm0\n\t"
		"vmovupd      %%ymm0, (%[out])\n\t"
		"vzeroupper\n\t"
		:
		: [in]"r"(in), [out]"r"(out), [d10k]"m"(d10k)
		: "ymm0", "ymm4", "memory"
	);
}

UDEC_CONV_AVX_TARGET
inline void ticks4_to_fp32_bits_avx_unguarded(const int32_t in[4], uint32_t out[4]) noexcept {
	const double d10k = 10000.0;
	__asm__ volatile(
		"vbroadcastsd %[d10k], %%ymm4\n\t"
		"vcvtdq2pd    (%[in]), %%ymm0\n\t"
		"vdivpd       %%ymm4, %%ymm0, %%ymm0\n\t"
		"vcvtpd2ps    %%ymm0, %%xmm0\n\t"
		"vmovups      %%xmm0, (%[out])\n\t"
		"vzeroupper\n\t"
		:
		: [in]"r"(in), [out]"r"(out), [d10k]"m"(d10k)
		: "ymm0", "ymm4", "memory"
	);
}

UDEC_CONV_AVX_TARGET
inline void fp32_bits4_to_ticks4_avx_unguarded(const uint32_t in[4], int32_t out[4]) noexcept {
	const double d10k = 10000.0;
	const double dmax = static_cast<double>(UDEC2_MAX_TICK);
	const double dmin = static_cast<double>(UDEC2_MIN_TICK);
	__asm__ volatile(
		"vbroadcastsd %[d10k], %%ymm4\n\t"
		"vbroadcastsd %[dmax], %%ymm5\n\t"
		"vbroadcastsd %[dmin], %%ymm6\n\t"
		"vcvtps2pd    (%[in]), %%ymm0\n\t"
		"vcmppd       $0, %%ymm0, %%ymm0, %%ymm7\n\t"
		"vmulpd       %%ymm4, %%ymm0, %%ymm0\n\t"
		"vminpd       %%ymm5, %%ymm0, %%ymm0\n\t"
		"vmaxpd       %%ymm6, %%ymm0, %%ymm0\n\t"
		"vandpd       %%ymm7, %%ymm0, %%ymm0\n\t"
		"vcvtpd2dq    %%ymm0, %%xmm2\n\t"
		"vmovdqu      %%xmm2, (%[out])\n\t"
		"vzeroupper\n\t"
		:
		: [in]"r"(in), [out]"r"(out), [d10k]"m"(d10k), [dmax]"m"(dmax), [dmin]"m"(dmin)
		: "ymm0", "ymm2", "ymm4", "ymm5", "ymm6", "ymm7", "memory"
	);
}

UDEC_CONV_AVX_TARGET
inline void ticks4_to_bf16_bits_avx_unguarded(const int32_t in[4], uint16_t out[4]) noexcept {
	// Convert two ticks at a time with 128-bit VEX instructions, matching the
	// SSE4.2 BF16 kernel, and pack all four uint16_t outputs directly in XMM
	// registers (avoiding a stack tmp[4] bounce and scalar store-merging loop).
	alignas(16) static constexpr double   d10k[2]   = { 10000.0, 10000.0 };
	alignas(16) static constexpr uint64_t c_abs[2]  = { 0x7FFFFFFFFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL };
	alignas(16) static constexpr uint64_t c_sgn[2]  = { 0x8000000000000000ULL, 0x8000000000000000ULL };
	alignas(16) static constexpr uint64_t c_rb[2]   = { 896ULL << 52, 896ULL << 52 };
	alignas(16) static constexpr uint64_t c_half[2] = { 0x00000FFFFFFFFFFFULL, 0x00000FFFFFFFFFFFULL };
	alignas(16) static constexpr uint64_t c_one[2]  = { 1ULL, 1ULL };
	__asm__ volatile(
		"vmovapd  (%[d10k]), %%xmm4\n\t"
		"vmovdqa  (%[cabs]), %%xmm5\n\t"
		"vmovdqa  (%[csgn]), %%xmm6\n\t"
		"vmovdqa  (%[crb]),  %%xmm7\n\t"
		"vmovdqa  (%[chf]),  %%xmm8\n\t"
		"vmovdqa  (%[cone]), %%xmm9\n\t"
		"vpxor    %%xmm10, %%xmm10, %%xmm10\n\t"
		// Low 2 lanes -> xmm3 low 64 bits as two uint32_t in [0, 65535]
		"vcvtdq2pd 0(%[in]), %%xmm0\n\t"
		"vdivpd    %%xmm4, %%xmm0, %%xmm0\n\t"
		"vmovdqa   %%xmm0, %%xmm1\n\t"
		"vpand     %%xmm5, %%xmm1, %%xmm1\n\t"
		"vmovdqa   %%xmm1, %%xmm11\n\t"
		"vpcmpeqq  %%xmm10, %%xmm11, %%xmm11\n\t"
		"vpsubq    %%xmm7, %%xmm1, %%xmm1\n\t"
		"vmovdqa   %%xmm1, %%xmm2\n\t"
		"vpsrlq    $45, %%xmm2, %%xmm2\n\t"
		"vpand     %%xmm9, %%xmm2, %%xmm2\n\t"
		"vpaddq    %%xmm8, %%xmm2, %%xmm2\n\t"
		"vpaddq    %%xmm2, %%xmm1, %%xmm1\n\t"
		"vpsrlq    $45, %%xmm1, %%xmm1\n\t"
		"vpand     %%xmm6, %%xmm0, %%xmm0\n\t"
		"vpsrlq    $48, %%xmm0, %%xmm0\n\t"
		"vpor      %%xmm0, %%xmm1, %%xmm1\n\t"
		"vpandn    %%xmm1, %%xmm11, %%xmm11\n\t"
		"vpshufd   $0x08, %%xmm11, %%xmm3\n\t"
		// High 2 lanes -> xmm11 low 64 bits as two uint32_t in [0, 65535]
		"vcvtdq2pd 8(%[in]), %%xmm0\n\t"
		"vdivpd    %%xmm4, %%xmm0, %%xmm0\n\t"
		"vmovdqa   %%xmm0, %%xmm1\n\t"
		"vpand     %%xmm5, %%xmm1, %%xmm1\n\t"
		"vmovdqa   %%xmm1, %%xmm11\n\t"
		"vpcmpeqq  %%xmm10, %%xmm11, %%xmm11\n\t"
		"vpsubq    %%xmm7, %%xmm1, %%xmm1\n\t"
		"vmovdqa   %%xmm1, %%xmm2\n\t"
		"vpsrlq    $45, %%xmm2, %%xmm2\n\t"
		"vpand     %%xmm9, %%xmm2, %%xmm2\n\t"
		"vpaddq    %%xmm8, %%xmm2, %%xmm2\n\t"
		"vpaddq    %%xmm2, %%xmm1, %%xmm1\n\t"
		"vpsrlq    $45, %%xmm1, %%xmm1\n\t"
		"vpand     %%xmm6, %%xmm0, %%xmm0\n\t"
		"vpsrlq    $48, %%xmm0, %%xmm0\n\t"
		"vpor      %%xmm0, %%xmm1, %%xmm1\n\t"
		"vpandn    %%xmm1, %%xmm11, %%xmm11\n\t"
		"vpshufd   $0x08, %%xmm11, %%xmm11\n\t"
		// Pack four [0..65535] dwords into four uint16_t and store directly
		"vpunpcklqdq %%xmm11, %%xmm3, %%xmm3\n\t"
		"vpackusdw %%xmm3, %%xmm3, %%xmm3\n\t"
		"vmovq     %%xmm3, (%[out])\n\t"
		"vzeroupper\n\t"
		: "=m"(*reinterpret_cast<uint16_t (*)[4]>(out))
		: [in]"r"(in), [out]"r"(out), [d10k]"r"(d10k),
		  [cabs]"r"(c_abs), [csgn]"r"(c_sgn), [crb]"r"(c_rb),
		  [chf]"r"(c_half), [cone]"r"(c_one),
		  "m"(*reinterpret_cast<const int32_t (*)[4]>(in))
		: "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
		  "xmm8", "xmm9", "xmm10", "xmm11", "memory"
	);
}
UDEC_CONV_AVX_TARGET
inline void ticks4_to_ternary4_avx(const int32_t in[4], int32_t thresh, int8_t out[4]) noexcept {
	if (thresh < 1) thresh = 1;
	if (thresh > UDEC2_MAX_TICK) thresh = UDEC2_MAX_TICK;
	const int32_t thM1 = thresh - 1;
	const int32_t nthP1 = -thresh + 1;
	alignas(16) const int32_t vthm1[4] = { thM1, thM1, thM1, thM1 };
	alignas(16) const int32_t vnthp1[4] = { nthP1, nthP1, nthP1, nthP1 };
	alignas(16) static constexpr int32_t vp1[4] = { 1, 1, 1, 1 };
	alignas(16) static constexpr int32_t vn1[4] = { -1, -1, -1, -1 };
	__asm__ volatile(
		"vmovdqu  (%[in]), %%xmm0\n\t"
		"vmovdqa  (%[thm1]), %%xmm1\n\t"
		"vmovdqa  (%[nthp1]), %%xmm2\n\t"
		"vpcmpgtd %%xmm1, %%xmm0, %%xmm3\n\t"
		"vpcmpgtd %%xmm0, %%xmm2, %%xmm4\n\t"
		"vpand    (%[p1]), %%xmm3, %%xmm3\n\t"
		"vpand    (%[n1]), %%xmm4, %%xmm4\n\t"
		"vpaddd   %%xmm4, %%xmm3, %%xmm3\n\t"
		"vpackssdw %%xmm3, %%xmm3, %%xmm3\n\t"
		"vpacksswb %%xmm3, %%xmm3, %%xmm3\n\t"
		"vmovd    %%xmm3, (%[out])\n\t"
		:
		: [in]"r"(in), [out]"r"(out), [thm1]"r"(vthm1), [nthp1]"r"(vnthp1), [p1]"r"(vp1), [n1]"r"(vn1)
		: "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "memory"
	);
}

UDEC_CONV_AVX_TARGET
inline void ticks4_to_int8_4_avx_unguarded(const int32_t in[4], int8_t out[4]) noexcept {
	const double d10k = 10000.0;
	alignas(16) static constexpr int32_t cmax[4] = { 127, 127, 127, 127 };
	alignas(16) static constexpr int32_t cmin[4] = { -127, -127, -127, -127 };
	__asm__ volatile(
		"vbroadcastsd %[d10k], %%ymm4\n\t"
		"vcvtdq2pd    (%[in]), %%ymm0\n\t"
		"vdivpd       %%ymm4, %%ymm0, %%ymm0\n\t"
		"vcvtpd2dq    %%ymm0, %%xmm2\n\t"
		"vzeroupper\n\t"
		"vpminsd      (%[cmax]), %%xmm2, %%xmm2\n\t"
		"vpmaxsd      (%[cmin]), %%xmm2, %%xmm2\n\t"
		"vpackssdw    %%xmm2, %%xmm2, %%xmm2\n\t"
		"vpacksswb    %%xmm2, %%xmm2, %%xmm2\n\t"
		"vmovd        %%xmm2, (%[out])\n\t"
		:
		: [in]"r"(in), [out]"r"(out), [d10k]"m"(d10k), [cmax]"r"(cmax), [cmin]"r"(cmin)
		: "ymm0", "ymm4", "xmm2", "memory"
	);
}

UDEC_CONV_AVX_TARGET
inline void ticks4_to_int4_4_avx_unguarded(const int32_t in[4], int8_t out[4]) noexcept {
	const double d10k = 10000.0;
	alignas(16) static constexpr int32_t cmax[4] = { 7, 7, 7, 7 };
	alignas(16) static constexpr int32_t cmin[4] = { -7, -7, -7, -7 };
	__asm__ volatile(
		"vbroadcastsd %[d10k], %%ymm4\n\t"
		"vcvtdq2pd    (%[in]), %%ymm0\n\t"
		"vdivpd       %%ymm4, %%ymm0, %%ymm0\n\t"
		"vcvtpd2dq    %%ymm0, %%xmm2\n\t"
		"vzeroupper\n\t"
		"vpminsd      (%[cmax]), %%xmm2, %%xmm2\n\t"
		"vpmaxsd      (%[cmin]), %%xmm2, %%xmm2\n\t"
		"vpackssdw    %%xmm2, %%xmm2, %%xmm2\n\t"
		"vpacksswb    %%xmm2, %%xmm2, %%xmm2\n\t"
		"vmovd        %%xmm2, (%[out])\n\t"
		:
		: [in]"r"(in), [out]"r"(out), [d10k]"m"(d10k), [cmax]"r"(cmax), [cmin]"r"(cmin)
		: "ymm0", "ymm4", "xmm2", "memory"
	);
}
#endif // UDEC_ENABLE_AVX

#if defined(UDEC_ENABLE_SSE42)
// ----------------------------------------------------------------------------
//  SSE4.1 / SSE4.2 Inline Assembly (128-bit XMM)
// ----------------------------------------------------------------------------

UDEC_CONV_SSE42_TARGET
inline void ticks4_to_fp64_bits_sse42_unguarded(const int32_t in[4], uint64_t out[4]) noexcept {
	alignas(16) static constexpr double d10k[2] = { 10000.0, 10000.0 };
	__asm__ volatile(
		"movapd   (%[d10k]), %%xmm4\n\t"
		"cvtdq2pd 0(%[in]),  %%xmm0\n\t"
		"cvtdq2pd 8(%[in]),  %%xmm1\n\t"
		"divpd    %%xmm4, %%xmm0\n\t"
		"divpd    %%xmm4, %%xmm1\n\t"
		"movupd   %%xmm0, 0(%[out])\n\t"
		"movupd   %%xmm1, 16(%[out])\n\t"
		:
		: [in]"r"(in), [out]"r"(out), [d10k]"r"(d10k)
		: "xmm0", "xmm1", "xmm4", "memory"
	);
}

UDEC_CONV_SSE42_TARGET
inline void ticks4_to_fp32_bits_sse42_unguarded(const int32_t in[4], uint32_t out[4]) noexcept {
	alignas(16) static constexpr double d10k[2] = { 10000.0, 10000.0 };
	__asm__ volatile(
		"movapd   (%[d10k]), %%xmm4\n\t"
		"cvtdq2pd 0(%[in]),  %%xmm0\n\t"
		"cvtdq2pd 8(%[in]),  %%xmm1\n\t"
		"divpd    %%xmm4, %%xmm0\n\t"
		"divpd    %%xmm4, %%xmm1\n\t"
		"cvtpd2ps %%xmm0, %%xmm0\n\t"
		"cvtpd2ps %%xmm1, %%xmm1\n\t"
		"movlhps  %%xmm1, %%xmm0\n\t"
		"movups   %%xmm0, (%[out])\n\t"
		:
		: [in]"r"(in), [out]"r"(out), [d10k]"r"(d10k)
		: "xmm0", "xmm1", "xmm4", "memory"
	);
}

UDEC_CONV_SSE42_TARGET
inline void fp32_bits4_to_ticks4_sse42_unguarded(const uint32_t in[4], int32_t out[4]) noexcept {
	alignas(16) static constexpr double d10k[2] = { 10000.0, 10000.0 };
	alignas(16) static constexpr double dmax[2] = { static_cast<double>(UDEC2_MAX_TICK), static_cast<double>(UDEC2_MAX_TICK) };
	alignas(16) static constexpr double dmin[2] = { static_cast<double>(UDEC2_MIN_TICK), static_cast<double>(UDEC2_MIN_TICK) };
	__asm__ volatile(
		"movapd   (%[d10k]), %%xmm4\n\t"
		"movapd   (%[dmax]), %%xmm5\n\t"
		"movapd   (%[dmin]), %%xmm6\n\t"
		"cvtps2pd 0(%[in]),  %%xmm0\n\t"
		"movapd   %%xmm0,    %%xmm7\n\t"
		"cmppd    $0, %%xmm0, %%xmm7\n\t"
		"mulpd    %%xmm4, %%xmm0\n\t"
		"minpd    %%xmm5, %%xmm0\n\t"
		"maxpd    %%xmm6, %%xmm0\n\t"
		"andpd    %%xmm7, %%xmm0\n\t"
		"cvtpd2dq %%xmm0, %%xmm2\n\t"
		"cvtps2pd 8(%[in]),  %%xmm1\n\t"
		"movapd   %%xmm1,    %%xmm7\n\t"
		"cmppd    $0, %%xmm1, %%xmm7\n\t"
		"mulpd    %%xmm4, %%xmm1\n\t"
		"minpd    %%xmm5, %%xmm1\n\t"
		"maxpd    %%xmm6, %%xmm1\n\t"
		"andpd    %%xmm7, %%xmm1\n\t"
		"cvtpd2dq %%xmm1, %%xmm3\n\t"
		"punpcklqdq %%xmm3, %%xmm2\n\t"
		"movdqu   %%xmm2, (%[out])\n\t"
		:
		: [in]"r"(in), [out]"r"(out), [d10k]"r"(d10k), [dmax]"r"(dmax), [dmin]"r"(dmin)
		: "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "memory"
	);
}

UDEC_CONV_SSE42_TARGET
inline void ticks4_to_bf16_bits_sse42_unguarded(const int32_t in[4], uint16_t out[4]) noexcept {
	alignas(16) static constexpr double   d10k[2]   = { 10000.0, 10000.0 };
	alignas(16) static constexpr uint64_t c_abs[2]  = { 0x7FFFFFFFFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL };
	alignas(16) static constexpr uint64_t c_sgn[2]  = { 0x8000000000000000ULL, 0x8000000000000000ULL };
	alignas(16) static constexpr uint64_t c_rb[2]   = { 896ULL << 52, 896ULL << 52 };
	alignas(16) static constexpr uint64_t c_half[2] = { 0x00000FFFFFFFFFFFULL, 0x00000FFFFFFFFFFFULL };
	alignas(16) static constexpr uint64_t c_one[2]  = { 1ULL, 1ULL };
	alignas(16) uint64_t tmp[4];
	__asm__ volatile(
		"movapd  (%[d10k]), %%xmm4\n\t"
		"movdqa  (%[cabs]), %%xmm5\n\t"
		"movdqa  (%[csgn]), %%xmm6\n\t"
		"movdqa  (%[crb]),  %%xmm7\n\t"
		"movdqa  (%[chf]),  %%xmm8\n\t"
		"movdqa  (%[cone]), %%xmm9\n\t"
		"pxor    %%xmm10, %%xmm10\n\t"
		// Low 2 lanes
		"cvtdq2pd 0(%[in]), %%xmm0\n\t"
		"divpd    %%xmm4, %%xmm0\n\t"
		"movdqa   %%xmm0, %%xmm1\n\t"
		"pand     %%xmm5, %%xmm1\n\t"
		"movdqa   %%xmm1, %%xmm11\n\t"
		"pcmpeqq  %%xmm10, %%xmm11\n\t"
		"psubq    %%xmm7, %%xmm1\n\t"
		"movdqa   %%xmm1, %%xmm2\n\t"
		"psrlq    $45, %%xmm2\n\t"
		"pand     %%xmm9, %%xmm2\n\t"
		"paddq    %%xmm8, %%xmm2\n\t"
		"paddq    %%xmm2, %%xmm1\n\t"
		"psrlq    $45, %%xmm1\n\t"
		"pand     %%xmm6, %%xmm0\n\t"
		"psrlq    $48, %%xmm0\n\t"
		"por      %%xmm0, %%xmm1\n\t"
		"pandn    %%xmm1, %%xmm11\n\t"
		"movdqa   %%xmm11, 0(%[tmp])\n\t"
		// High 2 lanes
		"cvtdq2pd 8(%[in]), %%xmm0\n\t"
		"divpd    %%xmm4, %%xmm0\n\t"
		"movdqa   %%xmm0, %%xmm1\n\t"
		"pand     %%xmm5, %%xmm1\n\t"
		"movdqa   %%xmm1, %%xmm11\n\t"
		"pcmpeqq  %%xmm10, %%xmm11\n\t"
		"psubq    %%xmm7, %%xmm1\n\t"
		"movdqa   %%xmm1, %%xmm2\n\t"
		"psrlq    $45, %%xmm2\n\t"
		"pand     %%xmm9, %%xmm2\n\t"
		"paddq    %%xmm8, %%xmm2\n\t"
		"paddq    %%xmm2, %%xmm1\n\t"
		"psrlq    $45, %%xmm1\n\t"
		"pand     %%xmm6, %%xmm0\n\t"
		"psrlq    $48, %%xmm0\n\t"
		"por      %%xmm0, %%xmm1\n\t"
		"pandn    %%xmm1, %%xmm11\n\t"
		"movdqa   %%xmm11, 16(%[tmp])\n\t"
		:
		: [in]"r"(in), [tmp]"r"(tmp), [d10k]"r"(d10k),
		  [cabs]"r"(c_abs), [csgn]"r"(c_sgn), [crb]"r"(c_rb),
		  [chf]"r"(c_half), [cone]"r"(c_one)
		: "xmm0", "xmm1", "xmm2", "xmm4", "xmm5", "xmm6", "xmm7",
		  "xmm8", "xmm9", "xmm10", "xmm11", "memory"
	);
	for (int k = 0; k < 4; ++k) out[k] = static_cast<uint16_t>(tmp[k]);
}

UDEC_CONV_SSE42_TARGET
inline void ticks4_to_ternary4_sse42(const int32_t in[4], int32_t thresh, int8_t out[4]) noexcept {
	if (thresh < 1) thresh = 1;
	if (thresh > UDEC2_MAX_TICK) thresh = UDEC2_MAX_TICK;
	const int32_t thM1 = thresh - 1;
	const int32_t nthP1 = -thresh + 1;
	alignas(16) const int32_t vthm1[4] = { thM1, thM1, thM1, thM1 };
	alignas(16) const int32_t vnthp1[4] = { nthP1, nthP1, nthP1, nthP1 };
	alignas(16) static constexpr int32_t vp1[4] = { 1, 1, 1, 1 };
	alignas(16) static constexpr int32_t vn1[4] = { -1, -1, -1, -1 };
	__asm__ volatile(
		"movdqu   (%[in]), %%xmm0\n\t"
		"movdqa   %%xmm0, %%xmm3\n\t"
		"pcmpgtd  (%[thm1]), %%xmm3\n\t"
		"movdqa   (%[nthp1]), %%xmm4\n\t"
		"pcmpgtd  %%xmm0, %%xmm4\n\t"
		"pand     (%[p1]), %%xmm3\n\t"
		"pand     (%[n1]), %%xmm4\n\t"
		"paddd    %%xmm4, %%xmm3\n\t"
		"packssdw %%xmm3, %%xmm3\n\t"
		"packsswb %%xmm3, %%xmm3\n\t"
		"movd     %%xmm3, (%[out])\n\t"
		:
		: [in]"r"(in), [out]"r"(out), [thm1]"r"(vthm1), [nthp1]"r"(vnthp1), [p1]"r"(vp1), [n1]"r"(vn1)
		: "xmm0", "xmm3", "xmm4", "memory"
	);
}

UDEC_CONV_SSE42_TARGET
inline void ticks4_to_int8_4_sse42_unguarded(const int32_t in[4], int8_t out[4]) noexcept {
	alignas(16) static constexpr double d10k[2] = { 10000.0, 10000.0 };
	alignas(16) static constexpr int32_t cmax[4] = { 127, 127, 127, 127 };
	alignas(16) static constexpr int32_t cmin[4] = { -127, -127, -127, -127 };
	__asm__ volatile(
		"movapd     (%[d10k]), %%xmm4\n\t"
		"cvtdq2pd   0(%[in]), %%xmm0\n\t"
		"cvtdq2pd   8(%[in]), %%xmm1\n\t"
		"divpd      %%xmm4, %%xmm0\n\t"
		"divpd      %%xmm4, %%xmm1\n\t"
		"cvtpd2dq   %%xmm0, %%xmm2\n\t"
		"cvtpd2dq   %%xmm1, %%xmm3\n\t"
		"punpcklqdq %%xmm3, %%xmm2\n\t"
		"pminsd     (%[cmax]), %%xmm2\n\t"
		"pmaxsd     (%[cmin]), %%xmm2\n\t"
		"packssdw   %%xmm2, %%xmm2\n\t"
		"packsswb   %%xmm2, %%xmm2\n\t"
		"movd       %%xmm2, (%[out])\n\t"
		:
		: [in]"r"(in), [out]"r"(out), [d10k]"r"(d10k), [cmax]"r"(cmax), [cmin]"r"(cmin)
		: "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "memory"
	);
}

UDEC_CONV_SSE42_TARGET
inline void ticks4_to_int4_4_sse42_unguarded(const int32_t in[4], int8_t out[4]) noexcept {
	alignas(16) static constexpr double d10k[2] = { 10000.0, 10000.0 };
	alignas(16) static constexpr int32_t cmax[4] = { 7, 7, 7, 7 };
	alignas(16) static constexpr int32_t cmin[4] = { -7, -7, -7, -7 };
	__asm__ volatile(
		"movapd     (%[d10k]), %%xmm4\n\t"
		"cvtdq2pd   0(%[in]), %%xmm0\n\t"
		"cvtdq2pd   8(%[in]), %%xmm1\n\t"
		"divpd      %%xmm4, %%xmm0\n\t"
		"divpd      %%xmm4, %%xmm1\n\t"
		"cvtpd2dq   %%xmm0, %%xmm2\n\t"
		"cvtpd2dq   %%xmm1, %%xmm3\n\t"
		"punpcklqdq %%xmm3, %%xmm2\n\t"
		"pminsd     (%[cmax]), %%xmm2\n\t"
		"pmaxsd     (%[cmin]), %%xmm2\n\t"
		"packssdw   %%xmm2, %%xmm2\n\t"
		"packsswb   %%xmm2, %%xmm2\n\t"
		"movd       %%xmm2, (%[out])\n\t"
		:
		: [in]"r"(in), [out]"r"(out), [d10k]"r"(d10k), [cmax]"r"(cmax), [cmin]"r"(cmin)
		: "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "memory"
	);
}
#endif // UDEC_ENABLE_SSE42
} // namespace asm_kernels
#endif // __x86_64__ && (GNUC || clang) && (UDEC_ENABLE_AVX512 || UDEC_ENABLE_AVX2 || UDEC_ENABLE_AVX || UDEC_ENABLE_SSE42)

// ============================================================================
//  4. Dispatched Batch APIs (Auto-selects AVX-512 / AVX2 / Scalar)
// ============================================================================
namespace batch_detail {
inline void unpack_udec2_16(const UDecimal<2, 2>* src, int32_t ticks[16]) noexcept {
	for (size_t k = 0; k < 16; ++k) ticks[k] = detail::udec2_to_tick(src[k]);
}
inline void pack_udec2_16(const int32_t ticks[16], UDecimal<2, 2>* dst) noexcept {
	for (size_t k = 0; k < 16; ++k) dst[k] = detail::tick_to_udec2(ticks[k]);
}
} // namespace batch_detail

// Batch UDecimal<2,2> -> FP64 bits
inline void udec2_to_fp64_bits_batch(const UDecimal<2, 2>* in, uint64_t* out, size_t n) noexcept {
	if (!in || !out || n == 0) return;
	size_t i = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDA_ARCH__) && \
    (defined(UDEC_ENABLE_AVX512) || defined(UDEC_ENABLE_AVX2) || defined(UDEC_ENABLE_AVX) || defined(UDEC_ENABLE_SSE42))
	const UDecBackend eff = udec_effective_backend();
#if defined(UDEC_ENABLE_AVX512)
	if (eff == UDecBackend::Avx512) {
		alignas(64) int32_t tbuf[16];
		for (; i + 16 <= n; i += 16) {
			batch_detail::unpack_udec2_16(in + i, tbuf);
			asm_kernels::ticks16_to_fp64_bits_avx512(tbuf, out + i);
		}
	}
#endif
#if defined(UDEC_ENABLE_AVX2)
	if (eff == UDecBackend::Avx2) {
		const asm_kernels::MxcsrRneGuard mxcsrGuard;
		alignas(32) int32_t tbuf[8];
		for (; i + 8 <= n; i += 8) {
			for (size_t k = 0; k < 8; ++k) tbuf[k] = detail::udec2_to_tick(in[i + k]);
			asm_kernels::ticks8_to_fp64_bits_avx2_unguarded(tbuf, out + i);
		}
	}
#endif
#if defined(UDEC_ENABLE_AVX)
	if (eff == UDecBackend::Avx) {
		const asm_kernels::MxcsrRneGuard mxcsrGuard;
		alignas(16) int32_t tbuf[4];
		for (; i + 4 <= n; i += 4) {
			for (size_t k = 0; k < 4; ++k) tbuf[k] = detail::udec2_to_tick(in[i + k]);
			asm_kernels::ticks4_to_fp64_bits_avx_unguarded(tbuf, out + i);
		}
	}
#endif
#if defined(UDEC_ENABLE_SSE42)
	if (eff == UDecBackend::Sse42) {
		const asm_kernels::MxcsrRneGuard mxcsrGuard;
		alignas(16) int32_t tbuf[4];
		for (; i + 4 <= n; i += 4) {
			for (size_t k = 0; k < 4; ++k) tbuf[k] = detail::udec2_to_tick(in[i + k]);
			asm_kernels::ticks4_to_fp64_bits_sse42_unguarded(tbuf, out + i);
		}
	}
#endif
#endif
	for (; i < n; ++i) out[i] = udec2_to_fp64_bits_scalar(in[i]);
}

// Batch FP64 bits -> UDecimal<2,2>
inline void fp64_bits_to_udec2_batch(const uint64_t* in, UDecimal<2, 2>* out, size_t n) noexcept {
	if (!in || !out || n == 0) return;
	// Arbitrary 53-bit FP64 inputs near .00005 midpoints can double-round under
	// hardware vmulpd(x, 10000.0); use the exact 128-bit integer unpacker here.
	// (FP32->UDec2 stays AVX-512 exact because 24 + 14 = 38 <= 53 mantissa bits.)
	for (size_t i = 0; i < n; ++i) out[i] = fp64_bits_to_udec2_scalar(in[i]);
}

// Batch UDecimal<2,2> -> FP32 bits
inline void udec2_to_fp32_bits_batch(const UDecimal<2, 2>* in, uint32_t* out, size_t n) noexcept {
	if (!in || !out || n == 0) return;
	size_t i = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDA_ARCH__) && \
    (defined(UDEC_ENABLE_AVX512) || defined(UDEC_ENABLE_AVX2) || defined(UDEC_ENABLE_AVX) || defined(UDEC_ENABLE_SSE42))
	const UDecBackend eff = udec_effective_backend();
#if defined(UDEC_ENABLE_AVX512)
	if (eff == UDecBackend::Avx512) {
		alignas(64) int32_t tbuf[16];
		for (; i + 16 <= n; i += 16) {
			batch_detail::unpack_udec2_16(in + i, tbuf);
			asm_kernels::ticks16_to_fp32_bits_avx512(tbuf, out + i);
		}
	}
#endif
#if defined(UDEC_ENABLE_AVX2)
	if (eff == UDecBackend::Avx2) {
		const asm_kernels::MxcsrRneGuard mxcsrGuard;
		alignas(32) int32_t tbuf[8];
		for (; i + 8 <= n; i += 8) {
			for (size_t k = 0; k < 8; ++k) tbuf[k] = detail::udec2_to_tick(in[i + k]);
			asm_kernels::ticks8_to_fp32_bits_avx2_unguarded(tbuf, out + i);
		}
	}
#endif
#if defined(UDEC_ENABLE_AVX)
	if (eff == UDecBackend::Avx) {
		const asm_kernels::MxcsrRneGuard mxcsrGuard;
		alignas(16) int32_t tbuf[4];
		for (; i + 4 <= n; i += 4) {
			for (size_t k = 0; k < 4; ++k) tbuf[k] = detail::udec2_to_tick(in[i + k]);
			asm_kernels::ticks4_to_fp32_bits_avx_unguarded(tbuf, out + i);
		}
	}
#endif
#if defined(UDEC_ENABLE_SSE42)
	if (eff == UDecBackend::Sse42) {
		const asm_kernels::MxcsrRneGuard mxcsrGuard;
		alignas(16) int32_t tbuf[4];
		for (; i + 4 <= n; i += 4) {
			for (size_t k = 0; k < 4; ++k) tbuf[k] = detail::udec2_to_tick(in[i + k]);
			asm_kernels::ticks4_to_fp32_bits_sse42_unguarded(tbuf, out + i);
		}
	}
#endif
#endif
	for (; i < n; ++i) out[i] = udec2_to_fp32_bits_scalar(in[i]);
}

// Batch FP32 bits -> UDecimal<2,2>
inline void fp32_bits_to_udec2_batch(const uint32_t* in, UDecimal<2, 2>* out, size_t n) noexcept {
	if (!in || !out || n == 0) return;
	size_t i = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDA_ARCH__) && \
    (defined(UDEC_ENABLE_AVX512) || defined(UDEC_ENABLE_AVX2) || defined(UDEC_ENABLE_AVX) || defined(UDEC_ENABLE_SSE42))
	const UDecBackend eff = udec_effective_backend();
#if defined(UDEC_ENABLE_AVX512)
	if (eff == UDecBackend::Avx512) {
		alignas(64) int32_t tbuf[16];
		for (; i + 16 <= n; i += 16) {
			asm_kernels::fp32_bits16_to_ticks16_avx512(in + i, tbuf);
			batch_detail::pack_udec2_16(tbuf, out + i);
		}
	}
#endif
#if defined(UDEC_ENABLE_AVX2) && defined(UDEC_ENABLE_AVX)
	if (eff == UDecBackend::Avx2) {
		// No dedicated 8-wide AVX2 kernel exists for this conversion; reuse
		// the AVX 4-wide kernel (AVX2 hardware always implements AVX) so the
		// AVX2 rung leaves the scalar path instead of silently matching it.
		const asm_kernels::MxcsrRneGuard mxcsrGuard;
		alignas(16) int32_t tbuf[4];
		for (; i + 4 <= n; i += 4) {
			asm_kernels::fp32_bits4_to_ticks4_avx_unguarded(in + i, tbuf);
			for (size_t k = 0; k < 4; ++k) out[i + k] = detail::tick_to_udec2(tbuf[k]);
		}
	}
#endif
#if defined(UDEC_ENABLE_AVX)
	if (eff == UDecBackend::Avx) {
		const asm_kernels::MxcsrRneGuard mxcsrGuard;
		alignas(16) int32_t tbuf[4];
		for (; i + 4 <= n; i += 4) {
			asm_kernels::fp32_bits4_to_ticks4_avx_unguarded(in + i, tbuf);
			for (size_t k = 0; k < 4; ++k) out[i + k] = detail::tick_to_udec2(tbuf[k]);
		}
	}
#endif
#if defined(UDEC_ENABLE_SSE42)
	if (eff == UDecBackend::Sse42) {
		const asm_kernels::MxcsrRneGuard mxcsrGuard;
		alignas(16) int32_t tbuf[4];
		for (; i + 4 <= n; i += 4) {
			asm_kernels::fp32_bits4_to_ticks4_sse42_unguarded(in + i, tbuf);
			for (size_t k = 0; k < 4; ++k) out[i + k] = detail::tick_to_udec2(tbuf[k]);
		}
	}
#endif
#endif
	for (; i < n; ++i) out[i] = fp32_bits_to_udec2_scalar(in[i]);
}

// Batch UDecimal<2,2> -> BF16 bits
inline void udec2_to_bf16_bits_batch(const UDecimal<2, 2>* in, uint16_t* out, size_t n) noexcept {
	if (!in || !out || n == 0) return;
	size_t i = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDA_ARCH__) && \
    (defined(UDEC_ENABLE_AVX512) || defined(UDEC_ENABLE_AVX2) || defined(UDEC_ENABLE_AVX) || defined(UDEC_ENABLE_SSE42))
	const UDecBackend eff = udec_effective_backend();
#if defined(UDEC_ENABLE_AVX512)
	if (eff == UDecBackend::Avx512) {
		alignas(64) int32_t tbuf[16];
		for (; i + 16 <= n; i += 16) {
			batch_detail::unpack_udec2_16(in + i, tbuf);
			// direct FP64->BF16 (zero FP32 double-rounding)
			asm_kernels::ticks16_to_bf16_bits_avx512(tbuf, out + i);
		}
	}
#endif
#if defined(UDEC_ENABLE_AVX2)
	if (eff == UDecBackend::Avx2) {
		const asm_kernels::MxcsrRneGuard mxcsrGuard;
		alignas(32) int32_t tbuf[8];
		for (; i + 8 <= n; i += 8) {
			for (size_t k = 0; k < 8; ++k) tbuf[k] = detail::udec2_to_tick(in[i + k]);
			// direct FP64->BF16 (zero FP32 double-rounding)
			asm_kernels::ticks8_to_bf16_bits_avx2_unguarded(tbuf, out + i);
		}
	}
#endif
#if defined(UDEC_ENABLE_AVX)
	if (eff == UDecBackend::Avx) {
		const asm_kernels::MxcsrRneGuard mxcsrGuard;
		alignas(16) int32_t tbuf[4];
		for (; i + 4 <= n; i += 4) {
			for (size_t k = 0; k < 4; ++k) tbuf[k] = detail::udec2_to_tick(in[i + k]);
			// direct FP64->BF16 (zero FP32 double-rounding)
			asm_kernels::ticks4_to_bf16_bits_avx_unguarded(tbuf, out + i);
		}
	}
#endif
#if defined(UDEC_ENABLE_SSE42)
	if (eff == UDecBackend::Sse42) {
		const asm_kernels::MxcsrRneGuard mxcsrGuard;
		alignas(16) int32_t tbuf[4];
		for (; i + 4 <= n; i += 4) {
			for (size_t k = 0; k < 4; ++k) tbuf[k] = detail::udec2_to_tick(in[i + k]);
			// direct FP64->BF16 (zero FP32 double-rounding)
			asm_kernels::ticks4_to_bf16_bits_sse42_unguarded(tbuf, out + i);
		}
	}
#endif
#endif
	for (; i < n; ++i) out[i] = udec2_to_bf16_bits_scalar(in[i]);
}

// Batch UDecimal<2,2> -> INT8 (scale 1.0)
inline void udec2_to_int8_batch(const UDecimal<2, 2>* in, int8_t* out, size_t n) noexcept {
	if (!in || !out || n == 0) return;
	size_t i = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDA_ARCH__) && \
    (defined(UDEC_ENABLE_AVX512) || defined(UDEC_ENABLE_AVX2) || defined(UDEC_ENABLE_AVX) || defined(UDEC_ENABLE_SSE42))
	const UDecBackend eff = udec_effective_backend();
#if defined(UDEC_ENABLE_AVX512)
	if (eff == UDecBackend::Avx512) {
		alignas(64) int32_t tbuf[16];
		for (; i + 16 <= n; i += 16) {
			batch_detail::unpack_udec2_16(in + i, tbuf);
			asm_kernels::ticks16_to_int8_16_avx512(tbuf, out + i);
		}
	}
#endif
#if defined(UDEC_ENABLE_AVX2)
	if (eff == UDecBackend::Avx2) {
		const asm_kernels::MxcsrRneGuard mxcsrGuard;
		alignas(32) int32_t tbuf[8];
		for (; i + 8 <= n; i += 8) {
			for (size_t k = 0; k < 8; ++k) tbuf[k] = detail::udec2_to_tick(in[i + k]);
			asm_kernels::ticks8_to_int8_8_avx2_unguarded(tbuf, out + i);
		}
	}
#endif
#if defined(UDEC_ENABLE_AVX)
	if (eff == UDecBackend::Avx) {
		const asm_kernels::MxcsrRneGuard mxcsrGuard;
		alignas(16) int32_t tbuf[4];
		for (; i + 4 <= n; i += 4) {
			for (size_t k = 0; k < 4; ++k) tbuf[k] = detail::udec2_to_tick(in[i + k]);
			asm_kernels::ticks4_to_int8_4_avx_unguarded(tbuf, out + i);
		}
	}
#endif
#if defined(UDEC_ENABLE_SSE42)
	if (eff == UDecBackend::Sse42) {
		const asm_kernels::MxcsrRneGuard mxcsrGuard;
		alignas(16) int32_t tbuf[4];
		for (; i + 4 <= n; i += 4) {
			for (size_t k = 0; k < 4; ++k) tbuf[k] = detail::udec2_to_tick(in[i + k]);
			asm_kernels::ticks4_to_int8_4_sse42_unguarded(tbuf, out + i);
		}
	}
#endif
#endif
	for (; i < n; ++i) out[i] = udec2_to_int8_scalar(in[i]);
}

// Batch UDecimal<2,2> -> INT4 (scale 1.0)
inline void udec2_to_int4_batch(const UDecimal<2, 2>* in, int8_t* out, size_t n) noexcept {
	if (!in || !out || n == 0) return;
	size_t i = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDA_ARCH__) && \
    (defined(UDEC_ENABLE_AVX512) || defined(UDEC_ENABLE_AVX2) || defined(UDEC_ENABLE_AVX) || defined(UDEC_ENABLE_SSE42))
	const UDecBackend eff = udec_effective_backend();
#if defined(UDEC_ENABLE_AVX512)
	if (eff == UDecBackend::Avx512) {
		alignas(64) int32_t tbuf[16];
		for (; i + 16 <= n; i += 16) {
			batch_detail::unpack_udec2_16(in + i, tbuf);
			asm_kernels::ticks16_to_int4_16_avx512(tbuf, out + i);
		}
	}
#endif
#if defined(UDEC_ENABLE_AVX2)
	if (eff == UDecBackend::Avx2) {
		const asm_kernels::MxcsrRneGuard mxcsrGuard;
		alignas(32) int32_t tbuf[8];
		for (; i + 8 <= n; i += 8) {
			for (size_t k = 0; k < 8; ++k) tbuf[k] = detail::udec2_to_tick(in[i + k]);
			asm_kernels::ticks8_to_int4_8_avx2_unguarded(tbuf, out + i);
		}
	}
#endif
#if defined(UDEC_ENABLE_AVX)
	if (eff == UDecBackend::Avx) {
		const asm_kernels::MxcsrRneGuard mxcsrGuard;
		alignas(16) int32_t tbuf[4];
		for (; i + 4 <= n; i += 4) {
			for (size_t k = 0; k < 4; ++k) tbuf[k] = detail::udec2_to_tick(in[i + k]);
			asm_kernels::ticks4_to_int4_4_avx_unguarded(tbuf, out + i);
		}
	}
#endif
#if defined(UDEC_ENABLE_SSE42)
	if (eff == UDecBackend::Sse42) {
		const asm_kernels::MxcsrRneGuard mxcsrGuard;
		alignas(16) int32_t tbuf[4];
		for (; i + 4 <= n; i += 4) {
			for (size_t k = 0; k < 4; ++k) tbuf[k] = detail::udec2_to_tick(in[i + k]);
			asm_kernels::ticks4_to_int4_4_sse42_unguarded(tbuf, out + i);
		}
	}
#endif
#endif
	for (; i < n; ++i) out[i] = udec2_to_int4_scalar(in[i]);
}

// Batch UDecimal<2,2> -> 1.58-bit Ternary
inline void udec2_to_ternary_batch(
	const UDecimal<2, 2>* in, int8_t* out, size_t n, int32_t threshTicks = 5000) noexcept
{
	if (!in || !out || n == 0) return;
	if (threshTicks < 0) threshTicks = 0;
	if (threshTicks > UDEC2_MAX_TICK) threshTicks = UDEC2_MAX_TICK;
	size_t i = 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDA_ARCH__) && \
    (defined(UDEC_ENABLE_AVX512) || defined(UDEC_ENABLE_AVX2) || defined(UDEC_ENABLE_AVX) || defined(UDEC_ENABLE_SSE42))
	const UDecBackend eff = (threshTicks == 0) ? UDecBackend::Scalar : udec_effective_backend();
#if defined(UDEC_ENABLE_AVX512)
	if (eff == UDecBackend::Avx512) {
		alignas(64) int32_t tbuf[16];
		for (; i + 16 <= n; i += 16) {
			batch_detail::unpack_udec2_16(in + i, tbuf);
			asm_kernels::ticks16_to_ternary16_avx512(tbuf, threshTicks, out + i);
		}
	}
#endif
#if defined(UDEC_ENABLE_AVX2)
	if (eff == UDecBackend::Avx2) {
		alignas(32) int32_t tbuf[8];
		for (; i + 8 <= n; i += 8) {
			for (size_t k = 0; k < 8; ++k) tbuf[k] = detail::udec2_to_tick(in[i + k]);
			asm_kernels::ticks8_to_ternary8_avx2(tbuf, threshTicks, out + i);
		}
	}
#endif
#if defined(UDEC_ENABLE_AVX)
	if (eff == UDecBackend::Avx) {
		alignas(16) int32_t tbuf[4];
		for (; i + 4 <= n; i += 4) {
			for (size_t k = 0; k < 4; ++k) tbuf[k] = detail::udec2_to_tick(in[i + k]);
			asm_kernels::ticks4_to_ternary4_avx(tbuf, threshTicks, out + i);
		}
	}
#endif
#if defined(UDEC_ENABLE_SSE42)
	if (eff == UDecBackend::Sse42) {
		alignas(16) int32_t tbuf[4];
		for (; i + 4 <= n; i += 4) {
			for (size_t k = 0; k < 4; ++k) tbuf[k] = detail::udec2_to_tick(in[i + k]);
			asm_kernels::ticks4_to_ternary4_sse42(tbuf, threshTicks, out + i);
		}
	}
#endif
#endif
	for (; i < n; ++i) out[i] = udec2_to_ternary_scalar(in[i], threshTicks);
}

// Batch UDecimal<2,2> -> FP16 / FP8 E4M3 / FP8 E5M2 / FP4 E2M1 (exact bit-level)
inline void udec2_to_fp16_bits_batch(const UDecimal<2, 2>* in, uint16_t* out, size_t n) noexcept {
	if (!in || !out) return;
	for (size_t i = 0; i < n; ++i) out[i] = udec2_to_fp16_bits_scalar(in[i]);
}
inline void udec2_to_fp8_e4m3_bits_batch(const UDecimal<2, 2>* in, uint8_t* out, size_t n) noexcept {
	if (!in || !out) return;
	for (size_t i = 0; i < n; ++i) out[i] = udec2_to_fp8_e4m3_bits_scalar(in[i]);
}
inline void udec2_to_fp8_e5m2_bits_batch(const UDecimal<2, 2>* in, uint8_t* out, size_t n) noexcept {
	if (!in || !out) return;
	for (size_t i = 0; i < n; ++i) out[i] = udec2_to_fp8_e5m2_bits_scalar(in[i]);
}
inline void udec2_to_fp4_e2m1_bits_batch(const UDecimal<2, 2>* in, uint8_t* out, size_t n) noexcept {
	if (!in || !out) return;
	for (size_t i = 0; i < n; ++i) out[i] = udec2_to_fp4_e2m1_bits_scalar(in[i]);
}

} // namespace udec_conv

// ============================================================================
//  5. Generic UDecimal<L, R> Bit-Exact Converters (L + R <= 64, Host + CUDA)
// ============================================================================
//  Reconciled from Seven & Kelly sandboxes; reuses udec_detail::BigUInt<48>,
//  udec_detail::bit_clz32, and udec_detail::bit_extract64 (zero duplication).
// ============================================================================
namespace udec_bitconv {

using udec_detail::BigUInt;
using udec_detail::bit_clz32;
using udec_detail::bit_extract64;

struct FP64Spec {
	static constexpr int totalBits = 64;
	static constexpr int expBits = 11;
	static constexpr int fracBits = 52;
	static constexpr int bias = 1023;
	static constexpr bool hasInf = true;
	static constexpr bool hasNaN = true;
	static constexpr bool nanAllOnesOnly = false;
};

struct FP32Spec {
	static constexpr int totalBits = 32;
	static constexpr int expBits = 8;
	static constexpr int fracBits = 23;
	static constexpr int bias = 127;
	static constexpr bool hasInf = true;
	static constexpr bool hasNaN = true;
	static constexpr bool nanAllOnesOnly = false;
};

struct BF16Spec {
	static constexpr int totalBits = 16;
	static constexpr int expBits = 8;
	static constexpr int fracBits = 7;
	static constexpr int bias = 127;
	static constexpr bool hasInf = true;
	static constexpr bool hasNaN = true;
	static constexpr bool nanAllOnesOnly = false;
};

struct FP16Spec {
	static constexpr int totalBits = 16;
	static constexpr int expBits = 5;
	static constexpr int fracBits = 10;
	static constexpr int bias = 15;
	static constexpr bool hasInf = true;
	static constexpr bool hasNaN = true;
	static constexpr bool nanAllOnesOnly = false;
};

// OCP FP8 E4M3FN: no Inf; exp=15, frac=7 is NaN; max finite = 448 (0x7E).
struct FP8E4M3Spec {
	static constexpr int totalBits = 8;
	static constexpr int expBits = 4;
	static constexpr int fracBits = 3;
	static constexpr int bias = 7;
	static constexpr bool hasInf = false;
	static constexpr bool hasNaN = true;
	static constexpr bool nanAllOnesOnly = true;
};

// OCP FP8 E5M2: IEEE-like Inf/NaN.
struct FP8E5M2Spec {
	static constexpr int totalBits = 8;
	static constexpr int expBits = 5;
	static constexpr int fracBits = 2;
	static constexpr int bias = 15;
	static constexpr bool hasInf = true;
	static constexpr bool hasNaN = true;
	static constexpr bool nanAllOnesOnly = false;
};

// OCP MX FP4 E2M1: no Inf/NaN; exact values +/-{0, 0.5, 1, 1.5, 2, 3, 4, 6}.
struct FP4E2M1Spec {
	static constexpr int totalBits = 4;
	static constexpr int expBits = 2;
	static constexpr int fracBits = 1;
	static constexpr int bias = 1;
	static constexpr bool hasInf = false;
	static constexpr bool hasNaN = false;
	static constexpr bool nanAllOnesOnly = false;
};

UDEC_CONV_HD inline uint32_t bfe32(uint32_t x, uint32_t start, uint32_t len) noexcept {
#if defined(__CUDA_ARCH__)
	uint32_t out = 0;
	asm("bfe.u32 %0, %1, %2, %3;" : "=r"(out) : "r"(x), "r"(start), "r"(len));
	return out;
#else
	if (start >= 32u || len == 0u) return 0u;
	if (len >= 32u) return x >> start;
	return (x >> start) & ((uint32_t{1} << len) - uint32_t{1});
#endif
}

template <size_t L, size_t R>
UDEC_CONV_HD inline UDecimal<L, R> makeMaxValue() noexcept {
	UDecimal<L, R> out{};
	for (size_t i = 0; i < L; ++i) out.setLeftPair(i, 99u);
	for (size_t i = 0; i < R; ++i) out.setRightPair(i, 99u);
	return out;
}

template <typename Spec, size_t L, size_t R>
UDEC_CONV_HD inline UDecimal<L, R> fromBinaryFloatBits(uint64_t raw) noexcept {
	static_assert(L + R <= 64, "fromBinaryFloatBits stack BigUInt supports L + R <= 64");

	constexpr uint64_t expAllOnes = (uint64_t{1} << Spec::expBits) - 1u;

	const bool sign = (bit_extract64(raw, static_cast<uint32_t>(Spec::expBits + Spec::fracBits), 1u) != 0u);
	const uint64_t expField = bit_extract64(raw, static_cast<uint32_t>(Spec::fracBits), static_cast<uint32_t>(Spec::expBits));
	const uint64_t fracField = bit_extract64(raw, 0u, static_cast<uint32_t>(Spec::fracBits));

	if constexpr (Spec::hasNaN) {
		if (expField == expAllOnes) {
			if constexpr (Spec::nanAllOnesOnly) {
				constexpr uint64_t fracAllOnes = (uint64_t{1} << Spec::fracBits) - 1u;
				if (fracField == fracAllOnes) return UDecimal<L, R>{};
			} else {
				if (fracField != 0u) return UDecimal<L, R>{};
				if constexpr (Spec::hasInf) {
					UDecimal<L, R> mx = makeMaxValue<L, R>();
					mx.setSignRaw(sign);
					return mx;
				}
			}
		}
	}
	if (expField == 0u && fracField == 0u) return UDecimal<L, R>{};

	uint64_t sig = 0;
	int e2 = 0;
	if (expField == 0u) {
		sig = fracField;
		e2 = 1 - Spec::bias - Spec::fracBits;
	} else {
		sig = (uint64_t{1} << Spec::fracBits) | fracField;
		e2 = static_cast<int>(expField) - Spec::bias - Spec::fracBits;
	}

	const uint32_t hi = static_cast<uint32_t>(sig >> 32);
	const int sigBits = (hi != 0u) ? (64 - bit_clz32(hi)) : (32 - bit_clz32(static_cast<uint32_t>(sig)));
	if (e2 + sigBits > static_cast<int>(L) * 7 + 2) {
		UDecimal<L, R> mx = makeMaxValue<L, R>();
		mx.setSignRaw(sign);
		return mx;
	}
	if (e2 + sigBits + static_cast<int>(R) * 7 < -3) {
		return UDecimal<L, R>{};
	}

	BigUInt<48> val;
	val.setU64(sig);
	if (!val.mulPow5(2u * R)) {
		UDecimal<L, R> mx = makeMaxValue<L, R>();
		mx.setSignRaw(sign);
		return mx;
	}

	const int shift2 = e2 + 2 * static_cast<int>(R);
	if (shift2 >= 0) {
		if (!val.shl(shift2)) {
			UDecimal<L, R> mx = makeMaxValue<L, R>();
			mx.setSignRaw(sign);
			return mx;
		}
	} else {
		val.shrRNE(-shift2);
	}

	UDecimal<L, R> out{};
	for (size_t k = 0; k < R; ++k) {
		out.setRightPair(R - 1u - k, static_cast<uint8_t>(val.divSmall(100u)));
	}
	for (size_t k = 0; k < L; ++k) {
		out.setLeftPair(L - 1u - k, static_cast<uint8_t>(val.divSmall(100u)));
	}
	if (!val.isZero()) {
		out = makeMaxValue<L, R>();
	}
	out.setSignRaw(sign);
	return out;
}

template <typename Spec, size_t L, size_t R>
UDEC_CONV_HD inline uint64_t toBinaryFloatBits(const UDecimal<L, R>& v) noexcept {
	static_assert(L + R <= 64, "toBinaryFloatBits stack BigUInt supports L + R <= 64");

	if (v.isZero()) return 0u;
	const uint64_t signBit = v.getSign() ? (uint64_t{1} << (Spec::expBits + Spec::fracBits)) : 0u;

	// Capacity invariant: L + R <= 64 => num < 100^64 < 2^426 and den = 5^(2*R) < 2^298;
	// BigUInt<48> holds 48 * 32 = 1536 bits (>3x headroom, including the final rem <<= 1).
	static_assert(48u * 32u >= (L + R) * 7u + 64u, "BigUInt<48> capacity invariant violated");
	auto assertOk = [](bool ok) noexcept {
#if !defined(__CUDA_ARCH__)
		assert(ok);
#endif
		(void)ok;
	};
	BigUInt<48> num;
	num.zero();
	for (size_t i = 0; i < L; ++i) {
		assertOk(num.mulSmall(100u));
		assertOk(num.addSmall(v.leftPair(i)));
	}
	for (size_t i = 0; i < R; ++i) {
		assertOk(num.mulSmall(100u));
		assertOk(num.addSmall(v.rightPair(i)));
	}
	if (num.isZero()) return 0u;

	BigUInt<48> den;
	den.setU64(1u);
	assertOk(den.mulPow5(2u * R));

	// Single scratch BigUInt<48> reused across cmpScaled, division, and remainder rounding
	// (mutates num/den in place as rem/div to keep CUDA device stack frame ~600 B).
	BigUInt<48> tmp;
	int e = num.bitLength() - den.bitLength() - 2 * static_cast<int>(R);
	auto cmpScaled = [&](int candE) noexcept -> int {
		const int s = candE + 2 * static_cast<int>(R);
		if (s >= 0) {
			tmp = den;
			if (!tmp.shl(s)) return -1;
			return BigUInt<48>::cmp(num, tmp);
		}
		tmp = num;
		if (!tmp.shl(-s)) return 1;
		return BigUInt<48>::cmp(tmp, den);
	};

	while (cmpScaled(e) < 0) --e;
	while (cmpScaled(e + 1) >= 0) ++e;

	constexpr int eMin = 1 - Spec::bias;
	constexpr uint64_t expAllOnes = (uint64_t{1} << Spec::expBits) - 1u;
	constexpr uint64_t fracAllOnes = (uint64_t{1} << Spec::fracBits) - 1u;
	constexpr int eMax = Spec::hasInf
		? (static_cast<int>(expAllOnes) - 1 - Spec::bias)
		: (static_cast<int>(expAllOnes) - Spec::bias);

	auto makeOverflow = [&]() noexcept -> uint64_t {
		if constexpr (Spec::hasInf) {
			return signBit | (expAllOnes << Spec::fracBits);
		} else if constexpr (Spec::nanAllOnesOnly) {
			return signBit | (expAllOnes << Spec::fracBits) | (fracAllOnes - 1u);
		} else {
			return signBit | (expAllOnes << Spec::fracBits) | fracAllOnes;
		}
	};

	if (e > eMax) return makeOverflow();
	if (e < eMin - Spec::fracBits - 1) return signBit;

	const bool isSub = (e < eMin);
	const int pBits = isSub ? (Spec::fracBits + 1 + (e - eMin)) : (Spec::fracBits + 1);
	const int baseE = isSub ? eMin : e;
	const int shift = Spec::fracBits - baseE - 2 * static_cast<int>(R);

	if (shift >= 0) {
		if (!num.shl(shift)) return makeOverflow();
	} else {
		if (!den.shl(-shift)) return signBit;
	}

	uint64_t q = 0;
	const int topBit = (pBits > 0) ? (pBits - 1) : 0;
	for (int bit = topBit; bit >= 0; --bit) {
		tmp = den;
		if (bit > 0) {
			if (!tmp.shl(bit)) continue;
		}
		if (BigUInt<48>::cmp(num, tmp) >= 0) {
			num.subInPlace(tmp);
			q |= (uint64_t{1} << bit);
		}
	}

	assertOk(num.shl(1));
	const int rcmp = BigUInt<48>::cmp(num, den);
	if (rcmp > 0 || (rcmp == 0 && (q & 1u) != 0u)) ++q;

	if (isSub) {
		if (q >= (uint64_t{1} << Spec::fracBits)) return signBit | (uint64_t{1} << Spec::fracBits);
		return signBit | q;
	}

	if (q >= (uint64_t{1} << (Spec::fracBits + 1))) {
		q >>= 1;
		++e;
		if (e > eMax) return makeOverflow();
	}

	const uint64_t expField = static_cast<uint64_t>(e + Spec::bias);
	const uint64_t fracField = q & fracAllOnes;
	if constexpr (Spec::nanAllOnesOnly) {
		if (expField == expAllOnes && fracField == fracAllOnes) return makeOverflow();
	}
	return signBit | (expField << Spec::fracBits) | fracField;
}

template <size_t L, size_t R = L>
[[nodiscard]] UDEC_CONV_HD inline UDecimal<L, R> fromFP64Bits(uint64_t bits) noexcept { return fromBinaryFloatBits<FP64Spec, L, R>(bits); }
template <size_t L, size_t R = L>
[[nodiscard]] UDEC_CONV_HD inline uint64_t toFP64Bits(const UDecimal<L, R>& v) noexcept { return toBinaryFloatBits<FP64Spec, L, R>(v); }

template <size_t L, size_t R = L>
[[nodiscard]] UDEC_CONV_HD inline UDecimal<L, R> fromFP32Bits(uint32_t bits) noexcept { return fromBinaryFloatBits<FP32Spec, L, R>(bits); }
template <size_t L, size_t R = L>
[[nodiscard]] UDEC_CONV_HD inline uint32_t toFP32Bits(const UDecimal<L, R>& v) noexcept { return static_cast<uint32_t>(toBinaryFloatBits<FP32Spec, L, R>(v)); }

template <size_t L, size_t R = L>
[[nodiscard]] UDEC_CONV_HD inline UDecimal<L, R> fromBF16Bits(uint16_t bits) noexcept { return fromBinaryFloatBits<BF16Spec, L, R>(bits); }
template <size_t L, size_t R = L>
[[nodiscard]] UDEC_CONV_HD inline uint16_t toBF16Bits(const UDecimal<L, R>& v) noexcept { return static_cast<uint16_t>(toBinaryFloatBits<BF16Spec, L, R>(v)); }

template <size_t L, size_t R = L>
[[nodiscard]] UDEC_CONV_HD inline UDecimal<L, R> fromFP16Bits(uint16_t bits) noexcept { return fromBinaryFloatBits<FP16Spec, L, R>(bits); }
template <size_t L, size_t R = L>
[[nodiscard]] UDEC_CONV_HD inline uint16_t toFP16Bits(const UDecimal<L, R>& v) noexcept { return static_cast<uint16_t>(toBinaryFloatBits<FP16Spec, L, R>(v)); }

template <size_t L, size_t R = L>
[[nodiscard]] UDEC_CONV_HD inline UDecimal<L, R> fromFP8E4M3Bits(uint8_t bits) noexcept { return fromBinaryFloatBits<FP8E4M3Spec, L, R>(bits); }
template <size_t L, size_t R = L>
[[nodiscard]] UDEC_CONV_HD inline uint8_t toFP8E4M3Bits(const UDecimal<L, R>& v) noexcept { return static_cast<uint8_t>(toBinaryFloatBits<FP8E4M3Spec, L, R>(v)); }

template <size_t L, size_t R = L>
[[nodiscard]] UDEC_CONV_HD inline UDecimal<L, R> fromFP8E5M2Bits(uint8_t bits) noexcept { return fromBinaryFloatBits<FP8E5M2Spec, L, R>(bits); }
template <size_t L, size_t R = L>
[[nodiscard]] UDEC_CONV_HD inline uint8_t toFP8E5M2Bits(const UDecimal<L, R>& v) noexcept { return static_cast<uint8_t>(toBinaryFloatBits<FP8E5M2Spec, L, R>(v)); }

template <size_t L, size_t R = L>
[[nodiscard]] UDEC_CONV_HD inline UDecimal<L, R> fromFP4E2M1Bits(uint8_t nibble) noexcept { return fromBinaryFloatBits<FP4E2M1Spec, L, R>(static_cast<uint64_t>(nibble & 0x0Fu)); }
template <size_t L, size_t R = L>
[[nodiscard]] UDEC_CONV_HD inline uint8_t toFP4E2M1Bits(const UDecimal<L, R>& v) noexcept { return static_cast<uint8_t>(toBinaryFloatBits<FP4E2M1Spec, L, R>(v) & 0x0Fu); }

template <size_t L, size_t R = L>
[[nodiscard]] UDEC_CONV_HD inline UDecimal<L, R> fromInt8(int8_t x) noexcept {
	UDecimal<L, R> out{};
	if (x == 0) return out;
	const bool neg = (x < 0);
	uint32_t mag = static_cast<uint32_t>(neg ? -static_cast<int32_t>(x) : static_cast<int32_t>(x));
	for (size_t i = L; i-- > 0 && mag > 0u;) {
		out.setLeftPair(i, static_cast<uint8_t>(mag % 100u));
		mag /= 100u;
	}
	if (mag > 0u) out = makeMaxValue<L, R>();
	out.setSignRaw(neg);
	return out;
}

// Asymmetric two's-complement INT8 quantization: rounds RNE and clamps to [-128, +127].
template <size_t L, size_t R = L>
// Asymmetric two's-complement INT8 quantization: clamps to [-128, 127].
// For symmetric [-127, 127], see udec_conv::udec2_to_int8_scalar.
[[nodiscard]] UDEC_CONV_HD inline int8_t toInt8(const UDecimal<L, R>& v) noexcept {
	if (v.isZero()) return 0;
	uint32_t mag = 0;
	bool overflow = false;
	for (size_t i = 0; i < L; ++i) {
		if (mag > 128u) { overflow = true; break; }
		mag = mag * 100u + v.leftPair(i);
	}
	if (!overflow && R > 0) {
		const uint8_t r0 = v.rightPair(0);
		bool tail = false;
		for (size_t i = 1; i < R; ++i) if (v.rightPair(i) != 0u) { tail = true; break; }
		if (r0 > 50u || (r0 == 50u && (tail || (mag & 1u) != 0u))) ++mag;
	}
	if (v.getSign()) {
		if (overflow || mag >= 128u) return static_cast<int8_t>(-128);
		return static_cast<int8_t>(-static_cast<int32_t>(mag));
	}
	if (overflow || mag >= 127u) return static_cast<int8_t>(127);
	return static_cast<int8_t>(mag);
}

template <size_t L, size_t R = L>
[[nodiscard]] UDEC_CONV_HD inline UDecimal<L, R> fromInt4(uint8_t nibble) noexcept {
	const uint8_t n = static_cast<uint8_t>(nibble & 0x0Fu);
	const int8_t signedVal = (n & 0x08u) ? static_cast<int8_t>(n | 0xF0u) : static_cast<int8_t>(n);
	return fromInt8<L, R>(signedVal);
}

// Asymmetric two's-complement INT4 quantization: rounds RNE, clamps to [-8, +7], returns raw low-nibble uint8_t.
template <size_t L, size_t R = L>
// Asymmetric two's-complement INT4 quantization: clamps to [-8, 7] (packed in low 4 bits).
// For symmetric [-7, 7], see udec_conv::udec2_to_int4_scalar.
[[nodiscard]] UDEC_CONV_HD inline uint8_t toInt4(const UDecimal<L, R>& v) noexcept {
	int32_t x = static_cast<int32_t>(toInt8<L, R>(v));
	if (x > 7) x = 7;
	if (x < -8) x = -8;
	return static_cast<uint8_t>(x & 0x0F);
}

template <size_t L, size_t R = L>
[[nodiscard]] UDEC_CONV_HD inline int8_t toTernary(const UDecimal<L, R>& v, uint8_t thresholdRight0 = 50u) noexcept {
	if (v.isZero()) return 0;
	bool geThresh = false;
	for (size_t i = 0; i < L; ++i) {
		if (v.leftPair(i) != 0u) { geThresh = true; break; }
	}
	if (!geThresh && R > 0 && v.rightPair(0) >= thresholdRight0) geThresh = true;
	if (!geThresh) return 0;
	return v.getSign() ? static_cast<int8_t>(-1) : static_cast<int8_t>(1);
}

template <size_t L, size_t R = L>
[[nodiscard]] UDEC_CONV_HD inline UDecimal<L, R> fromTernary(int8_t trit) noexcept {
	if (trit > 0) return fromInt8<L, R>(1);
	if (trit < 0) return fromInt8<L, R>(-1);
	return UDecimal<L, R>{};
}

[[nodiscard]] UDEC_CONV_HD inline uint8_t packTwo4Bit(uint8_t lo, uint8_t hi) noexcept {
	return static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
}

UDEC_CONV_HD inline void unpackTwo4Bit(uint8_t packed, uint8_t& lo, uint8_t& hi) noexcept {
	lo = static_cast<uint8_t>(packed & 0x0Fu);
	hi = static_cast<uint8_t>((packed >> 4) & 0x0Fu);
}

// Explicit convention-named aliases for asymmetric two's-complement INT8 [-128, 127] and INT4 [-8, 7].
template <size_t L, size_t R>
[[nodiscard]] UDEC_CONV_HD inline int8_t toInt8Asym(const UDecimal<L, R>& v) noexcept {
	return toInt8<L, R>(v);
}

template <size_t L, size_t R>
[[nodiscard]] UDEC_CONV_HD inline uint8_t toInt4Asym(const UDecimal<L, R>& v) noexcept {
	return toInt4<L, R>(v);
}

} // namespace udec_bitconv

#ifdef UDEC_CONV_AVX512_TARGET
#  undef UDEC_CONV_AVX512_TARGET
#endif
#ifdef UDEC_CONV_AVX2_TARGET
#  undef UDEC_CONV_AVX2_TARGET
#endif
#ifdef UDEC_CONV_AVX_TARGET
#  undef UDEC_CONV_AVX_TARGET
#endif
#ifdef UDEC_CONV_SSE42_TARGET
#  undef UDEC_CONV_SSE42_TARGET
#endif
#ifdef UDEC_CONV_HD
#  undef UDEC_CONV_HD
#endif

#endif // UDECIMAL_INCLUDE_UDECIMAL_CONV_H_
