// UMath.h
// Lightweight C-style math primitives (zero <cmath>) with DAZ-immune bit-level
// IEEE-754 helpers, inline AVX-512 / AVX2 batch vector kernels, and full CUDA
// __host__ __device__ scalar support.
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

#ifndef UDECIMAL_INCLUDE_UMATH_H_
#define UDECIMAL_INCLUDE_UMATH_H_

#include "UMemory.h"
#include "UTraits.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__CUDACC__)
#  define U_MATH_HD __host__ __device__
#else
#  define U_MATH_HD
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__CUDA_ARCH__)
#  define U_MATH_X86_64 1
#else
#  define U_MATH_X86_64 0
#endif

#if U_MATH_X86_64 && (defined(UDEC_ENABLE_AVX512) || defined(__AVX512F__)) && (defined(__GNUC__) || defined(__clang__))
#  define U_MATH_HAS_AVX512 1
#  define U_MATH_AVX512_ATTR __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl")))
#else
#  define U_MATH_HAS_AVX512 0
#endif

#if U_MATH_X86_64 && (defined(UDEC_ENABLE_AVX2) || defined(__AVX2__)) && (defined(__GNUC__) || defined(__clang__))
#  define U_MATH_HAS_AVX2 1
#  define U_MATH_AVX2_ATTR __attribute__((target("avx2,fma")))
#else
#  define U_MATH_HAS_AVX2 0
#endif

#if U_MATH_X86_64 && (defined(UDEC_ENABLE_AVX) || defined(__AVX__)) && (defined(__GNUC__) || defined(__clang__))
#  define U_MATH_HAS_AVX 1
#  define U_MATH_AVX_ATTR __attribute__((target("avx")))
#else
#  define U_MATH_HAS_AVX 0
#endif

#if U_MATH_X86_64 && (defined(UDEC_ENABLE_SSE42) || defined(__SSE4_2__) || defined(__SSE4_1__)) && (defined(__GNUC__) || defined(__clang__))
#  define U_MATH_HAS_SSE42 1
#  define U_MATH_SSE42_ATTR __attribute__((target("sse4.2")))
#else
#  define U_MATH_HAS_SSE42 0
#endif

namespace u_math_detail
{

// ---- Exact fused multiply-add: one semantics for every fmaBatchF64 rung ----
// fmaBatchF64 is the IEEE-754 fused multiply-add: the exact product a*b plus
// c, rounded once (RNE). The AVX-512 and AVX2+FMA rungs compute that directly
// in hardware. AVX and SSE4.2 have no FMA instruction, so their rungs (and
// the scalar fallback) compute the identical result with the bit-level
// integer core below; no rung anywhere computes the unfused two-rounding
// form, so every backend returns the same bits for the same inputs. The
// exact sum is formed in a 128-bit window anchored at the larger term's
// leading bit; bits below the window collapse into a sticky flag, which is
// all the final rounding can observe: when the sticky flag is set, the
// window's leading bit provably sits in its top two bits, so the collapsed
// bits can only ever act as sticky, never as the round bit. Invalid
// operations (Inf * 0, Inf - Inf) return the canonical quiet NaN.
struct FmaW128
{
	uint64_t hi{0};
	uint64_t lo{0};
};

inline int fma_clz64(uint64_t x) noexcept // x != 0
{
	int n = 0;
	if ((x >> 32) == 0u) { n += 32; x <<= 32; }
	if ((x >> 48) == 0u) { n += 16; x <<= 16; }
	if ((x >> 56) == 0u) { n += 8; x <<= 8; }
	if ((x >> 60) == 0u) { n += 4; x <<= 4; }
	if ((x >> 62) == 0u) { n += 2; x <<= 2; }
	if ((x >> 63) == 0u) { n += 1; }
	return n;
}

inline int fma_bitlen128(const FmaW128& v) noexcept // v != 0
{
	if (v.hi != 0u) return 128 - fma_clz64(v.hi);
	return 64 - fma_clz64(v.lo);
}

inline FmaW128 fma_mul_u64(uint64_t a, uint64_t b) noexcept
{
	const uint64_t aLo = a & 0xFFFFFFFFULL, aHi = a >> 32;
	const uint64_t bLo = b & 0xFFFFFFFFULL, bHi = b >> 32;
	const uint64_t p00 = aLo * bLo, p01 = aLo * bHi, p10 = aHi * bLo, p11 = aHi * bHi;
	const uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
	FmaW128 r;
	r.lo = (p00 & 0xFFFFFFFFULL) | (mid << 32);
	r.hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
	return r;
}

inline FmaW128 fma_shl128(const FmaW128& v, int s) noexcept // 0 <= s < 128
{
	if (s == 0) return v;
	FmaW128 r;
	if (s >= 64)
	{
		r.hi = v.lo << (s - 64);
		r.lo = 0u;
	}
	else
	{
		r.hi = (v.hi << s) | (v.lo >> (64 - s));
		r.lo = v.lo << s;
	}
	return r;
}

inline FmaW128 fma_shr128(const FmaW128& v, int s) noexcept // 0 <= s < 128
{
	if (s == 0) return v;
	FmaW128 r;
	if (s >= 64)
	{
		r.lo = v.hi >> (s - 64);
		r.hi = 0u;
	}
	else
	{
		r.lo = (v.lo >> s) | (v.hi << (64 - s));
		r.hi = v.hi >> s;
	}
	return r;
}

// Low k bits of v (0 <= k <= 128); used for sticky extraction.
inline FmaW128 fma_low_bits(const FmaW128& v, int k) noexcept
{
	if (k <= 0) return FmaW128{};
	if (k >= 128) return v;
	FmaW128 r;
	if (k >= 64)
	{
		r.hi = v.hi & ((k == 64) ? 0ULL : ((1ULL << (k - 64)) - 1ULL));
		r.lo = v.lo;
	}
	else
	{
		r.lo = v.lo & ((1ULL << k) - 1ULL);
	}
	return r;
}

inline bool fma_test_bit(const FmaW128& v, int p) noexcept // 0 <= p < 128
{
	if (p >= 64) return ((v.hi >> (p - 64)) & 1ULL) != 0u;
	return ((v.lo >> p) & 1ULL) != 0u;
}

// Rounds the exact value (n + r) * 2^l (0 <= r < 1; r > 0 iff sticky) to a
// double with RNE and returns its bit pattern. n == 0 yields signed zero
// (reachable only with sticky == false).
inline uint64_t fma_round_pack(const FmaW128& n, bool sticky, int l, bool sign) noexcept
{
	const uint64_t signBit = sign ? 0x8000000000000000ULL : 0ULL;
	if (n.hi == 0u && n.lo == 0u) return signBit;
	const int bl = fma_bitlen128(n);
	const int e = l + bl - 1; // unbiased exponent of the leading bit
	if (e > 1023) return signBit | 0x7FF0000000000000ULL;
	int resExp = (e >= -1022) ? e : -1022; // leading-bit exponent of the result
	const int t = resExp - 52; // exponent of the result's least significant bit
	const int d = t - l; // low bits of n below the result's last bit
	uint64_t kept = 0;
	if (d <= 0)
	{
		// Exact: the whole value fits the result significand. sticky is
		// provably false in this branch (window invariant above); with
		// d < 0 a sub-LSB residue would sit below half an ulp regardless.
		kept = fma_shl128(n, -d).lo;
	}
	else
	{
		kept = (d >= 128) ? 0u : fma_shr128(n, d).lo;
		const bool roundBit = (d - 1 < 128) && fma_test_bit(n, d - 1);
		const FmaW128 low = fma_low_bits(n, d - 1);
		const bool lowerSticky = (low.hi != 0u || low.lo != 0u) || sticky;
		if (roundBit && (lowerSticky || ((kept & 1ULL) != 0u))) ++kept;
	}
	if (resExp >= -1022 && e >= -1022)
	{
		if (kept >= (1ULL << 53))
		{
			kept >>= 1;
			++resExp;
			if (resExp > 1023) return signBit | 0x7FF0000000000000ULL;
		}
		return signBit | (static_cast<uint64_t>(resExp + 1023) << 52) | (kept - (1ULL << 52));
	}
	// Subnormal-range result: the raw significand integer IS the encoding
	// (kept == 2^52 naturally encodes the smallest normal).
	return signBit | kept;
}

// Places term (m * 2^q, m != 0) into the window anchored at a, i.e. returns
// w with value = w * 2^(a - 127); the truncated low part is reported in out
// (value = out * 2^q) and frac tells whether any nonzero bit was truncated.
inline void fma_place(const FmaW128& m, int q, int a, FmaW128& w, FmaW128& out, bool& frac) noexcept
{
	const int l = a - 127;
	const int sh = q - l;
	out = FmaW128{};
	frac = false;
	if (sh >= 0)
	{
		w = fma_shl128(m, sh);
		return;
	}
	const int k = -sh;
	if (k >= 128)
	{
		w = FmaW128{};
		out = m;
		frac = true; // m != 0 by contract
		return;
	}
	w = fma_shr128(m, k);
	out = fma_low_bits(m, k);
	frac = (out.hi != 0u || out.lo != 0u);
}

inline double fma_exact(double a, double b, double c) noexcept
{
	uint64_t ba = 0, bb = 0, bc = 0;
	memcpy(&ba, &a, sizeof(ba));
	memcpy(&bb, &b, sizeof(bb));
	memcpy(&bc, &c, sizeof(bc));
	const bool sa = (ba >> 63) != 0u, sb = (bb >> 63) != 0u, sc = (bc >> 63) != 0u;
	const uint32_t ea = static_cast<uint32_t>((ba >> 52) & 0x7FFULL);
	const uint32_t eb = static_cast<uint32_t>((bb >> 52) & 0x7FFULL);
	const uint32_t ec = static_cast<uint32_t>((bc >> 52) & 0x7FFULL);
	const uint64_t fa = ba & 0x000FFFFFFFFFFFFFULL;
	const uint64_t fb = bb & 0x000FFFFFFFFFFFFFULL;
	const uint64_t fc = bc & 0x000FFFFFFFFFFFFFULL;
	const bool sp = (sa != sb); // sign of the exact product
	auto fromBits = [](uint64_t bits) noexcept {
		double v = 0.0;
		memcpy(&v, &bits, sizeof(v));
		return v;
	};
	// NaN inputs propagate, quieted (payload preserved).
	if (ea == 0x7FFu && fa != 0u) return fromBits(ba | 0x0008000000000000ULL);
	if (eb == 0x7FFu && fb != 0u) return fromBits(bb | 0x0008000000000000ULL);
	if (ec == 0x7FFu && fc != 0u) return fromBits(bc | 0x0008000000000000ULL);
	const bool aInf = (ea == 0x7FFu), bInf = (eb == 0x7FFu), cInf = (ec == 0x7FFu);
	const bool aZero = (ea == 0u && fa == 0u), bZero = (eb == 0u && fb == 0u);
	if (aInf || bInf)
	{
		if ((aInf && bZero) || (bInf && aZero)) return fromBits(0x7FF8000000000000ULL);
		if (cInf && (sc != sp)) return fromBits(0x7FF8000000000000ULL);
		return fromBits((sp ? 0x8000000000000000ULL : 0ULL) | 0x7FF0000000000000ULL);
	}
	if (cInf) return c;
	// Finite mantissas and exponents: value = m * 2^q.
	uint64_t ma = fa, mb = fb, mc = fc;
	int qa = -1074, qb = -1074, qc = -1074;
	if (ea != 0u) { ma = fa | 0x0010000000000000ULL; qa = static_cast<int>(ea) - 1075; }
	if (eb != 0u) { mb = fb | 0x0010000000000000ULL; qb = static_cast<int>(eb) - 1075; }
	if (ec != 0u) { mc = fc | 0x0010000000000000ULL; qc = static_cast<int>(ec) - 1075; }
	if (ma == 0u || mb == 0u)
	{
		// The product is a signed zero; only c contributes.
		if (mc == 0u)
		{
			// (+-0) + (+-0): -0 only when both zeros are negative.
			return fromBits((sp && sc) ? 0x8000000000000000ULL : 0ULL);
		}
		return c;
	}
	const FmaW128 prod = fma_mul_u64(ma, mb);
	const int qp = qa + qb;
	if (mc == 0u) return fromBits(fma_round_pack(prod, false, qp, sp));
	FmaW128 mcW;
	mcW.lo = mc;
	const int tp = qp + fma_bitlen128(prod) - 1;
	const int tc = qc + (64 - fma_clz64(mc)) - 1;
	const int anchor = (tp > tc) ? tp : tc;
	const int winL = anchor - 127;
	FmaW128 w1, o1, w2, o2;
	bool f1 = false, f2 = false;
	fma_place(prod, qp, anchor, w1, o1, f1);
	fma_place(mcW, qc, anchor, w2, o2, f2);
	if (sp == sc)
	{
		// Same sign: magnitudes add.
		FmaW128 n;
		n.lo = w1.lo + w2.lo;
		const uint64_t carryLo = (n.lo < w1.lo) ? 1u : 0u;
		n.hi = w1.hi + w2.hi + carryLo;
		bool sticky = f1 || f2;
		int l = winL;
		if (n.hi < w1.hi) // carried out of the window: renormalize by one bit
		{
			sticky = sticky || ((n.lo & 1ULL) != 0u);
			n = fma_shr128(n, 1);
			n.hi |= 0x8000000000000000ULL;
			++l;
		}
		return fromBits(fma_round_pack(n, sticky, l, sp));
	}
	// Opposite signs: subtract the smaller magnitude from the larger. The
	// anchor term (leading bit at the window top) is never truncated, so at
	// most one of f1/f2 is set, and it belongs to the non-anchor term.
	const int cmp = (w1.hi != w2.hi) ? ((w1.hi > w2.hi) ? 1 : -1)
		: ((w1.lo != w2.lo) ? ((w1.lo > w2.lo) ? 1 : -1) : 0);
	if (cmp == 0)
	{
		if (!f1 && !f2) return fromBits(0ULL); // exact cancellation: +0 under RNE
		if (f1) return fromBits(fma_round_pack(o1, false, qp, sp));
		return fromBits(fma_round_pack(o2, false, qc, sc));
	}
	if (cmp > 0)
	{
		// |term1| > |term2|, and f1 == 0 by the anchor argument.
		FmaW128 n;
		const uint64_t borrow = (w1.lo < w2.lo) ? 1u : 0u;
		n.lo = w1.lo - w2.lo;
		n.hi = w1.hi - w2.hi - borrow;
		bool sticky = false;
		if (f2)
		{
			// True magnitude is (n - f2): borrow one window ulp; the
			// residue 1 - f2 lies in (0, 1) and acts as sticky.
			if (n.lo == 0u) { n.lo = 0xFFFFFFFFFFFFFFFFULL; n.hi -= 1u; }
			else { n.lo -= 1u; }
			sticky = true;
		}
		return fromBits(fma_round_pack(n, sticky, winL, sp));
	}
	// |term2| > |term1|, and f2 == 0 by the anchor argument: the residue is
	// f1 itself, in [0, 1), acting as sticky exactly when f1 is set.
	FmaW128 n;
	const uint64_t borrow = (w2.lo < w1.lo) ? 1u : 0u;
	n.lo = w2.lo - w1.lo;
	n.hi = w2.hi - w1.hi - borrow;
	return fromBits(fma_round_pack(n, f1, winL, sc));
}

#if U_MATH_HAS_AVX512
U_MATH_AVX512_ATTR
inline void abs_batch_i32_avx512(const int32_t* in, int32_t* out, size_t n) noexcept
{
	size_t i = 0;
	for (; i + 16u <= n; i += 16u)
	{
		__asm__ volatile(
			"vmovdqu32 (%[s]), %%zmm0\n\t"
			"vpabsd    %%zmm0, %%zmm0\n\t"
			"vmovdqu32 %%zmm0, (%[d])\n\t"
			:
			: [s] "r"(in + i), [d] "r"(out + i)
			: "zmm0", "memory"
		);
	}
	for (; i < n; ++i)
	{
		const int32_t v = in[i];
		out[i] = (v < 0 && v != INT32_MIN) ? -v : v;
	}
}

U_MATH_AVX512_ATTR
inline void clamp_batch_i32_avx512(const int32_t* in, int32_t* out, size_t n, int32_t lo, int32_t hi) noexcept
{
	size_t i = 0;
	if (n >= 16u)
	{
		__asm__ volatile(
			"vpbroadcastd %[lo], %%zmm1\n\t"
			"vpbroadcastd %[hi], %%zmm2\n\t"
			:
			: [lo] "r"(lo), [hi] "r"(hi)
			: "zmm1", "zmm2"
		);
		for (; i + 16u <= n; i += 16u)
		{
			__asm__ volatile(
				"vmovdqu32 (%[s]), %%zmm0\n\t"
				"vpmaxsd   %%zmm1, %%zmm0, %%zmm0\n\t"
				"vpminsd   %%zmm2, %%zmm0, %%zmm0\n\t"
				"vmovdqu32 %%zmm0, (%[d])\n\t"
				:
				: [s] "r"(in + i), [d] "r"(out + i)
				: "zmm0", "zmm1", "zmm2", "memory"
			);
		}
	}
	for (; i < n; ++i)
	{
		int32_t v = in[i];
		if (v < lo) v = lo;
		if (v > hi) v = hi;
		out[i] = v;
	}
}

U_MATH_AVX512_ATTR
inline void abs_batch_f64_avx512(const double* in, double* out, size_t n) noexcept
{
	size_t i = 0;
	const uint64_t mask = 0x7FFFFFFFFFFFFFFFULL;
	if (n >= 8u)
	{
		__asm__ volatile(
			"vpbroadcastq %[m], %%zmm1\n\t"
			:
			: [m] "r"(mask)
			: "zmm1"
		);
		for (; i + 8u <= n; i += 8u)
		{
			__asm__ volatile(
				"vmovdqu64 (%[s]), %%zmm0\n\t"
				"vpandq    %%zmm1, %%zmm0, %%zmm0\n\t"
				"vmovdqu64 %%zmm0, (%[d])\n\t"
				:
				: [s] "r"(in + i), [d] "r"(out + i)
				: "zmm0", "zmm1", "memory"
			);
		}
	}
	for (; i < n; ++i)
	{
		uint64_t bits = 0u;
		memcpy(&bits, &in[i], sizeof(bits));
		bits &= mask;
		memcpy(&out[i], &bits, sizeof(bits));
	}
}

U_MATH_AVX512_ATTR
inline void fma_batch_f64_avx512(const double* a, const double* b, const double* c, double* out, size_t n) noexcept
{
	size_t i = 0;
	for (; i + 8u <= n; i += 8u)
	{
		__asm__ volatile(
			"vmovupd     (%[pa]), %%zmm0\n\t"
			"vmovupd     (%[pb]), %%zmm1\n\t"
			"vmovupd     (%[pc]), %%zmm2\n\t"
			"vfmadd213pd %%zmm2, %%zmm1, %%zmm0\n\t"
			"vmovupd     %%zmm0, (%[po])\n\t"
			:
			: [pa] "r"(a + i), [pb] "r"(b + i), [pc] "r"(c + i), [po] "r"(out + i)
			: "zmm0", "zmm1", "zmm2", "memory"
		);
	}
	for (; i < n; ++i)
	{
		double r = 0.0;
		__asm__ volatile(
			"vmovsd      (%[pa]), %%xmm0\n\t"
			"vmovsd      (%[pb]), %%xmm1\n\t"
			"vmovsd      (%[pc]), %%xmm2\n\t"
			"vfmadd213sd %%xmm2, %%xmm1, %%xmm0\n\t"
			"vmovsd      %%xmm0, %[r]\n\t"
			: [r] "=m"(r)
			: [pa] "r"(a + i), [pb] "r"(b + i), [pc] "r"(c + i)
			: "xmm0", "xmm1", "xmm2"
		);
		out[i] = r;
	}
}

U_MATH_AVX512_ATTR
inline void sqrt_batch_f64_avx512(const double* in, double* out, size_t n) noexcept
{
	size_t i = 0;
	for (; i + 8u <= n; i += 8u)
	{
		__asm__ volatile(
			"vmovupd (%[s]), %%zmm0\n\t"
			"vsqrtpd %%zmm0, %%zmm0\n\t"
			"vmovupd %%zmm0, (%[d])\n\t"
			:
			: [s] "r"(in + i), [d] "r"(out + i)
			: "zmm0", "memory"
		);
	}
	for (; i < n; ++i)
	{
		double r = 0.0;
		__asm__ volatile(
			"vsqrtsd (%[s]), %%xmm0, %%xmm0\n\t"
			"vmovsd  %%xmm0, %[r]\n\t"
			: [r] "=m"(r)
			: [s] "r"(in + i)
			: "xmm0"
		);
		out[i] = r;
	}
}

U_MATH_AVX512_ATTR
inline void round_rne_batch_f64_avx512(const double* in, double* out, size_t n) noexcept
{
	size_t i = 0;
	for (; i + 8u <= n; i += 8u)
	{
		__asm__ volatile(
			"vmovupd     (%[s]), %%zmm0\n\t"
			"vrndscalepd $0, %%zmm0, %%zmm0\n\t"
			"vmovupd     %%zmm0, (%[d])\n\t"
			:
			: [s] "r"(in + i), [d] "r"(out + i)
			: "zmm0", "memory"
		);
	}
	for (; i < n; ++i)
	{
		double r = 0.0;
		__asm__ volatile(
			"vmovsd      (%[s]), %%xmm0\n\t"
			"vrndscalesd $0, %%xmm0, %%xmm0, %%xmm0\n\t"
			"vmovsd      %%xmm0, %[r]\n\t"
			: [r] "=m"(r)
			: [s] "r"(in + i)
			: "xmm0"
		);
		out[i] = r;
	}
}
#endif // U_MATH_HAS_AVX512

#if U_MATH_HAS_AVX2
U_MATH_AVX2_ATTR
inline void abs_batch_i32_avx2(const int32_t* in, int32_t* out, size_t n) noexcept
{
	size_t i = 0;
	for (; i + 8u <= n; i += 8u)
	{
		__asm__ volatile(
			"vmovdqu (%[s]), %%ymm0\n\t"
			"vpabsd  %%ymm0, %%ymm0\n\t"
			"vmovdqu %%ymm0, (%[d])\n\t"
			:
			: [s] "r"(in + i), [d] "r"(out + i)
			: "ymm0", "memory"
		);
	}
	for (; i < n; ++i)
	{
		const int32_t v = in[i];
		out[i] = (v < 0 && v != INT32_MIN) ? -v : v;
	}
}

U_MATH_AVX2_ATTR
inline void clamp_batch_i32_avx2(const int32_t* in, int32_t* out, size_t n, int32_t lo, int32_t hi) noexcept
{
	size_t i = 0;
	if (n >= 8u)
	{
		__asm__ volatile(
			"vmovd        %[lo], %%xmm1\n\t"
			"vpbroadcastd %%xmm1, %%ymm1\n\t"
			"vmovd        %[hi], %%xmm2\n\t"
			"vpbroadcastd %%xmm2, %%ymm2\n\t"
			:
			: [lo] "r"(lo), [hi] "r"(hi)
			: "ymm1", "ymm2"
		);
		for (; i + 8u <= n; i += 8u)
		{
			__asm__ volatile(
				"vmovdqu (%[s]), %%ymm0\n\t"
				"vpmaxsd %%ymm1, %%ymm0, %%ymm0\n\t"
				"vpminsd %%ymm2, %%ymm0, %%ymm0\n\t"
				"vmovdqu %%ymm0, (%[d])\n\t"
				:
				: [s] "r"(in + i), [d] "r"(out + i)
				: "ymm0", "ymm1", "ymm2", "memory"
			);
		}
	}
	for (; i < n; ++i)
	{
		int32_t v = in[i];
		if (v < lo) v = lo;
		if (v > hi) v = hi;
		out[i] = v;
	}
}

U_MATH_AVX2_ATTR
inline void abs_batch_f64_avx2(const double* in, double* out, size_t n) noexcept
{
	size_t i = 0;
	const uint64_t mask = 0x7FFFFFFFFFFFFFFFULL;
	if (n >= 4u)
	{
		__asm__ volatile(
			"vmovq        %[m], %%xmm1\n\t"
			"vpbroadcastq %%xmm1, %%ymm1\n\t"
			:
			: [m] "r"(mask)
			: "ymm1"
		);
		for (; i + 4u <= n; i += 4u)
		{
			__asm__ volatile(
				"vmovdqu (%[s]), %%ymm0\n\t"
				"vpand   %%ymm1, %%ymm0, %%ymm0\n\t"
				"vmovdqu %%ymm0, (%[d])\n\t"
				:
				: [s] "r"(in + i), [d] "r"(out + i)
				: "ymm0", "ymm1", "memory"
			);
		}
	}
	for (; i < n; ++i)
	{
		uint64_t bits = 0u;
		memcpy(&bits, &in[i], sizeof(bits));
		bits &= mask;
		memcpy(&out[i], &bits, sizeof(bits));
	}
}

U_MATH_AVX2_ATTR
inline void fma_batch_f64_avx2(const double* a, const double* b, const double* c, double* out, size_t n) noexcept
{
	size_t i = 0;
	for (; i + 4u <= n; i += 4u)
	{
		__asm__ volatile(
			"vmovupd     (%[pa]), %%ymm0\n\t"
			"vmovupd     (%[pb]), %%ymm1\n\t"
			"vmovupd     (%[pc]), %%ymm2\n\t"
			"vfmadd213pd %%ymm2, %%ymm1, %%ymm0\n\t"
			"vmovupd     %%ymm0, (%[po])\n\t"
			:
			: [pa] "r"(a + i), [pb] "r"(b + i), [pc] "r"(c + i), [po] "r"(out + i)
			: "ymm0", "ymm1", "ymm2", "memory"
		);
	}
	for (; i < n; ++i)
	{
		double r = 0.0;
		__asm__ volatile(
			"vmovsd      (%[pa]), %%xmm0\n\t"
			"vmovsd      (%[pb]), %%xmm1\n\t"
			"vmovsd      (%[pc]), %%xmm2\n\t"
			"vfmadd213sd %%xmm2, %%xmm1, %%xmm0\n\t"
			"vmovsd      %%xmm0, %[r]\n\t"
			: [r] "=m"(r)
			: [pa] "r"(a + i), [pb] "r"(b + i), [pc] "r"(c + i)
			: "xmm0", "xmm1", "xmm2"
		);
		out[i] = r;
	}
}

U_MATH_AVX2_ATTR
inline void sqrt_batch_f64_avx2(const double* in, double* out, size_t n) noexcept
{
	size_t i = 0;
	for (; i + 4u <= n; i += 4u)
	{
		__asm__ volatile(
			"vmovupd (%[s]), %%ymm0\n\t"
			"vsqrtpd %%ymm0, %%ymm0\n\t"
			"vmovupd %%ymm0, (%[d])\n\t"
			:
			: [s] "r"(in + i), [d] "r"(out + i)
			: "ymm0", "memory"
		);
	}
	for (; i < n; ++i)
	{
		double r = 0.0;
		__asm__ volatile(
			"vsqrtsd (%[s]), %%xmm0, %%xmm0\n\t"
			"vmovsd  %%xmm0, %[r]\n\t"
			: [r] "=m"(r)
			: [s] "r"(in + i)
			: "xmm0"
		);
		out[i] = r;
	}
}

U_MATH_AVX2_ATTR
inline void round_rne_batch_f64_avx2(const double* in, double* out, size_t n) noexcept
{
	size_t i = 0;
	for (; i + 4u <= n; i += 4u)
	{
		__asm__ volatile(
			"vmovupd  (%[s]), %%ymm0\n\t"
			"vroundpd $0, %%ymm0, %%ymm0\n\t"
			"vmovupd  %%ymm0, (%[d])\n\t"
			:
			: [s] "r"(in + i), [d] "r"(out + i)
			: "ymm0", "memory"
		);
	}
	for (; i < n; ++i)
	{
		double r = 0.0;
		__asm__ volatile(
			"vmovsd   (%[s]), %%xmm0\n\t"
			"vroundsd $0, %%xmm0, %%xmm0, %%xmm0\n\t"
			"vmovsd   %%xmm0, %[r]\n\t"
			: [r] "=m"(r)
			: [s] "r"(in + i)
			: "xmm0"
		);
		out[i] = r;
	}
}
#endif // U_MATH_HAS_AVX2
#if U_MATH_HAS_AVX
U_MATH_AVX_ATTR
inline void abs_batch_i32_avx(const int32_t* in, int32_t* out, size_t n) noexcept
{
	size_t blocks = n >> 2;
	const int32_t* s = in;
	int32_t* d = out;
	if (blocks > 0u)
	{
		__asm__ volatile(
			".p2align 4\n\t"
			"1:\n\t"
			"vmovdqu (%[s]), %%xmm0\n\t"
			"vpabsd  %%xmm0, %%xmm0\n\t"
			"vmovdqu %%xmm0, (%[d])\n\t"
			"add $16, %[s]\n\t"
			"add $16, %[d]\n\t"
			"dec %[cnt]\n\t"
			"jnz 1b\n\t"
			: [s] "+r"(s), [d] "+r"(d), [cnt] "+r"(blocks)
			:
			: "xmm0", "cc", "memory"
		);
	}
	for (size_t rem = n & 3u; rem > 0u; --rem, ++s, ++d)
	{
		const int32_t v = *s;
		*d = (v < 0 && v != INT32_MIN) ? -v : v;
	}
}

U_MATH_AVX_ATTR
inline void clamp_batch_i32_avx(const int32_t* in, int32_t* out, size_t n, int32_t lo, int32_t hi) noexcept
{
	size_t blocks = n >> 2;
	const int32_t* s = in;
	int32_t* d = out;
	if (blocks > 0u)
	{
		alignas(16) const int32_t vlo[4] = { lo, lo, lo, lo };
		alignas(16) const int32_t vhi[4] = { hi, hi, hi, hi };
		__asm__ volatile(
			"vmovdqa (%[lo]), %%xmm1\n\t"
			"vmovdqa (%[hi]), %%xmm2\n\t"
			".p2align 4\n\t"
			"1:\n\t"
			"vmovdqu (%[s]), %%xmm0\n\t"
			"vpmaxsd %%xmm1, %%xmm0, %%xmm0\n\t"
			"vpminsd %%xmm2, %%xmm0, %%xmm0\n\t"
			"vmovdqu %%xmm0, (%[d])\n\t"
			"add $16, %[s]\n\t"
			"add $16, %[d]\n\t"
			"dec %[cnt]\n\t"
			"jnz 1b\n\t"
			: [s] "+r"(s), [d] "+r"(d), [cnt] "+r"(blocks)
			: [lo] "r"(vlo), [hi] "r"(vhi)
			: "xmm0", "xmm1", "xmm2", "cc", "memory"
		);
	}
	for (size_t rem = n & 3u; rem > 0u; --rem, ++s, ++d)
	{
		const int32_t v = *s;
		*d = (v < lo) ? lo : ((v > hi) ? hi : v);
	}
}

U_MATH_AVX_ATTR
inline void abs_batch_f64_avx(const double* in, double* out, size_t n) noexcept
{
	size_t blocks = n >> 2;
	const double* s = in;
	double* d = out;
	if (blocks > 0u)
	{
		alignas(32) static constexpr uint64_t kAbsMask[4] = {
			0x7FFFFFFFFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL,
			0x7FFFFFFFFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL
		};
		__asm__ volatile(
			"vmovapd (%[m]), %%ymm1\n\t"
			".p2align 4\n\t"
			"1:\n\t"
			"vmovupd (%[s]), %%ymm0\n\t"
			"vandpd  %%ymm1, %%ymm0, %%ymm0\n\t"
			"vmovupd %%ymm0, (%[d])\n\t"
			"add $32, %[s]\n\t"
			"add $32, %[d]\n\t"
			"dec %[cnt]\n\t"
			"jnz 1b\n\t"
			"vzeroupper\n\t"
			: [s] "+r"(s), [d] "+r"(d), [cnt] "+r"(blocks)
			: [m] "r"(kAbsMask)
			: "ymm0", "ymm1", "cc", "memory"
		);
	}
	for (size_t rem = n & 3u; rem > 0u; --rem, ++s, ++d)
	{
		uint64_t bits = 0u;
		UMemory::copyBytes(&bits, s, sizeof(bits));
		bits &= 0x7FFFFFFFFFFFFFFFULL;
		UMemory::copyBytes(d, &bits, sizeof(bits));
	}
}

U_MATH_AVX_ATTR
inline void fma_batch_f64_avx(const double* a, const double* b, const double* c, double* out, size_t n) noexcept
{
	// AVX (1.0) has no FMA instruction. This rung computes the identical
	// fused result elementwise through the exact core (fma_exact) instead of
	// an unfused vmulpd + vaddpd pair, so it agrees bit for bit with the
	// AVX-512 / AVX2+FMA hardware rungs.
	for (size_t i = 0; i < n; ++i) out[i] = fma_exact(a[i], b[i], c[i]);
}

U_MATH_AVX_ATTR
inline void sqrt_batch_f64_avx(const double* in, double* out, size_t n) noexcept
{
	size_t blocks = n >> 2;
	const double* s = in;
	double* d = out;
	if (blocks > 0u)
	{
		__asm__ volatile(
			".p2align 4\n\t"
			"1:\n\t"
			"vmovupd (%[s]), %%ymm0\n\t"
			"vsqrtpd %%ymm0, %%ymm0\n\t"
			"vmovupd %%ymm0, (%[d])\n\t"
			"add $32, %[s]\n\t"
			"add $32, %[d]\n\t"
			"dec %[cnt]\n\t"
			"jnz 1b\n\t"
			"vzeroupper\n\t"
			: [s] "+r"(s), [d] "+r"(d), [cnt] "+r"(blocks)
			:
			: "ymm0", "cc", "memory"
		);
	}
	for (size_t rem = n & 3u; rem > 0u; --rem, ++s, ++d)
	{
		double r = 0.0;
		__asm__ volatile("vsqrtsd %[x], %[x], %[r]" : [r] "=x"(r) : [x] "x"(*s));
		*d = r;
	}
}

U_MATH_AVX_ATTR
inline void round_rne_batch_f64_avx(const double* in, double* out, size_t n) noexcept
{
	size_t blocks = n >> 2;
	const double* s = in;
	double* d = out;
	if (blocks > 0u)
	{
		__asm__ volatile(
			".p2align 4\n\t"
			"1:\n\t"
			"vmovupd  (%[s]), %%ymm0\n\t"
			"vroundpd $0, %%ymm0, %%ymm0\n\t"
			"vmovupd  %%ymm0, (%[d])\n\t"
			"add $32, %[s]\n\t"
			"add $32, %[d]\n\t"
			"dec %[cnt]\n\t"
			"jnz 1b\n\t"
			"vzeroupper\n\t"
			: [s] "+r"(s), [d] "+r"(d), [cnt] "+r"(blocks)
			:
			: "ymm0", "cc", "memory"
		);
	}
	for (size_t rem = n & 3u; rem > 0u; --rem, ++s, ++d)
	{
		double r = 0.0;
		__asm__ volatile("vroundsd $0, %[x], %[x], %[r]" : [r] "=x"(r) : [x] "x"(*s));
		*d = r;
	}
}
#endif // U_MATH_HAS_AVX

#if U_MATH_HAS_SSE42
U_MATH_SSE42_ATTR
inline void abs_batch_i32_sse42(const int32_t* in, int32_t* out, size_t n) noexcept
{
	size_t blocks = n >> 2;
	const int32_t* s = in;
	int32_t* d = out;
	if (blocks > 0u)
	{
		__asm__ volatile(
			".p2align 4\n\t"
			"1:\n\t"
			"movdqu (%[s]), %%xmm0\n\t"
			"pabsd  %%xmm0, %%xmm0\n\t"
			"movdqu %%xmm0, (%[d])\n\t"
			"add $16, %[s]\n\t"
			"add $16, %[d]\n\t"
			"dec %[cnt]\n\t"
			"jnz 1b\n\t"
			: [s] "+r"(s), [d] "+r"(d), [cnt] "+r"(blocks)
			:
			: "xmm0", "cc", "memory"
		);
	}
	for (size_t rem = n & 3u; rem > 0u; --rem, ++s, ++d)
	{
		const int32_t v = *s;
		*d = (v < 0 && v != INT32_MIN) ? -v : v;
	}
}

U_MATH_SSE42_ATTR
inline void clamp_batch_i32_sse42(const int32_t* in, int32_t* out, size_t n, int32_t lo, int32_t hi) noexcept
{
	size_t blocks = n >> 2;
	const int32_t* s = in;
	int32_t* d = out;
	if (blocks > 0u)
	{
		alignas(16) const int32_t vlo[4] = { lo, lo, lo, lo };
		alignas(16) const int32_t vhi[4] = { hi, hi, hi, hi };
		__asm__ volatile(
			"movdqa (%[lo]), %%xmm1\n\t"
			"movdqa (%[hi]), %%xmm2\n\t"
			".p2align 4\n\t"
			"1:\n\t"
			"movdqu (%[s]), %%xmm0\n\t"
			"pmaxsd %%xmm1, %%xmm0\n\t"
			"pminsd %%xmm2, %%xmm0\n\t"
			"movdqu %%xmm0, (%[d])\n\t"
			"add $16, %[s]\n\t"
			"add $16, %[d]\n\t"
			"dec %[cnt]\n\t"
			"jnz 1b\n\t"
			: [s] "+r"(s), [d] "+r"(d), [cnt] "+r"(blocks)
			: [lo] "r"(vlo), [hi] "r"(vhi)
			: "xmm0", "xmm1", "xmm2", "cc", "memory"
		);
	}
	for (size_t rem = n & 3u; rem > 0u; --rem, ++s, ++d)
	{
		const int32_t v = *s;
		*d = (v < lo) ? lo : ((v > hi) ? hi : v);
	}
}

U_MATH_SSE42_ATTR
inline void abs_batch_f64_sse42(const double* in, double* out, size_t n) noexcept
{
	size_t blocks = n >> 1;
	const double* s = in;
	double* d = out;
	if (blocks > 0u)
	{
		alignas(16) static constexpr uint64_t kAbsMask[2] = {
			0x7FFFFFFFFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL
		};
		__asm__ volatile(
			"movapd (%[m]), %%xmm1\n\t"
			".p2align 4\n\t"
			"1:\n\t"
			"movupd (%[s]), %%xmm0\n\t"
			"andpd  %%xmm1, %%xmm0\n\t"
			"movupd %%xmm0, (%[d])\n\t"
			"add $16, %[s]\n\t"
			"add $16, %[d]\n\t"
			"dec %[cnt]\n\t"
			"jnz 1b\n\t"
			: [s] "+r"(s), [d] "+r"(d), [cnt] "+r"(blocks)
			: [m] "r"(kAbsMask)
			: "xmm0", "xmm1", "cc", "memory"
		);
	}
	if ((n & 1u) != 0u)
	{
		uint64_t bits = 0u;
		UMemory::copyBytes(&bits, s, sizeof(bits));
		bits &= 0x7FFFFFFFFFFFFFFFULL;
		UMemory::copyBytes(d, &bits, sizeof(bits));
	}
}

U_MATH_SSE42_ATTR
inline void fma_batch_f64_sse42(const double* a, const double* b, const double* c, double* out, size_t n) noexcept
{
	// SSE4.2 has no FMA instruction. This rung computes the identical fused
	// result elementwise through the exact core (fma_exact) instead of an
	// unfused mulpd + addpd pair, so it agrees bit for bit with the
	// AVX-512 / AVX2+FMA hardware rungs.
	for (size_t i = 0; i < n; ++i) out[i] = fma_exact(a[i], b[i], c[i]);
}

U_MATH_SSE42_ATTR
inline void sqrt_batch_f64_sse42(const double* in, double* out, size_t n) noexcept
{
	size_t blocks = n >> 1;
	const double* s = in;
	double* d = out;
	if (blocks > 0u)
	{
		__asm__ volatile(
			".p2align 4\n\t"
			"1:\n\t"
			"movupd (%[s]), %%xmm0\n\t"
			"sqrtpd %%xmm0, %%xmm0\n\t"
			"movupd %%xmm0, (%[d])\n\t"
			"add $16, %[s]\n\t"
			"add $16, %[d]\n\t"
			"dec %[cnt]\n\t"
			"jnz 1b\n\t"
			: [s] "+r"(s), [d] "+r"(d), [cnt] "+r"(blocks)
			:
			: "xmm0", "cc", "memory"
		);
	}
	if ((n & 1u) != 0u)
	{
		double r = 0.0;
		__asm__ volatile("sqrtsd %[x], %[r]" : [r] "=x"(r) : [x] "x"(*s));
		*d = r;
	}
}

U_MATH_SSE42_ATTR
inline void round_rne_batch_f64_sse42(const double* in, double* out, size_t n) noexcept
{
	size_t blocks = n >> 1;
	const double* s = in;
	double* d = out;
	if (blocks > 0u)
	{
		__asm__ volatile(
			".p2align 4\n\t"
			"1:\n\t"
			"movupd  (%[s]), %%xmm0\n\t"
			"roundpd $0, %%xmm0, %%xmm0\n\t"
			"movupd  %%xmm0, (%[d])\n\t"
			"add $16, %[s]\n\t"
			"add $16, %[d]\n\t"
			"dec %[cnt]\n\t"
			"jnz 1b\n\t"
			: [s] "+r"(s), [d] "+r"(d), [cnt] "+r"(blocks)
			:
			: "xmm0", "cc", "memory"
		);
	}
	if ((n & 1u) != 0u)
	{
		double r = 0.0;
		__asm__ volatile("roundsd $0, %[x], %[r]" : [r] "=x"(r) : [x] "x"(*s));
		*d = r;
	}
}
#endif // U_MATH_HAS_SSE42
} // namespace u_math_detail

class UMath
{
public:
	// --- DAZ-immune bit-level IEEE-754 conversions ---
	template <typename To, typename From>
	[[nodiscard]] U_MATH_HD static inline To bitCast(const From& src) noexcept
	{
		static_assert(sizeof(To) == sizeof(From), "UMath::bitCast requires equal sizes");
		static_assert(u_is_trivially_copyable_v<To> && u_is_trivially_copyable_v<From>,
		              "UMath::bitCast requires trivially copyable types");
		To dst;
		UMemory::copyBytes(&dst, &src, sizeof(To));
		return dst;
	}

	[[nodiscard]] U_MATH_HD static inline uint32_t floatToBits(float v) noexcept { return bitCast<uint32_t>(v); }
	[[nodiscard]] U_MATH_HD static inline float bitsToFloat(uint32_t b) noexcept { return bitCast<float>(b); }
	[[nodiscard]] U_MATH_HD static inline uint64_t doubleToBits(double v) noexcept { return bitCast<uint64_t>(v); }
	[[nodiscard]] U_MATH_HD static inline double bitsToDouble(uint64_t b) noexcept { return bitCast<double>(b); }

	// --- Pure bit-level IEEE-754 classification (zero <cmath>, DAZ-immune) ---
	[[nodiscard]] U_MATH_HD static inline bool isNaN(double v) noexcept
	{
		const uint64_t b = doubleToBits(v);
		return ((b & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) && ((b & 0x000FFFFFFFFFFFFFULL) != 0ULL);
	}
	[[nodiscard]] U_MATH_HD static inline bool isNaN(float v) noexcept
	{
		const uint32_t b = floatToBits(v);
		return ((b & 0x7F800000u) == 0x7F800000u) && ((b & 0x007FFFFFu) != 0u);
	}
	[[nodiscard]] U_MATH_HD static inline bool isInf(double v) noexcept
	{
		const uint64_t b = doubleToBits(v);
		return (b & 0x7FFFFFFFFFFFFFFFULL) == 0x7FF0000000000000ULL;
	}
	[[nodiscard]] U_MATH_HD static inline bool isInf(float v) noexcept
	{
		const uint32_t b = floatToBits(v);
		return (b & 0x7FFFFFFFu) == 0x7F800000u;
	}
	[[nodiscard]] U_MATH_HD static inline bool isFinite(double v) noexcept
	{
		return (doubleToBits(v) & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
	}
	[[nodiscard]] U_MATH_HD static inline bool isFinite(float v) noexcept
	{
		return (floatToBits(v) & 0x7F800000u) != 0x7F800000u;
	}
	[[nodiscard]] U_MATH_HD static inline bool signBit(double v) noexcept
	{
		return (doubleToBits(v) >> 63) != 0ULL;
	}
	[[nodiscard]] U_MATH_HD static inline bool signBit(float v) noexcept
	{
		return (floatToBits(v) >> 31) != 0u;
	}

	// --- Scalar abs / fabs / min / max / clamp ---
	[[nodiscard]] U_MATH_HD static constexpr int32_t absI32(int32_t v) noexcept
	{
		return (v < 0 && v != INT32_MIN) ? -v : v;
	}
	[[nodiscard]] U_MATH_HD static constexpr int64_t absI64(int64_t v) noexcept
	{
		return (v < 0 && v != INT64_MIN) ? -v : v;
	}
	[[nodiscard]] U_MATH_HD static inline double fabs(double v) noexcept
	{
		return bitsToDouble(doubleToBits(v) & 0x7FFFFFFFFFFFFFFFULL);
	}
	[[nodiscard]] U_MATH_HD static inline float fabs(float v) noexcept
	{
		return bitsToFloat(floatToBits(v) & 0x7FFFFFFFu);
	}

	template <typename T>
	[[nodiscard]] U_MATH_HD static constexpr const T& min(const T& a, const T& b) noexcept
	{
		return (b < a) ? b : a;
	}
	template <typename T>
	[[nodiscard]] U_MATH_HD static constexpr const T& max(const T& a, const T& b) noexcept
	{
		return (a < b) ? b : a;
	}
	template <typename T>
	[[nodiscard]] U_MATH_HD static constexpr const T& clamp(const T& v, const T& lo, const T& hi) noexcept
	{
		return (v < lo) ? lo : ((hi < v) ? hi : v);
	}

	// --- Bit-level exact IEEE-754 trunc / floor / ceil / rintRne (zero <cmath>) ---
	[[nodiscard]] U_MATH_HD static inline double trunc(double v) noexcept
	{
		const uint64_t bits = doubleToBits(v);
		const int exp = static_cast<int>((bits >> 52) & 0x7FFULL) - 1023;
		if (exp < 0) return bitsToDouble(bits & 0x8000000000000000ULL);
		if (exp >= 52) return v; // already integral, Inf, or NaN
		const uint64_t fracMask = (1ULL << (52 - exp)) - 1ULL;
		return bitsToDouble(bits & ~fracMask);
	}

	[[nodiscard]] U_MATH_HD static inline double floor(double v) noexcept
	{
		if (!isFinite(v)) return v;
		const double t = trunc(v);
		return (v < t) ? (t - 1.0) : t;
	}

	[[nodiscard]] U_MATH_HD static inline double ceil(double v) noexcept
	{
		if (!isFinite(v)) return v;
		const double t = trunc(v);
		return (v > t) ? (t + 1.0) : t;
	}

	// Exact IEEE-754 round-to-nearest-even (independent of MXCSR rounding mode).
	[[nodiscard]] U_MATH_HD static inline double rintRne(double v) noexcept
	{
		const uint64_t bits = doubleToBits(v);
		const uint64_t sign = bits & 0x8000000000000000ULL;
		const uint64_t absBits = bits & 0x7FFFFFFFFFFFFFFFULL;
		const int exp = static_cast<int>(absBits >> 52) - 1023;
		if (exp >= 52) return v; // already integral, Inf, or NaN
		if (exp < -1) return bitsToDouble(sign); // |v| < 0.5
		if (exp == -1)
		{
			// 0.5 <= |v| < 1.0: ties (exact 0.5) round to even (0.0); > 0.5 rounds to 1.0
			const uint64_t frac = absBits & 0x000FFFFFFFFFFFFFULL;
			return (frac == 0ULL) ? bitsToDouble(sign) : bitsToDouble(sign | 0x3FF0000000000000ULL);
		}
		const int fracBits = 52 - exp;
		const uint64_t halfBit = 1ULL << (fracBits - 1);
		const uint64_t fracMask = (1ULL << fracBits) - 1ULL;
		const uint64_t frac = absBits & fracMask;
		uint64_t res = absBits & ~fracMask;
		const uint64_t lsb = (res >> fracBits) & 1ULL;
		if (frac > halfBit || (frac == halfBit && lsb != 0ULL))
		{
			res += (1ULL << fracBits);
		}
		return bitsToDouble(sign | res);
	}

	// --- Scalar sqrt (CUDA device intrinsic, x86 SSE2 sqrtsd, or pure Newton-Raphson) ---
	[[nodiscard]] U_MATH_HD static inline double sqrt(double v) noexcept
	{
#if defined(__CUDA_ARCH__)
		return __dsqrt_rn(v);
#elif U_MATH_X86_64 && (defined(__GNUC__) || defined(__clang__))
		double r = 0.0;
		__asm__("sqrtsd %1, %0" : "=x"(r) : "x"(v));
		return r;
#elif U_MATH_X86_64 && defined(_MSC_VER)
		// SSE2 sqrtsd is correctly rounded, matching the GCC/Clang path.
		return _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(v)));
#else
		if (isNaN(v) || v == 0.0) return v;
		if (v < 0.0) return bitsToDouble(0x7FF8000000000000ULL);
		if (isInf(v)) return v;
		// Bit-level initial seed + 6 Newton-Raphson iterations for full 53-bit precision
		uint64_t b = doubleToBits(v);
		b = (b >> 1) + 0x1FF8000000000000ULL;
		double x = bitsToDouble(b);
		for (int i = 0; i < 6; ++i) x = 0.5 * (x + v / x);
		return x;
#endif
	}

	// --- Bit operations (clz / ctz / popcnt) with CUDA & host intrinsics ---
	[[nodiscard]] U_MATH_HD static inline int clz32(uint32_t x) noexcept
	{
		if (x == 0u) return 32;
#if defined(__CUDA_ARCH__)
		return __clz(static_cast<int>(x));
#elif defined(__GNUC__) || defined(__clang__)
		return __builtin_clz(x);
#elif defined(_MSC_VER)
		unsigned long idx = 0;
		_BitScanReverse(&idx, x);
		return 31 - static_cast<int>(idx);
#else
		int n = 0;
		while ((x & 0x80000000u) == 0u) { x <<= 1; ++n; }
		return n;
#endif
	}

	[[nodiscard]] U_MATH_HD static inline int clz64(uint64_t x) noexcept
	{
		if (x == 0ULL) return 64;
#if defined(__CUDA_ARCH__)
		return __clzll(static_cast<long long>(x));
#elif defined(__GNUC__) || defined(__clang__)
		return __builtin_clzll(x);
#elif defined(_MSC_VER) && defined(_M_X64)
		unsigned long idx = 0;
		_BitScanReverse64(&idx, x);
		return 63 - static_cast<int>(idx);
#else
		int n = 0;
		while ((x & (1ULL << 63)) == 0ULL) { x <<= 1; ++n; }
		return n;
#endif
	}

	[[nodiscard]] U_MATH_HD static inline int ctz64(uint64_t x) noexcept
	{
		if (x == 0ULL) return 64;
#if defined(__CUDA_ARCH__)
		return __ffsll(static_cast<long long>(x)) - 1;
#elif defined(__GNUC__) || defined(__clang__)
		return __builtin_ctzll(x);
#elif defined(_MSC_VER) && defined(_M_X64)
		unsigned long idx = 0;
		_BitScanForward64(&idx, x);
		return static_cast<int>(idx);
#else
		int n = 0;
		while ((x & 1ULL) == 0ULL) { x >>= 1; ++n; }
		return n;
#endif
	}

	[[nodiscard]] U_MATH_HD static inline int popcnt64(uint64_t x) noexcept
	{
#if defined(__CUDA_ARCH__)
		return __popcll(static_cast<unsigned long long>(x));
#elif defined(__GNUC__) || defined(__clang__)
		return __builtin_popcountll(x);
#else
		int c = 0;
		while (x != 0ULL) { x &= (x - 1ULL); ++c; }
		return c;
#endif
	}

	// --- Inline AVX-512 / AVX2 batch vector operations (runtime CPUID/XGETBV gated,
	//     independent of udec_set_backend(); scalar fallback) ---
	static inline void absBatchI32(const int32_t* in, int32_t* out, size_t n) noexcept
	{
#if U_MATH_HAS_AVX512
		if (n >= 16u && u_mem_detail::has_avx512())
		{
			u_math_detail::abs_batch_i32_avx512(in, out, n);
			return;
		}
#endif
#if U_MATH_HAS_AVX2
		if (n >= 8u && u_mem_detail::has_avx2())
		{
			u_math_detail::abs_batch_i32_avx2(in, out, n);
			return;
		}
#endif
#if U_MATH_HAS_AVX
		if (n >= 4u && u_mem_detail::has_avx())
		{
			u_math_detail::abs_batch_i32_avx(in, out, n);
			return;
		}
#endif
#if U_MATH_HAS_SSE42
		if (n >= 4u && u_mem_detail::has_sse42())
		{
			u_math_detail::abs_batch_i32_sse42(in, out, n);
			return;
		}
#endif
		for (size_t i = 0; i < n; ++i) out[i] = absI32(in[i]);
	}

	static inline void clampBatchI32(const int32_t* in, int32_t* out, size_t n, int32_t lo, int32_t hi) noexcept
	{
#if U_MATH_HAS_AVX512
		if (n >= 16u && u_mem_detail::has_avx512())
		{
			u_math_detail::clamp_batch_i32_avx512(in, out, n, lo, hi);
			return;
		}
#endif
#if U_MATH_HAS_AVX2
		if (n >= 8u && u_mem_detail::has_avx2())
		{
			u_math_detail::clamp_batch_i32_avx2(in, out, n, lo, hi);
			return;
		}
#endif
#if U_MATH_HAS_AVX
		if (n >= 4u && u_mem_detail::has_avx())
		{
			u_math_detail::clamp_batch_i32_avx(in, out, n, lo, hi);
			return;
		}
#endif
#if U_MATH_HAS_SSE42
		if (n >= 4u && u_mem_detail::has_sse42())
		{
			u_math_detail::clamp_batch_i32_sse42(in, out, n, lo, hi);
			return;
		}
#endif
		for (size_t i = 0; i < n; ++i) out[i] = clamp(in[i], lo, hi);
	}

	static inline void absBatchF64(const double* in, double* out, size_t n) noexcept
	{
#if U_MATH_HAS_AVX512
		if (n >= 8u && u_mem_detail::has_avx512())
		{
			u_math_detail::abs_batch_f64_avx512(in, out, n);
			return;
		}
#endif
#if U_MATH_HAS_AVX2
		if (n >= 4u && u_mem_detail::has_avx2())
		{
			u_math_detail::abs_batch_f64_avx2(in, out, n);
			return;
		}
#endif
#if U_MATH_HAS_AVX
		if (n >= 4u && u_mem_detail::has_avx())
		{
			u_math_detail::abs_batch_f64_avx(in, out, n);
			return;
		}
#endif
#if U_MATH_HAS_SSE42
		if (n >= 2u && u_mem_detail::has_sse42())
		{
			u_math_detail::abs_batch_f64_sse42(in, out, n);
			return;
		}
#endif
		for (size_t i = 0; i < n; ++i) out[i] = fabs(in[i]);
	}

	// Fused multiply-add with a single RNE rounding on every backend:
	// hardware FMA where the ISA has one (AVX-512, AVX2+FMA), the exact
	// bit-level core (u_math_detail::fma_exact) where it does not (AVX,
	// SSE4.2, scalar). No rung computes the unfused mul-then-add form, so
	// results are bit-identical across backends.
	static inline void fmaBatchF64(const double* a, const double* b, const double* c, double* out, size_t n) noexcept
	{
#if U_MATH_HAS_AVX512
		if (n >= 8u && u_mem_detail::has_avx512())
		{
			u_math_detail::fma_batch_f64_avx512(a, b, c, out, n);
			return;
		}
#endif
#if U_MATH_HAS_AVX2
		if (n >= 4u && u_mem_detail::has_avx2_fma())
		{
			u_math_detail::fma_batch_f64_avx2(a, b, c, out, n);
			return;
		}
#endif
#if U_MATH_HAS_AVX
		if (n >= 4u && u_mem_detail::has_avx())
		{
			u_math_detail::fma_batch_f64_avx(a, b, c, out, n);
			return;
		}
#endif
#if U_MATH_HAS_SSE42
		if (n >= 2u && u_mem_detail::has_sse42())
		{
			u_math_detail::fma_batch_f64_sse42(a, b, c, out, n);
			return;
		}
#endif
		for (size_t i = 0; i < n; ++i) out[i] = u_math_detail::fma_exact(a[i], b[i], c[i]);
	}

	static inline void sqrtBatchF64(const double* in, double* out, size_t n) noexcept
	{
#if U_MATH_HAS_AVX512
		if (n >= 8u && u_mem_detail::has_avx512())
		{
			u_math_detail::sqrt_batch_f64_avx512(in, out, n);
			return;
		}
#endif
#if U_MATH_HAS_AVX2
		if (n >= 4u && u_mem_detail::has_avx2())
		{
			u_math_detail::sqrt_batch_f64_avx2(in, out, n);
			return;
		}
#endif
#if U_MATH_HAS_AVX
		if (n >= 4u && u_mem_detail::has_avx())
		{
			u_math_detail::sqrt_batch_f64_avx(in, out, n);
			return;
		}
#endif
#if U_MATH_HAS_SSE42
		if (n >= 2u && u_mem_detail::has_sse42())
		{
			u_math_detail::sqrt_batch_f64_sse42(in, out, n);
			return;
		}
#endif
		for (size_t i = 0; i < n; ++i) out[i] = sqrt(in[i]);
	}

	static inline void roundRneBatchF64(const double* in, double* out, size_t n) noexcept
	{
#if U_MATH_HAS_AVX512
		if (n >= 8u && u_mem_detail::has_avx512())
		{
			u_math_detail::round_rne_batch_f64_avx512(in, out, n);
			return;
		}
#endif
#if U_MATH_HAS_AVX2
		if (n >= 4u && u_mem_detail::has_avx2())
		{
			u_math_detail::round_rne_batch_f64_avx2(in, out, n);
			return;
		}
#endif
#if U_MATH_HAS_AVX
		if (n >= 4u && u_mem_detail::has_avx())
		{
			u_math_detail::round_rne_batch_f64_avx(in, out, n);
			return;
		}
#endif
#if U_MATH_HAS_SSE42
		if (n >= 2u && u_mem_detail::has_sse42())
		{
			u_math_detail::round_rne_batch_f64_sse42(in, out, n);
			return;
		}
#endif
		for (size_t i = 0; i < n; ++i) out[i] = rintRne(in[i]);
	}
};

#undef U_MATH_HD
#undef U_MATH_X86_64
#undef U_MATH_HAS_AVX512
#undef U_MATH_AVX512_ATTR
#undef U_MATH_HAS_AVX2
#ifdef U_MATH_AVX2_ATTR
#  undef U_MATH_AVX2_ATTR
#endif
#undef U_MATH_HAS_AVX
#ifdef U_MATH_AVX_ATTR
#  undef U_MATH_AVX_ATTR
#endif
#undef U_MATH_HAS_SSE42
#ifdef U_MATH_SSE42_ATTR
#  undef U_MATH_SSE42_ATTR
#endif

#endif // UDECIMAL_INCLUDE_UMATH_H_
