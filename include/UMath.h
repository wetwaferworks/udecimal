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
	size_t blocks = n >> 2;
	const double* pa = a;
	const double* pb = b;
	const double* pc = c;
	double* pd = out;
	if (blocks > 0u)
	{
		__asm__ volatile(
			".p2align 4\n\t"
			"1:\n\t"
			"vmovupd (%[pa]), %%ymm0\n\t"
			"vmovupd (%[pb]), %%ymm1\n\t"
			"vmovupd (%[pc]), %%ymm2\n\t"
			"vmulpd  %%ymm1, %%ymm0, %%ymm0\n\t"
			"vaddpd  %%ymm2, %%ymm0, %%ymm0\n\t"
			"vmovupd %%ymm0, (%[pd])\n\t"
			"add $32, %[pa]\n\t"
			"add $32, %[pb]\n\t"
			"add $32, %[pc]\n\t"
			"add $32, %[pd]\n\t"
			"dec %[cnt]\n\t"
			"jnz 1b\n\t"
			"vzeroupper\n\t"
			: [pa] "+r"(pa), [pb] "+r"(pb), [pc] "+r"(pc), [pd] "+r"(pd), [cnt] "+r"(blocks)
			:
			: "ymm0", "ymm1", "ymm2", "cc", "memory"
		);
	}
	for (size_t rem = n & 3u; rem > 0u; --rem, ++pa, ++pb, ++pc, ++pd)
	{
		*pd = (*pa) * (*pb) + (*pc);
	}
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
	size_t blocks = n >> 1;
	const double* pa = a;
	const double* pb = b;
	const double* pc = c;
	double* pd = out;
	if (blocks > 0u)
	{
		__asm__ volatile(
			".p2align 4\n\t"
			"1:\n\t"
			"movupd (%[pa]), %%xmm0\n\t"
			"movupd (%[pb]), %%xmm1\n\t"
			"movupd (%[pc]), %%xmm2\n\t"
			"mulpd  %%xmm1, %%xmm0\n\t"
			"addpd  %%xmm2, %%xmm0\n\t"
			"movupd %%xmm0, (%[pd])\n\t"
			"add $16, %[pa]\n\t"
			"add $16, %[pb]\n\t"
			"add $16, %[pc]\n\t"
			"add $16, %[pd]\n\t"
			"dec %[cnt]\n\t"
			"jnz 1b\n\t"
			: [pa] "+r"(pa), [pb] "+r"(pb), [pc] "+r"(pc), [pd] "+r"(pd), [cnt] "+r"(blocks)
			:
			: "xmm0", "xmm1", "xmm2", "cc", "memory"
		);
	}
	if ((n & 1u) != 0u) *pd = (*pa) * (*pb) + (*pc);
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

	// --- Inline AVX-512 / AVX2 batch vector operations (runtime-gated, scalar fallback) ---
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
		for (size_t i = 0; i < n; ++i) out[i] = a[i] * b[i] + c[i];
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
