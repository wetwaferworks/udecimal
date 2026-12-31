// UAlgorithm.h
// Lightweight C-style algorithm primitives (zero <algorithm>/<numeric>/<functional>)
// with inline AVX-512 / AVX2 fast paths for bulk fill, copy, equal, min/max,
// and sum reductions, plus CUDA __host__ __device__ scalar support.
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

#ifndef UDECIMAL_INCLUDE_UALGORITHM_H_
#define UDECIMAL_INCLUDE_UALGORITHM_H_

#include "UMath.h"
#include "UMemory.h"
#include "UTraits.h"

#include <stddef.h>
#include <stdint.h>

#if defined(__CUDACC__)
#  define U_ALG_HD __host__ __device__
#else
#  define U_ALG_HD
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__CUDA_ARCH__)
#  define U_ALG_X86_64 1
#else
#  define U_ALG_X86_64 0
#endif

#if U_ALG_X86_64 && (defined(UDEC_ENABLE_AVX512) || defined(__AVX512F__)) && (defined(__GNUC__) || defined(__clang__))
#  define U_ALG_HAS_AVX512 1
#  define U_ALG_AVX512_ATTR __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl")))
#else
#  define U_ALG_HAS_AVX512 0
#endif

#if U_ALG_X86_64 && (defined(UDEC_ENABLE_AVX2) || defined(__AVX2__)) && (defined(__GNUC__) || defined(__clang__))
#  define U_ALG_HAS_AVX2 1
#  define U_ALG_AVX2_ATTR __attribute__((target("avx2")))
#else
#  define U_ALG_HAS_AVX2 0
#endif

#if U_ALG_X86_64 && (defined(UDEC_ENABLE_AVX) || defined(__AVX__)) && (defined(__GNUC__) || defined(__clang__))
#  define U_ALG_HAS_AVX 1
#  define U_ALG_AVX_ATTR __attribute__((target("avx")))
#else
#  define U_ALG_HAS_AVX 0
#endif

#if U_ALG_X86_64 && (defined(UDEC_ENABLE_SSE42) || defined(__SSE4_2__) || defined(__SSE4_1__)) && (defined(__GNUC__) || defined(__clang__))
#  define U_ALG_HAS_SSE42 1
#  define U_ALG_SSE42_ATTR __attribute__((target("sse4.2")))
#else
#  define U_ALG_HAS_SSE42 0
#endif

namespace u_alg_detail
{
#if U_ALG_HAS_AVX512
U_ALG_AVX512_ATTR
inline void fill_i32_avx512(int32_t* dst, size_t n, int32_t val) noexcept
{
	size_t i = 0;
	if (n >= 16u)
	{
		__asm__ volatile("vpbroadcastd %[v], %%zmm0\n\t" : : [v] "r"(val) : "zmm0");
		for (; i + 16u <= n; i += 16u)
		{
			__asm__ volatile("vmovdqu32 %%zmm0, (%[d])\n\t" : : [d] "r"(dst + i) : "zmm0", "memory");
		}
	}
	for (; i < n; ++i) dst[i] = val;
}

U_ALG_AVX512_ATTR
inline int64_t sum_i32_avx512(const int32_t* data, size_t n) noexcept
{
	size_t i = 0;
	int64_t total = 0;
	if (n >= 16u)
	{
		alignas(64) int64_t lanes[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
		__asm__ volatile("vpxorq %%zmm0, %%zmm0, %%zmm0\n\t" : : : "zmm0");
		for (; i + 16u <= n; i += 16u)
		{
			__asm__ volatile(
				"vpmovsxdq (%[p]), %%zmm1\n\t"
				"vpmovsxdq 32(%[p]), %%zmm2\n\t"
				"vpaddq    %%zmm1, %%zmm0, %%zmm0\n\t"
				"vpaddq    %%zmm2, %%zmm0, %%zmm0\n\t"
				:
				: [p] "r"(data + i)
				: "zmm0", "zmm1", "zmm2"
			);
		}
		__asm__ volatile("vmovdqa64 %%zmm0, (%[out])\n\t" : : [out] "r"(lanes) : "zmm0", "memory");
		for (int k = 0; k < 8; ++k) total += lanes[k];
	}
	for (; i < n; ++i) total += static_cast<int64_t>(data[i]);
	return total;
}

U_ALG_AVX512_ATTR
inline int32_t min_i32_avx512(const int32_t* data, size_t n) noexcept
{
	size_t i = 0;
	int32_t best = data[0];
	if (n >= 16u)
	{
		alignas(64) int32_t lanes[16];
		__asm__ volatile("vmovdqu32 (%[p]), %%zmm0\n\t" : : [p] "r"(data) : "zmm0");
		i = 16u;
		for (; i + 16u <= n; i += 16u)
		{
			__asm__ volatile("vpminsd (%[p]), %%zmm0, %%zmm0\n\t" : : [p] "r"(data + i) : "zmm0");
		}
		__asm__ volatile("vmovdqa32 %%zmm0, (%[out])\n\t" : : [out] "r"(lanes) : "zmm0", "memory");
		best = lanes[0];
		for (int k = 1; k < 16; ++k) if (lanes[k] < best) best = lanes[k];
	}
	for (; i < n; ++i) if (data[i] < best) best = data[i];
	return best;
}

U_ALG_AVX512_ATTR
inline int32_t max_i32_avx512(const int32_t* data, size_t n) noexcept
{
	size_t i = 0;
	int32_t best = data[0];
	if (n >= 16u)
	{
		alignas(64) int32_t lanes[16];
		__asm__ volatile("vmovdqu32 (%[p]), %%zmm0\n\t" : : [p] "r"(data) : "zmm0");
		i = 16u;
		for (; i + 16u <= n; i += 16u)
		{
			__asm__ volatile("vpmaxsd (%[p]), %%zmm0, %%zmm0\n\t" : : [p] "r"(data + i) : "zmm0");
		}
		__asm__ volatile("vmovdqa32 %%zmm0, (%[out])\n\t" : : [out] "r"(lanes) : "zmm0", "memory");
		best = lanes[0];
		for (int k = 1; k < 16; ++k) if (lanes[k] > best) best = lanes[k];
	}
	for (; i < n; ++i) if (data[i] > best) best = data[i];
	return best;
}
#endif // U_ALG_HAS_AVX512

#if U_ALG_HAS_AVX2
U_ALG_AVX2_ATTR
inline void fill_i32_avx2(int32_t* dst, size_t n, int32_t val) noexcept
{
	size_t i = 0;
	if (n >= 8u)
	{
		__asm__ volatile(
			"vmovd        %[v], %%xmm0\n\t"
			"vpbroadcastd %%xmm0, %%ymm0\n\t"
			:
			: [v] "r"(val)
			: "ymm0"
		);
		for (; i + 8u <= n; i += 8u)
		{
			__asm__ volatile("vmovdqu %%ymm0, (%[d])\n\t" : : [d] "r"(dst + i) : "ymm0", "memory");
		}
	}
	for (; i < n; ++i) dst[i] = val;
}

U_ALG_AVX2_ATTR
inline int64_t sum_i32_avx2(const int32_t* data, size_t n) noexcept
{
	size_t i = 0;
	int64_t total = 0;
	if (n >= 8u)
	{
		alignas(32) int64_t lanes[4] = { 0, 0, 0, 0 };
		__asm__ volatile("vpxor %%ymm0, %%ymm0, %%ymm0\n\t" : : : "ymm0");
		for (; i + 8u <= n; i += 8u)
		{
			__asm__ volatile(
				"vpmovsxdq (%[p]), %%ymm1\n\t"
				"vpmovsxdq 16(%[p]), %%ymm2\n\t"
				"vpaddq    %%ymm1, %%ymm0, %%ymm0\n\t"
				"vpaddq    %%ymm2, %%ymm0, %%ymm0\n\t"
				:
				: [p] "r"(data + i)
				: "ymm0", "ymm1", "ymm2"
			);
		}
		__asm__ volatile("vmovdqa %%ymm0, (%[out])\n\t" : : [out] "r"(lanes) : "ymm0", "memory");
		for (int k = 0; k < 4; ++k) total += lanes[k];
	}
	for (; i < n; ++i) total += static_cast<int64_t>(data[i]);
	return total;
}

U_ALG_AVX2_ATTR
inline int32_t min_i32_avx2(const int32_t* data, size_t n) noexcept
{
	size_t i = 0;
	int32_t best = data[0];
	if (n >= 8u)
	{
		alignas(32) int32_t lanes[8];
		__asm__ volatile("vmovdqu (%[p]), %%ymm0\n\t" : : [p] "r"(data) : "ymm0");
		i = 8u;
		for (; i + 8u <= n; i += 8u)
		{
			__asm__ volatile("vpminsd (%[p]), %%ymm0, %%ymm0\n\t" : : [p] "r"(data + i) : "ymm0");
		}
		__asm__ volatile("vmovdqa %%ymm0, (%[out])\n\t" : : [out] "r"(lanes) : "ymm0", "memory");
		best = lanes[0];
		for (int k = 1; k < 8; ++k) if (lanes[k] < best) best = lanes[k];
	}
	for (; i < n; ++i) if (data[i] < best) best = data[i];
	return best;
}

U_ALG_AVX2_ATTR
inline int32_t max_i32_avx2(const int32_t* data, size_t n) noexcept
{
	size_t i = 0;
	int32_t best = data[0];
	if (n >= 8u)
	{
		alignas(32) int32_t lanes[8];
		__asm__ volatile("vmovdqu (%[p]), %%ymm0\n\t" : : [p] "r"(data) : "ymm0");
		i = 8u;
		for (; i + 8u <= n; i += 8u)
		{
			__asm__ volatile("vpmaxsd (%[p]), %%ymm0, %%ymm0\n\t" : : [p] "r"(data + i) : "ymm0");
		}
		__asm__ volatile("vmovdqa %%ymm0, (%[out])\n\t" : : [out] "r"(lanes) : "ymm0", "memory");
		best = lanes[0];
		for (int k = 1; k < 8; ++k) if (lanes[k] > best) best = lanes[k];
	}
	for (; i < n; ++i) if (data[i] > best) best = data[i];
	return best;
}
#endif // U_ALG_HAS_AVX2

#if U_ALG_HAS_AVX
U_ALG_AVX_ATTR
inline void fill_i32_avx(int32_t* dst, size_t n, int32_t val) noexcept
{
	size_t blocks = n >> 2;
	int32_t* d = dst;
	if (blocks > 0u)
	{
		alignas(16) const int32_t v[4] = { val, val, val, val };
		__asm__ volatile(
			"vmovdqa (%[v]), %%xmm0\n\t"
			".p2align 4\n\t"
			"1:\n\t"
			"vmovdqu %%xmm0, (%[d])\n\t"
			"add $16, %[d]\n\t"
			"dec %[cnt]\n\t"
			"jnz 1b\n\t"
			: [d] "+r"(d), [cnt] "+r"(blocks)
			: [v] "r"(v)
			: "xmm0", "cc", "memory"
		);
	}
	for (size_t rem = n & 3u; rem > 0u; --rem) *d++ = val;
}

U_ALG_AVX_ATTR
inline int64_t sum_i32_avx(const int32_t* data, size_t n) noexcept
{
	int64_t total = 0;
	size_t blocks = n >> 2;
	const int32_t* p = data;
	if (blocks > 0u)
	{
		alignas(16) int64_t lanes[2] = { 0, 0 };
		__asm__ volatile(
			"vpxor %%xmm0, %%xmm0, %%xmm0\n\t"
			".p2align 4\n\t"
			"1:\n\t"
			"vpmovsxdq (%[p]),  %%xmm1\n\t"
			"vpmovsxdq 8(%[p]), %%xmm2\n\t"
			"vpaddq    %%xmm1, %%xmm0, %%xmm0\n\t"
			"vpaddq    %%xmm2, %%xmm0, %%xmm0\n\t"
			"add $16, %[p]\n\t"
			"dec %[cnt]\n\t"
			"jnz 1b\n\t"
			"vmovdqa %%xmm0, (%[out])\n\t"
			: [p] "+r"(p), [cnt] "+r"(blocks)
			: [out] "r"(lanes)
			: "xmm0", "xmm1", "xmm2", "cc", "memory"
		);
		total = lanes[0] + lanes[1];
	}
	for (size_t rem = n & 3u; rem > 0u; --rem) total += static_cast<int64_t>(*p++);
	return total;
}

U_ALG_AVX_ATTR
inline int32_t min_i32_avx(const int32_t* data, size_t n) noexcept
{
	int32_t best = data[0];
	size_t blocks = n >> 2;
	const int32_t* p = data;
	if (blocks > 0u)
	{
		alignas(16) int32_t lanes[4];
		__asm__ volatile(
			"vmovdqu (%[p]), %%xmm0\n\t"
			"add $16, %[p]\n\t"
			"dec %[cnt]\n\t"
			"jz 2f\n\t"
			".p2align 4\n\t"
			"1:\n\t"
			"vpminsd (%[p]), %%xmm0, %%xmm0\n\t"
			"add $16, %[p]\n\t"
			"dec %[cnt]\n\t"
			"jnz 1b\n\t"
			"2:\n\t"
			"vmovdqa %%xmm0, (%[out])\n\t"
			: [p] "+r"(p), [cnt] "+r"(blocks)
			: [out] "r"(lanes)
			: "xmm0", "cc", "memory"
		);
		best = lanes[0];
		for (int k = 1; k < 4; ++k) if (lanes[k] < best) best = lanes[k];
	}
	for (size_t rem = n & 3u; rem > 0u; --rem, ++p) if (*p < best) best = *p;
	return best;
}

U_ALG_AVX_ATTR
inline int32_t max_i32_avx(const int32_t* data, size_t n) noexcept
{
	int32_t best = data[0];
	size_t blocks = n >> 2;
	const int32_t* p = data;
	if (blocks > 0u)
	{
		alignas(16) int32_t lanes[4];
		__asm__ volatile(
			"vmovdqu (%[p]), %%xmm0\n\t"
			"add $16, %[p]\n\t"
			"dec %[cnt]\n\t"
			"jz 2f\n\t"
			".p2align 4\n\t"
			"1:\n\t"
			"vpmaxsd (%[p]), %%xmm0, %%xmm0\n\t"
			"add $16, %[p]\n\t"
			"dec %[cnt]\n\t"
			"jnz 1b\n\t"
			"2:\n\t"
			"vmovdqa %%xmm0, (%[out])\n\t"
			: [p] "+r"(p), [cnt] "+r"(blocks)
			: [out] "r"(lanes)
			: "xmm0", "cc", "memory"
		);
		best = lanes[0];
		for (int k = 1; k < 4; ++k) if (lanes[k] > best) best = lanes[k];
	}
	for (size_t rem = n & 3u; rem > 0u; --rem, ++p) if (*p > best) best = *p;
	return best;
}
#endif // U_ALG_HAS_AVX

#if U_ALG_HAS_SSE42
U_ALG_SSE42_ATTR
inline void fill_i32_sse42(int32_t* dst, size_t n, int32_t val) noexcept
{
	size_t blocks = n >> 2;
	int32_t* d = dst;
	if (blocks > 0u)
	{
		alignas(16) const int32_t v[4] = { val, val, val, val };
		__asm__ volatile(
			"movdqa (%[v]), %%xmm0\n\t"
			".p2align 4\n\t"
			"1:\n\t"
			"movdqu %%xmm0, (%[d])\n\t"
			"add $16, %[d]\n\t"
			"dec %[cnt]\n\t"
			"jnz 1b\n\t"
			: [d] "+r"(d), [cnt] "+r"(blocks)
			: [v] "r"(v)
			: "xmm0", "cc", "memory"
		);
	}
	for (size_t rem = n & 3u; rem > 0u; --rem) *d++ = val;
}

U_ALG_SSE42_ATTR
inline int64_t sum_i32_sse42(const int32_t* data, size_t n) noexcept
{
	int64_t total = 0;
	size_t blocks = n >> 2;
	const int32_t* p = data;
	if (blocks > 0u)
	{
		alignas(16) int64_t lanes[2] = { 0, 0 };
		__asm__ volatile(
			"pxor %%xmm0, %%xmm0\n\t"
			".p2align 4\n\t"
			"1:\n\t"
			"pmovsxdq (%[p]),  %%xmm1\n\t"
			"pmovsxdq 8(%[p]), %%xmm2\n\t"
			"paddq    %%xmm1, %%xmm0\n\t"
			"paddq    %%xmm2, %%xmm0\n\t"
			"add $16, %[p]\n\t"
			"dec %[cnt]\n\t"
			"jnz 1b\n\t"
			"movdqa %%xmm0, (%[out])\n\t"
			: [p] "+r"(p), [cnt] "+r"(blocks)
			: [out] "r"(lanes)
			: "xmm0", "xmm1", "xmm2", "cc", "memory"
		);
		total = lanes[0] + lanes[1];
	}
	for (size_t rem = n & 3u; rem > 0u; --rem) total += static_cast<int64_t>(*p++);
	return total;
}

U_ALG_SSE42_ATTR
inline int32_t min_i32_sse42(const int32_t* data, size_t n) noexcept
{
	int32_t best = data[0];
	size_t blocks = n >> 2;
	const int32_t* p = data;
	if (blocks > 0u)
	{
		alignas(16) int32_t lanes[4];
		__asm__ volatile(
			"movdqu (%[p]), %%xmm0\n\t"
			"add $16, %[p]\n\t"
			"dec %[cnt]\n\t"
			"jz 2f\n\t"
			".p2align 4\n\t"
			"1:\n\t"
			"movdqu (%[p]), %%xmm1\n\t"
			"pminsd %%xmm1, %%xmm0\n\t"
			"add $16, %[p]\n\t"
			"dec %[cnt]\n\t"
			"jnz 1b\n\t"
			"2:\n\t"
			"movdqa %%xmm0, (%[out])\n\t"
			: [p] "+r"(p), [cnt] "+r"(blocks)
			: [out] "r"(lanes)
			: "xmm0", "xmm1", "cc", "memory"
		);
		best = lanes[0];
		for (int k = 1; k < 4; ++k) if (lanes[k] < best) best = lanes[k];
	}
	for (size_t rem = n & 3u; rem > 0u; --rem, ++p) if (*p < best) best = *p;
	return best;
}

U_ALG_SSE42_ATTR
inline int32_t max_i32_sse42(const int32_t* data, size_t n) noexcept
{
	int32_t best = data[0];
	size_t blocks = n >> 2;
	const int32_t* p = data;
	if (blocks > 0u)
	{
		alignas(16) int32_t lanes[4];
		__asm__ volatile(
			"movdqu (%[p]), %%xmm0\n\t"
			"add $16, %[p]\n\t"
			"dec %[cnt]\n\t"
			"jz 2f\n\t"
			".p2align 4\n\t"
			"1:\n\t"
			"movdqu (%[p]), %%xmm1\n\t"
			"pmaxsd %%xmm1, %%xmm0\n\t"
			"add $16, %[p]\n\t"
			"dec %[cnt]\n\t"
			"jnz 1b\n\t"
			"2:\n\t"
			"movdqa %%xmm0, (%[out])\n\t"
			: [p] "+r"(p), [cnt] "+r"(blocks)
			: [out] "r"(lanes)
			: "xmm0", "xmm1", "cc", "memory"
		);
		best = lanes[0];
		for (int k = 1; k < 4; ++k) if (lanes[k] > best) best = lanes[k];
	}
	for (size_t rem = n & 3u; rem > 0u; --rem, ++p) if (*p > best) best = *p;
	return best;
}
#endif // U_ALG_HAS_SSE42

template <typename T, typename Compare>
U_ALG_HD inline void insertion_sort(T* first, T* last, Compare comp)
{
	for (T* it = first + 1; it < last; ++it)
	{
		T key = u_move(*it);
		T* hole = it;
		while (hole > first && comp(key, *(hole - 1)))
		{
			*hole = u_move(*(hole - 1));
			--hole;
		}
		*hole = u_move(key);
	}
}

template <typename T, typename Compare>
U_ALG_HD inline void sift_down(T* base, size_t start, size_t count, Compare comp)
{
	size_t root = start;
	while (root * 2u + 1u < count)
	{
		size_t child = root * 2u + 1u;
		if (child + 1u < count && comp(base[child], base[child + 1u])) ++child;
		if (comp(base[root], base[child]))
		{
			T tmp = u_move(base[root]);
			base[root] = u_move(base[child]);
			base[child] = u_move(tmp);
			root = child;
		}
		else
		{
			break;
		}
	}
}

template <typename T, typename Compare>
U_ALG_HD inline void heap_sort(T* first, T* last, Compare comp)
{
	const size_t n = static_cast<size_t>(last - first);
	if (n < 2u) return;
	for (size_t i = n / 2u; i-- > 0;) sift_down(first, i, n, comp);
	for (size_t end = n - 1u; end > 0u; --end)
	{
		T tmp = u_move(first[0]);
		first[0] = u_move(first[end]);
		first[end] = u_move(tmp);
		sift_down(first, 0u, end, comp);
	}
}

template <typename T, typename Compare>
U_ALG_HD inline void intro_sort(T* first, T* last, int depthLimit, Compare comp)
{
	while (last - first > 16)
	{
		if (depthLimit == 0)
		{
			heap_sort(first, last, comp);
			return;
		}
		--depthLimit;
		T* mid = first + (last - first) / 2;
		T* back = last - 1;
		if (comp(*mid, *first)) { T t = u_move(*mid); *mid = u_move(*first); *first = u_move(t); }
		if (comp(*back, *mid))  { T t = u_move(*back); *back = u_move(*mid); *mid = u_move(t); }
		if (comp(*mid, *first)) { T t = u_move(*mid); *mid = u_move(*first); *first = u_move(t); }
		T pivot = *mid;
		T* i = first;
		T* j = last;
		for (;;)
		{
			while (comp(*i, pivot)) ++i;
			--j;
			while (comp(pivot, *j)) --j;
			if (!(i < j)) break;
			T t = u_move(*i);
			*i = u_move(*j);
			*j = u_move(t);
			++i;
		}
		intro_sort(i, last, depthLimit, comp);
		last = i;
	}
	if (last - first > 1) insertion_sort(first, last, comp);
}
} // namespace u_alg_detail

class UAlgorithm
{
public:
	template <typename T>
	[[nodiscard]] U_ALG_HD static constexpr const T& min(const T& a, const T& b) noexcept
	{
		return (b < a) ? b : a;
	}

	template <typename T>
	[[nodiscard]] U_ALG_HD static constexpr const T& max(const T& a, const T& b) noexcept
	{
		return (a < b) ? b : a;
	}

	template <typename T>
	[[nodiscard]] U_ALG_HD static constexpr const T& clamp(const T& v, const T& lo, const T& hi) noexcept
	{
		return (v < lo) ? lo : ((hi < v) ? hi : v);
	}

	template <typename T>
	U_ALG_HD static inline void swap(T& a, T& b) noexcept
	{
		T tmp = u_move(a);
		a = u_move(b);
		b = u_move(tmp);
	}

	// Strict total order on raw pointers without <functional> / std::less.
	[[nodiscard]] U_ALG_HD static inline bool ptrLess(const void* a, const void* b) noexcept
	{
		return reinterpret_cast<uintptr_t>(a) < reinterpret_cast<uintptr_t>(b);
	}

	// Note: UAlgorithm is a standalone header and dispatches SIMD helpers via
	// CPUID/XGETBV independently of udec_set_backend().
	template <typename T>
	U_ALG_HD static inline void fillN(T* dst, size_t n, const T& val)
	{
		if (n == 0u) return;
		if constexpr (u_is_same_v<T, uint8_t> || u_is_same_v<T, char> || u_is_same_v<T, int8_t>)
		{
			UMemory::fillBytes(dst, static_cast<uint8_t>(val), n);
		}
		else
		{
#if !defined(__CUDA_ARCH__)
		if constexpr (u_is_same_v<T, int32_t>)
		{
#  if U_ALG_HAS_AVX512
			if (n >= 16u && u_mem_detail::has_avx512())
			{
				u_alg_detail::fill_i32_avx512(dst, n, val);
				return;
			}
#  endif
#  if U_ALG_HAS_AVX2
			if (n >= 8u && u_mem_detail::has_avx2())
			{
				u_alg_detail::fill_i32_avx2(dst, n, val);
				return;
			}
#  endif
#  if U_ALG_HAS_AVX
			if (n >= 4u && u_mem_detail::has_avx())
			{
				u_alg_detail::fill_i32_avx(dst, n, val);
				return;
			}
#  endif
#  if U_ALG_HAS_SSE42
			if (n >= 4u && u_mem_detail::has_sse42())
			{
				u_alg_detail::fill_i32_sse42(dst, n, val);
				return;
			}
#  endif
		}
#endif
		for (size_t i = 0; i < n; ++i) dst[i] = val;
	}
	}

	template <typename T, typename V>
	U_ALG_HD static inline void fill(T* first, T* last, const V& val)
	{
		if (last > first) fillN(first, static_cast<size_t>(last - first), static_cast<T>(val));
	}

	template <typename T>
	U_ALG_HD static inline T* copyN(const T* src, size_t n, T* dst)
	{
		if (n == 0u) return dst;
		if constexpr (u_is_trivially_copyable_v<T>)
		{
			UMemory::copyBytes(dst, src, n * sizeof(T));
			return dst + n;
		}
		else
		{
			for (size_t i = 0; i < n; ++i) dst[i] = src[i];
			return dst + n;
		}
	}

	template <typename T>
	U_ALG_HD static inline T* copy(const T* first, const T* last, T* dst)
	{
		return (last > first) ? copyN(first, static_cast<size_t>(last - first), dst) : dst;
	}

	template <typename T>
	U_ALG_HD static inline T* moveRange(T* first, T* last, T* dst)
	{
		if (last <= first) return dst;
		const size_t n = static_cast<size_t>(last - first);
		if constexpr (u_is_trivially_copyable_v<T>)
		{
			UMemory::moveBytes(dst, first, n * sizeof(T));
			return dst + n;
		}
		else
		{
			for (size_t i = 0; i < n; ++i) dst[i] = u_move(first[i]);
			return dst + n;
		}
	}

	template <typename T>
	[[nodiscard]] U_ALG_HD static inline bool equal(const T* first1, const T* last1, const T* first2)
	{
		if (last1 <= first1) return true;
		const size_t n = static_cast<size_t>(last1 - first1);
		if constexpr (u_is_integral_v<T>)
		{
			return UMemory::equalBytes(first1, first2, n * sizeof(T));
		}
		else
		{
			for (size_t i = 0; i < n; ++i)
			{
				if (!(first1[i] == first2[i])) return false;
			}
			return true;
		}
	}

	template <typename T>
	U_ALG_HD static inline void reverse(T* first, T* last)
	{
		while (first < last)
		{
			--last;
			if (first < last) swap(*first, *last);
			++first;
		}
	}

	template <typename T>
	[[nodiscard]] U_ALG_HD static inline const T* find(const T* first, const T* last, const T& val)
	{
		for (; first < last; ++first)
		{
			if (*first == val) return first;
		}
		return last;
	}

	template <typename T>
	[[nodiscard]] U_ALG_HD static inline const T* lowerBound(const T* first, const T* last, const T& val)
	{
		size_t count = (last > first) ? static_cast<size_t>(last - first) : 0u;
		while (count > 0u)
		{
			const size_t step = count >> 1;
			const T* it = first + step;
			if (*it < val)
			{
				first = it + 1;
				count -= step + 1u;
			}
			else
			{
				count = step;
			}
		}
		return first;
	}

	template <typename T>
	[[nodiscard]] U_ALG_HD static inline const T* upperBound(const T* first, const T* last, const T& val)
	{
		size_t count = (last > first) ? static_cast<size_t>(last - first) : 0u;
		while (count > 0u)
		{
			const size_t step = count >> 1;
			const T* it = first + step;
			if (!(val < *it))
			{
				first = it + 1;
				count -= step + 1u;
			}
			else
			{
				count = step;
			}
		}
		return first;
	}

	template <typename T, typename Compare>
	U_ALG_HD static inline void sort(T* first, T* last, Compare comp)
	{
		if (last - first < 2) return;
		const size_t n = static_cast<size_t>(last - first);
		const int depthLimit = 2 * (63 - UMath::clz64(static_cast<uint64_t>(n)));
		u_alg_detail::intro_sort(first, last, depthLimit, comp);
	}

	template <typename T>
	U_ALG_HD static inline void sort(T* first, T* last)
	{
		sort(first, last, [](const T& a, const T& b) noexcept { return a < b; });
	}

	// --- Inline AVX-512 / AVX2 reductions ---
	[[nodiscard]] U_ALG_HD static inline int64_t sumI32(const int32_t* data, size_t n) noexcept
	{
		if (n == 0u) return 0;
#if !defined(__CUDA_ARCH__)
#  if U_ALG_HAS_AVX512
		if (n >= 16u && u_mem_detail::has_avx512()) return u_alg_detail::sum_i32_avx512(data, n);
#  endif
#  if U_ALG_HAS_AVX2
		if (n >= 8u && u_mem_detail::has_avx2()) return u_alg_detail::sum_i32_avx2(data, n);
#  endif
#  if U_ALG_HAS_AVX
		if (n >= 4u && u_mem_detail::has_avx()) return u_alg_detail::sum_i32_avx(data, n);
#  endif
#  if U_ALG_HAS_SSE42
		if (n >= 4u && u_mem_detail::has_sse42()) return u_alg_detail::sum_i32_sse42(data, n);
#  endif
#endif
		int64_t total = 0;
		for (size_t i = 0; i < n; ++i) total += static_cast<int64_t>(data[i]);
		return total;
	}

	[[nodiscard]] U_ALG_HD static inline int32_t minElementI32(const int32_t* data, size_t n) noexcept
	{
		if (n == 0u) return 0;
#if !defined(__CUDA_ARCH__)
#  if U_ALG_HAS_AVX512
		if (n >= 16u && u_mem_detail::has_avx512()) return u_alg_detail::min_i32_avx512(data, n);
#  endif
#  if U_ALG_HAS_AVX2
		if (n >= 8u && u_mem_detail::has_avx2()) return u_alg_detail::min_i32_avx2(data, n);
#  endif
#  if U_ALG_HAS_AVX
		if (n >= 4u && u_mem_detail::has_avx()) return u_alg_detail::min_i32_avx(data, n);
#  endif
#  if U_ALG_HAS_SSE42
		if (n >= 4u && u_mem_detail::has_sse42()) return u_alg_detail::min_i32_sse42(data, n);
#  endif
#endif
		int32_t best = data[0];
		for (size_t i = 1; i < n; ++i) if (data[i] < best) best = data[i];
		return best;
	}

	[[nodiscard]] U_ALG_HD static inline int32_t maxElementI32(const int32_t* data, size_t n) noexcept
	{
		if (n == 0u) return 0;
#if !defined(__CUDA_ARCH__)
#  if U_ALG_HAS_AVX512
		if (n >= 16u && u_mem_detail::has_avx512()) return u_alg_detail::max_i32_avx512(data, n);
#  endif
#  if U_ALG_HAS_AVX2
		if (n >= 8u && u_mem_detail::has_avx2()) return u_alg_detail::max_i32_avx2(data, n);
#  endif
#  if U_ALG_HAS_AVX
		if (n >= 4u && u_mem_detail::has_avx()) return u_alg_detail::max_i32_avx(data, n);
#  endif
#  if U_ALG_HAS_SSE42
		if (n >= 4u && u_mem_detail::has_sse42()) return u_alg_detail::max_i32_sse42(data, n);
#  endif
#endif
		int32_t best = data[0];
		for (size_t i = 1; i < n; ++i) if (data[i] > best) best = data[i];
		return best;
	}
};

#undef U_ALG_HD
#undef U_ALG_X86_64
#undef U_ALG_HAS_AVX512
#undef U_ALG_AVX512_ATTR
#undef U_ALG_HAS_AVX2
#ifdef U_ALG_AVX2_ATTR
#  undef U_ALG_AVX2_ATTR
#endif
#undef U_ALG_HAS_AVX
#ifdef U_ALG_AVX_ATTR
#  undef U_ALG_AVX_ATTR
#endif
#undef U_ALG_HAS_SSE42
#ifdef U_ALG_SSE42_ATTR
#  undef U_ALG_SSE42_ATTR
#endif

#endif // UDECIMAL_INCLUDE_UALGORITHM_H_
