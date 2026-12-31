// UMemory.h
// Lightweight C-backed aligned memory allocator and bulk byte operations
// (copy, zero, fill, compare) with runtime-gated inline AVX-512 / AVX2
// fast paths and CUDA __host__ __device__ scalar fallbacks.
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

#ifndef UDECIMAL_INCLUDE_UMEMORY_H_
#define UDECIMAL_INCLUDE_UMEMORY_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_MSC_VER) && !defined(__CUDA_ARCH__)
#  include <intrin.h>
#  if defined(UDEC_ENABLE_AVX512) || defined(UDEC_ENABLE_AVX2) || defined(UDEC_ENABLE_AVX) || defined(UDEC_ENABLE_SSE42) || defined(__AVX2__) || defined(__AVX512F__) || defined(__AVX__) || defined(__SSE4_2__)
#    include <immintrin.h>
#  endif
#endif

#if defined(__CUDACC__)
#  define U_MEM_HD __host__ __device__
#else
#  define U_MEM_HD
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__CUDA_ARCH__)
#  define U_MEM_X86_64 1
#else
#  define U_MEM_X86_64 0
#endif

#if U_MEM_X86_64 && (defined(UDEC_ENABLE_AVX512) || defined(__AVX512F__)) && (defined(__GNUC__) || defined(__clang__))
#  define U_MEM_HAS_AVX512 1
#  define U_MEM_AVX512_ATTR __attribute__((target("avx512f,avx512bw,avx512vl")))
#else
#  define U_MEM_HAS_AVX512 0
#endif

#if U_MEM_X86_64 && (defined(UDEC_ENABLE_AVX2) || defined(__AVX2__)) && (defined(__GNUC__) || defined(__clang__))
#  define U_MEM_HAS_AVX2 1
#  define U_MEM_AVX2_ATTR __attribute__((target("avx2")))
#else
#  define U_MEM_HAS_AVX2 0
#endif

#if U_MEM_X86_64 && (defined(UDEC_ENABLE_AVX) || defined(__AVX__)) && (defined(__GNUC__) || defined(__clang__))
#  define U_MEM_HAS_AVX 1
#  define U_MEM_AVX_ATTR __attribute__((target("avx")))
#else
#  define U_MEM_HAS_AVX 0
#endif

#if U_MEM_X86_64 && (defined(UDEC_ENABLE_SSE42) || defined(__SSE4_2__) || defined(__SSE4_1__)) && (defined(__GNUC__) || defined(__clang__))
#  define U_MEM_HAS_SSE42 1
#  define U_MEM_SSE42_ATTR __attribute__((target("sse4.2")))
#else
#  define U_MEM_HAS_SSE42 0
#endif

namespace u_mem_detail
{
#if U_MEM_X86_64
// Maintenance note: detect_simd_mask is a second, independent CPUID
// implementation alongside query_cpu_info in UDecimal.h. It exists because
// the lightweight headers cannot depend on UDecimal.h, and it produces one
// extra bit the core ladder does not expose (AVX2+FMA, mask 4, consumed by
// UMath's dispatch). The two implementations must agree on every shared
// condition (SSE4.1 and SSE4.2 required as a pair, OSXSAVE checked before
// XCR0, YMM mask 0x06, ZMM mask 0xE6, AVX-512 F/DQ/BW/VL); any gating change
// must be mirrored in both places.
inline uint32_t detect_simd_mask() noexcept
{
	uint32_t mask = 0u;
	uint32_t maxLeaf = 0u;
	uint32_t ebx7 = 0u, ecx1 = 0u;
	uint64_t xcr0 = 0ULL;
#if defined(_MSC_VER)
	int regs[4] = { 0, 0, 0, 0 };
	__cpuid(regs, 0);
	maxLeaf = static_cast<uint32_t>(regs[0]);
	if (maxLeaf >= 1u)
	{
		__cpuid(regs, 1);
		ecx1 = static_cast<uint32_t>(regs[2]);
	}
	const bool osxsave = ((ecx1 & (1u << 27)) != 0u);
	if (osxsave) xcr0 = _xgetbv(0);
	if (maxLeaf >= 7u)
	{
		__cpuidex(regs, 7, 0);
		ebx7 = static_cast<uint32_t>(regs[1]);
	}
#else
	uint32_t eax = 0u, ebx = 0u, ecx = 0u, edx = 0u;
	__asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(0u), "c"(0u));
	maxLeaf = eax;
	if (maxLeaf >= 1u)
	{
		__asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(1u), "c"(0u));
		ecx1 = ecx;
	}
	const bool osxsave = ((ecx1 & (1u << 27)) != 0u);
	if (osxsave)
	{
		uint32_t xlo = 0u, xhi = 0u;
		__asm__ __volatile__("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0u));
		xcr0 = (static_cast<uint64_t>(xhi) << 32) | static_cast<uint64_t>(xlo);
	}
	if (maxLeaf >= 7u)
	{
		__asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(7u), "c"(0u));
		ebx7 = ebx;
	}
#endif
	const bool sse41 = ((ecx1 & (1u << 19)) != 0u);
	const bool sse42 = ((ecx1 & (1u << 20)) != 0u);
	const bool avx1  = ((ecx1 & (1u << 28)) != 0u);
	const bool fma   = ((ecx1 & (1u << 12)) != 0u);
	const bool ymmOk = osxsave && ((xcr0 & 0x06ULL) == 0x06ULL);
	const bool zmmOk = osxsave && ((xcr0 & 0xE6ULL) == 0xE6ULL);
	if (sse41 && sse42) mask |= 8u; // SSE4.1 + SSE4.2
	if (ymmOk && avx1)  mask |= 16u; // AVX (1.0)
	if (ymmOk && ((ebx7 & (1u << 5)) != 0u)) mask |= 1u; // AVX2
	if (ymmOk && ((ebx7 & (1u << 5)) != 0u) && fma) mask |= 4u; // AVX2+FMA
	const uint32_t kAvx512Bits = (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31); // F, DQ, BW, VL
	if (zmmOk && ((ebx7 & kAvx512Bits) == kAvx512Bits)) mask |= 2u; // AVX-512
	return mask;
}

inline uint32_t simd_mask() noexcept
{
	static const uint32_t kMask = detect_simd_mask();
	return kMask;
}

inline bool has_sse42() noexcept { return (simd_mask() & 8u) != 0u; }
inline bool has_avx() noexcept { return (simd_mask() & 16u) != 0u; }
inline bool has_avx2() noexcept { return (simd_mask() & 1u) != 0u; }
inline bool has_avx2_fma() noexcept { return (simd_mask() & 4u) != 0u; }
inline bool has_avx512() noexcept { return (simd_mask() & 2u) != 0u; }
#else
inline bool has_sse42() noexcept { return false; }
inline bool has_avx() noexcept { return false; }
inline bool has_avx2() noexcept { return false; }
inline bool has_avx2_fma() noexcept { return false; }
inline bool has_avx512() noexcept { return false; }
#endif

#if U_MEM_HAS_AVX512
U_MEM_AVX512_ATTR
inline void copy_bytes_avx512(uint8_t* dst, const uint8_t* src, size_t n) noexcept
{
	size_t i = 0;
	for (; i + 64u <= n; i += 64u)
	{
		__asm__ volatile(
			"vmovdqu64 (%[s]), %%zmm0\n\t"
			"vmovdqu64 %%zmm0, (%[d])\n\t"
			:
			: [s] "r"(src + i), [d] "r"(dst + i)
			: "zmm0", "memory"
		);
	}
	for (; i < n; ++i) dst[i] = src[i];
}

U_MEM_AVX512_ATTR
inline void fill_bytes_avx512(uint8_t* dst, uint8_t val, size_t n) noexcept
{
	size_t blocks = n >> 6;
	uint8_t* d = dst;
	if (blocks > 0u)
	{
		const uint32_t b = static_cast<uint32_t>(val);
		__asm__ volatile(
			"vpbroadcastb %[b], %%zmm0\n\t"
			".p2align 4\n\t"
			"1:\n\t"
			"vmovdqu64 %%zmm0, (%[d])\n\t"
			"add $64, %[d]\n\t"
			"dec %[cnt]\n\t"
			"jnz 1b\n\t"
			"vzeroupper\n\t"
			: [d] "+r"(d), [cnt] "+r"(blocks)
			: [b] "r"(b)
			: "zmm0", "cc", "memory"
		);
	}
	for (size_t rem = n & 63u; rem > 0u; --rem) *d++ = val;
}

U_MEM_AVX512_ATTR
inline bool equal_bytes_avx512(const uint8_t* a, const uint8_t* b, size_t n) noexcept
{
	size_t i = 0;
	for (; i + 64u <= n; i += 64u)
	{
		uint64_t neqMask = 0u;
		__asm__ volatile(
			"vmovdqu64 (%[pa]), %%zmm0\n\t"
			"vmovdqu64 (%[pb]), %%zmm1\n\t"
			"vpcmpneqb %%zmm1, %%zmm0, %%k1\n\t"
			"kmovq     %%k1, %[m]\n\t"
			: [m] "=r"(neqMask)
			: [pa] "r"(a + i), [pb] "r"(b + i)
			: "zmm0", "zmm1", "k1", "memory"
		);
		if (neqMask != 0u) return false;
	}
	for (; i < n; ++i)
	{
		if (a[i] != b[i]) return false;
	}
	return true;
}
#endif

#if U_MEM_HAS_AVX2
U_MEM_AVX2_ATTR
inline void copy_bytes_avx2(uint8_t* dst, const uint8_t* src, size_t n) noexcept
{
	size_t i = 0;
	for (; i + 32u <= n; i += 32u)
	{
		__asm__ volatile(
			"vmovdqu (%[s]), %%ymm0\n\t"
			"vmovdqu %%ymm0, (%[d])\n\t"
			:
			: [s] "r"(src + i), [d] "r"(dst + i)
			: "ymm0", "memory"
		);
	}
	for (; i < n; ++i) dst[i] = src[i];
}

U_MEM_AVX2_ATTR
inline void fill_bytes_avx2(uint8_t* dst, uint8_t val, size_t n) noexcept
{
	size_t blocks = n >> 5;
	uint8_t* d = dst;
	if (blocks > 0u)
	{
		const uint32_t b = static_cast<uint32_t>(val);
		__asm__ volatile(
			"vmovd        %[b], %%xmm0\n\t"
			"vpbroadcastb %%xmm0, %%ymm0\n\t"
			".p2align 4\n\t"
			"1:\n\t"
			"vmovdqu %%ymm0, (%[d])\n\t"
			"add $32, %[d]\n\t"
			"dec %[cnt]\n\t"
			"jnz 1b\n\t"
			"vzeroupper\n\t"
			: [d] "+r"(d), [cnt] "+r"(blocks)
			: [b] "r"(b)
			: "ymm0", "cc", "memory"
		);
	}
	for (size_t rem = n & 31u; rem > 0u; --rem) *d++ = val;
}

U_MEM_AVX2_ATTR
inline bool equal_bytes_avx2(const uint8_t* a, const uint8_t* b, size_t n) noexcept
{
	size_t i = 0;
	for (; i + 32u <= n; i += 32u)
	{
		uint32_t eqMask = 0u;
		__asm__ volatile(
			"vmovdqu   (%[pa]), %%ymm0\n\t"
			"vmovdqu   (%[pb]), %%ymm1\n\t"
			"vpcmpeqb  %%ymm1, %%ymm0, %%ymm0\n\t"
			"vpmovmskb %%ymm0, %[m]\n\t"
			: [m] "=r"(eqMask)
			: [pa] "r"(a + i), [pb] "r"(b + i)
			: "ymm0", "ymm1", "memory"
		);
		if (eqMask != 0xFFFFFFFFu) return false;
	}
	for (; i < n; ++i)
	{
		if (a[i] != b[i]) return false;
	}
	return true;
}
#endif
#if U_MEM_HAS_AVX
U_MEM_AVX_ATTR
inline void copy_bytes_avx(uint8_t* dst, const uint8_t* src, size_t n) noexcept
{
	size_t blocks = n >> 5;
	const uint8_t* s = src;
	uint8_t* d = dst;
	if (blocks > 0u)
	{
		__asm__ volatile(
			".p2align 4\n\t"
			"1:\n\t"
			"vmovdqu (%[s]), %%ymm0\n\t"
			"vmovdqu %%ymm0, (%[d])\n\t"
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
	for (size_t rem = n & 31u; rem > 0u; --rem) *d++ = *s++;
}

U_MEM_AVX_ATTR
inline void fill_bytes_avx(uint8_t* dst, uint8_t val, size_t n) noexcept
{
	size_t blocks = n >> 5;
	uint8_t* d = dst;
	if (blocks > 0u)
	{
		const uint64_t pat64 = static_cast<uint64_t>(val) * 0x0101010101010101ULL;
		alignas(32) const uint64_t pat[4] = { pat64, pat64, pat64, pat64 };
		__asm__ volatile(
			"vmovdqa (%[p]), %%ymm0\n\t"
			".p2align 4\n\t"
			"1:\n\t"
			"vmovdqu %%ymm0, (%[d])\n\t"
			"add $32, %[d]\n\t"
			"dec %[cnt]\n\t"
			"jnz 1b\n\t"
			"vzeroupper\n\t"
			: [d] "+r"(d), [cnt] "+r"(blocks)
			: [p] "r"(pat)
			: "ymm0", "cc", "memory"
		);
	}
	for (size_t rem = n & 31u; rem > 0u; --rem) *d++ = val;
}

U_MEM_AVX_ATTR
inline bool equal_bytes_avx(const uint8_t* a, const uint8_t* b, size_t n) noexcept
{
	size_t i = 0;
	for (; i + 16u <= n; i += 16u)
	{
		uint32_t eqMask = 0u;
		__asm__ volatile(
			"vmovdqu   (%[pa]), %%xmm0\n\t"
			"vmovdqu   (%[pb]), %%xmm1\n\t"
			"vpcmpeqb  %%xmm1, %%xmm0, %%xmm0\n\t"
			"vpmovmskb %%xmm0, %[m]\n\t"
			: [m] "=r"(eqMask)
			: [pa] "r"(a + i), [pb] "r"(b + i)
			: "xmm0", "xmm1", "memory"
		);
		if (eqMask != 0xFFFFu) return false;
	}
	for (; i < n; ++i)
	{
		if (a[i] != b[i]) return false;
	}
	return true;
}
#endif

#if U_MEM_HAS_SSE42
U_MEM_SSE42_ATTR
inline void copy_bytes_sse42(uint8_t* dst, const uint8_t* src, size_t n) noexcept
{
	size_t blocks = n >> 4;
	const uint8_t* s = src;
	uint8_t* d = dst;
	if (blocks > 0u)
	{
		__asm__ volatile(
			".p2align 4\n\t"
			"1:\n\t"
			"movdqu (%[s]), %%xmm0\n\t"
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
	for (size_t rem = n & 15u; rem > 0u; --rem) *d++ = *s++;
}

U_MEM_SSE42_ATTR
inline void fill_bytes_sse42(uint8_t* dst, uint8_t val, size_t n) noexcept
{
	size_t blocks = n >> 4;
	uint8_t* d = dst;
	if (blocks > 0u)
	{
		const uint64_t pat64 = static_cast<uint64_t>(val) * 0x0101010101010101ULL;
		alignas(16) const uint64_t pat[2] = { pat64, pat64 };
		__asm__ volatile(
			"movdqa (%[p]), %%xmm0\n\t"
			".p2align 4\n\t"
			"1:\n\t"
			"movdqu %%xmm0, (%[d])\n\t"
			"add $16, %[d]\n\t"
			"dec %[cnt]\n\t"
			"jnz 1b\n\t"
			: [d] "+r"(d), [cnt] "+r"(blocks)
			: [p] "r"(pat)
			: "xmm0", "cc", "memory"
		);
	}
	for (size_t rem = n & 15u; rem > 0u; --rem) *d++ = val;
}

U_MEM_SSE42_ATTR
inline bool equal_bytes_sse42(const uint8_t* a, const uint8_t* b, size_t n) noexcept
{
	size_t i = 0;
	for (; i + 16u <= n; i += 16u)
	{
		uint32_t eqMask = 0u;
		__asm__ volatile(
			"movdqu   (%[pa]), %%xmm0\n\t"
			"movdqu   (%[pb]), %%xmm1\n\t"
			"pcmpeqb  %%xmm1, %%xmm0\n\t"
			"pmovmskb %%xmm0, %[m]\n\t"
			: [m] "=r"(eqMask)
			: [pa] "r"(a + i), [pb] "r"(b + i)
			: "xmm0", "xmm1", "memory"
		);
		if (eqMask != 0xFFFFu) return false;
	}
	for (; i < n; ++i)
	{
		if (a[i] != b[i]) return false;
	}
	return true;
}
#endif
} // namespace u_mem_detail

class UMemory
{
public:
	// Portable C aligned allocation (power-of-two alignment >= sizeof(void*), default 64 bytes).
	// Returns nullptr on zero size or allocation failure. Free with UMemory::alignedFree().
	[[nodiscard]] static inline void* alignedAlloc(size_t bytes, size_t alignment = 64u) noexcept
	{
		if (bytes == 0u) return nullptr;
		if (alignment < sizeof(void*)) alignment = sizeof(void*);
		if ((alignment & (alignment - 1u)) != 0u) return nullptr;
		const size_t overhead = alignment - 1u + sizeof(void*);
		if (bytes > SIZE_MAX - overhead) return nullptr;
		void* raw = malloc(bytes + overhead);
		if (raw == nullptr) return nullptr;
		const uintptr_t base = reinterpret_cast<uintptr_t>(raw) + sizeof(void*);
		const uintptr_t aligned = (base + (alignment - 1u)) & ~(alignment - 1u);
		reinterpret_cast<void**>(aligned)[-1] = raw;
		return reinterpret_cast<void*>(aligned);
	}

	static inline void alignedFree(void* ptr) noexcept
	{
		if (ptr == nullptr) return;
		void* raw = reinterpret_cast<void**>(ptr)[-1];
		free(raw);
	}

	// Non-overlapping bulk byte copy with inline AVX-512 / AVX2 fast paths and CUDA scalar fallback.
	U_MEM_HD static inline void copyBytes(void* dst, const void* src, size_t n) noexcept
	{
		if (n == 0u || dst == src) return;
#if defined(__CUDA_ARCH__)
		uint8_t* d = static_cast<uint8_t*>(dst);
		const uint8_t* s = static_cast<const uint8_t*>(src);
		for (size_t i = 0; i < n; ++i) d[i] = s[i];
#else
		if (n >= 64u)
		{
#  if U_MEM_HAS_AVX512
			if (u_mem_detail::has_avx512())
			{
				u_mem_detail::copy_bytes_avx512(static_cast<uint8_t*>(dst), static_cast<const uint8_t*>(src), n);
				return;
			}
#  endif
#  if U_MEM_HAS_AVX2
			if (u_mem_detail::has_avx2())
			{
				u_mem_detail::copy_bytes_avx2(static_cast<uint8_t*>(dst), static_cast<const uint8_t*>(src), n);
				return;
			}
#  endif
#  if U_MEM_HAS_AVX
			if (u_mem_detail::has_avx())
			{
				u_mem_detail::copy_bytes_avx(static_cast<uint8_t*>(dst), static_cast<const uint8_t*>(src), n);
				return;
			}
#  endif
#  if U_MEM_HAS_SSE42
			if (u_mem_detail::has_sse42())
			{
				u_mem_detail::copy_bytes_sse42(static_cast<uint8_t*>(dst), static_cast<const uint8_t*>(src), n);
				return;
			}
#  endif
		}
		memcpy(dst, src, n);
#endif
	}

	// Note: UMemory is a standalone header and dispatches directly via CPUID/XGETBV
	// independently of udec_set_backend().
	// Overlap-safe bulk byte move (C memmove equivalent, CUDA __host__ __device__ safe).
	U_MEM_HD static inline void moveBytes(void* dst, const void* src, size_t n) noexcept
	{
		if (n == 0u || dst == src) return;
#if defined(__CUDA_ARCH__)
		uint8_t* d = static_cast<uint8_t*>(dst);
		const uint8_t* s = static_cast<const uint8_t*>(src);
		if (reinterpret_cast<uintptr_t>(d) < reinterpret_cast<uintptr_t>(s))
		{
			for (size_t i = 0; i < n; ++i) d[i] = s[i];
		}
		else
		{
			for (size_t i = n; i-- > 0;) d[i] = s[i];
		}
#else
		memmove(dst, src, n);
#endif
	}

	// Bulk byte fill with inline AVX-512 / AVX2 fast paths and CUDA scalar fallback.
	U_MEM_HD static inline void fillBytes(void* dst, uint8_t val, size_t n) noexcept
	{
		if (n == 0u) return;
#if defined(__CUDA_ARCH__)
		uint8_t* d = static_cast<uint8_t*>(dst);
		for (size_t i = 0; i < n; ++i) d[i] = val;
#else
		if (n >= 64u)
		{
#  if U_MEM_HAS_AVX512
			if (u_mem_detail::has_avx512())
			{
				u_mem_detail::fill_bytes_avx512(static_cast<uint8_t*>(dst), val, n);
				return;
			}
#  endif
#  if U_MEM_HAS_AVX2
			if (u_mem_detail::has_avx2())
			{
				u_mem_detail::fill_bytes_avx2(static_cast<uint8_t*>(dst), val, n);
				return;
			}
#  endif
#  if U_MEM_HAS_AVX
			if (u_mem_detail::has_avx())
			{
				u_mem_detail::fill_bytes_avx(static_cast<uint8_t*>(dst), val, n);
				return;
			}
#  endif
#  if U_MEM_HAS_SSE42
			if (u_mem_detail::has_sse42())
			{
				u_mem_detail::fill_bytes_sse42(static_cast<uint8_t*>(dst), val, n);
				return;
			}
#  endif
		}
		memset(dst, static_cast<int>(val), n);
#endif
	}

	U_MEM_HD static inline void zeroBytes(void* dst, size_t n) noexcept
	{
		fillBytes(dst, 0u, n);
	}

	// Bulk byte equality check with inline AVX-512 / AVX2 fast paths and CUDA scalar fallback.
	[[nodiscard]] U_MEM_HD static inline bool equalBytes(const void* a, const void* b, size_t n) noexcept
	{
		if (n == 0u || a == b) return true;
#if defined(__CUDA_ARCH__)
		const uint8_t* pa = static_cast<const uint8_t*>(a);
		const uint8_t* pb = static_cast<const uint8_t*>(b);
		for (size_t i = 0; i < n; ++i)
		{
			if (pa[i] != pb[i]) return false;
		}
		return true;
#else
		if (n >= 64u)
		{
#  if U_MEM_HAS_AVX512
			if (u_mem_detail::has_avx512())
			{
				return u_mem_detail::equal_bytes_avx512(static_cast<const uint8_t*>(a), static_cast<const uint8_t*>(b), n);
			}
#  endif
#  if U_MEM_HAS_AVX2
			if (u_mem_detail::has_avx2())
			{
				return u_mem_detail::equal_bytes_avx2(static_cast<const uint8_t*>(a), static_cast<const uint8_t*>(b), n);
			}
#  endif
#  if U_MEM_HAS_AVX
			if (u_mem_detail::has_avx())
			{
				return u_mem_detail::equal_bytes_avx(static_cast<const uint8_t*>(a), static_cast<const uint8_t*>(b), n);
			}
#  endif
#  if U_MEM_HAS_SSE42
			if (u_mem_detail::has_sse42())
			{
				return u_mem_detail::equal_bytes_sse42(static_cast<const uint8_t*>(a), static_cast<const uint8_t*>(b), n);
			}
#  endif
		}
		return memcmp(a, b, n) == 0;
#endif
	}
};

#undef U_MEM_HD
#undef U_MEM_X86_64
#undef U_MEM_HAS_AVX512
#undef U_MEM_AVX512_ATTR
#undef U_MEM_HAS_AVX2
#ifdef U_MEM_AVX2_ATTR
#  undef U_MEM_AVX2_ATTR
#endif
#undef U_MEM_HAS_AVX
#ifdef U_MEM_AVX_ATTR
#  undef U_MEM_AVX_ATTR
#endif
#undef U_MEM_HAS_SSE42
#ifdef U_MEM_SSE42_ATTR
#  undef U_MEM_SSE42_ATTR
#endif

#endif // UDECIMAL_INCLUDE_UMEMORY_H_
