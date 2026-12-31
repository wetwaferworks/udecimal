// UMatrix.h
// Compact contiguous row-major matrix container for UDecimal<L, R> with
// overflow-checked allocation, strong exception-safe resize, zero-allocation
// *Into() math overloads, full operator overloads, cache-friendly i-k-j matmul,
// tiled 32x32 transpose, lossless wide-accumulator dot/matmul (*Wide),
// exact wide-accumulate matVecExact()/matMulExact(),
// single-step RNE quantizeInto(), residual-conserving applyDeltaInto(), and
// runtime-gated AVX-512 batch dispatch for UDecimal<2, 2>.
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

#ifndef UDECIMAL_INCLUDE_UMATRIX_H_
#define UDECIMAL_INCLUDE_UMATRIX_H_

#include "UAlgorithm.h"
#include "UDecimal.h"
#include "UMath.h"
#include "UMemory.h"
#include "UTraits.h"
#include "UVector.h"

#include <stddef.h>
#include <stdexcept>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#if !defined(__CUDA_ARCH__)
#  include <atomic>
#endif
#if defined(_WIN32) && !defined(__CUDA_ARCH__)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <io.h>
#  include <windows.h>
#elif !defined(__CUDA_ARCH__)
#  include <fcntl.h>
#  include <unistd.h>
#endif

namespace umat_detail {

inline constexpr int32_t UMAT_UDEC2_MAX_TICK = 99999999;
inline constexpr int32_t UMAT_UDEC2_MIN_TICK = -99999999;

// Local target attributes (always noinline to guarantee 0 EVEX/VEX leakage).
#if !defined(__CUDA_ARCH__) && defined(UDEC_ENABLE_AVX512) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#  define UMAT_HAS_AVX512 1
#  define UMAT_AVX512_ATTR __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq"), noinline))
#else
#  define UMAT_HAS_AVX512 0
#endif

#if !defined(__CUDA_ARCH__) && (defined(UDEC_ENABLE_AVX2) || defined(UDEC_ENABLE_AVX512)) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#  define UMAT_HAS_AVX2 1
#  define UMAT_AVX2_ATTR __attribute__((target("avx2"), noinline))
#else
#  define UMAT_HAS_AVX2 0
#endif

#if !defined(__CUDA_ARCH__) && (defined(UDEC_ENABLE_AVX) || defined(__AVX__)) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#  define UMAT_HAS_AVX 1
#  define UMAT_AVX_ATTR __attribute__((target("avx"), noinline))
#else
#  define UMAT_HAS_AVX 0
#endif

#if !defined(__CUDA_ARCH__) && (defined(UDEC_ENABLE_SSE42) || defined(__SSE4_2__) || defined(__SSE4_1__)) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#  define UMAT_HAS_SSE42 1
#  define UMAT_SSE42_ATTR __attribute__((target("sse4.2"), noinline))
#else
#  define UMAT_HAS_SSE42 0
#endif

// 64-byte-aligned C-backed RAII buffer for contiguous tick panels (UMemory::alignedAlloc).
struct AlignedInt32Buf
{
	int32_t* ptr{nullptr};
	size_t count{0};

	AlignedInt32Buf() = default;
	explicit AlignedInt32Buf(size_t n) : count(n)
	{
		if (n == 0) return;
		if (n > SIZE_MAX / sizeof(int32_t))
			throw std::length_error("UMatrix: aligned tick panel size overflows size_t");
		ptr = static_cast<int32_t*>(UMemory::alignedAlloc(n * sizeof(int32_t), 64u));
		if (ptr == nullptr) throw std::bad_alloc();
	}
	~AlignedInt32Buf() noexcept
	{
		if (ptr != nullptr)
			UMemory::alignedFree(ptr);
	}
	AlignedInt32Buf(const AlignedInt32Buf&) = delete;
	AlignedInt32Buf& operator=(const AlignedInt32Buf&) = delete;
	AlignedInt32Buf(AlignedInt32Buf&& o) noexcept : ptr(o.ptr), count(o.count)
	{
		o.ptr = nullptr;
		o.count = 0;
	}
	AlignedInt32Buf& operator=(AlignedInt32Buf&& o) noexcept
	{
		if (this != &o)
		{
			if (ptr != nullptr) UMemory::alignedFree(ptr);
			ptr = o.ptr;
			count = o.count;
			o.ptr = nullptr;
			o.count = 0;
		}
		return *this;
	}
	int32_t* data() noexcept { return ptr; }
	const int32_t* data() const noexcept { return ptr; }
};

// Minimal C FILE* RAII guard (replaces std::unique_ptr<FILE, ...> with zero <memory>).
struct UFileGuard
{
	FILE* fp{nullptr};
	explicit UFileGuard(FILE* f = nullptr) noexcept : fp(f) {}
	~UFileGuard() noexcept { if (fp != nullptr) fclose(fp); }
	UFileGuard(const UFileGuard&) = delete;
	UFileGuard& operator=(const UFileGuard&) = delete;
	FILE* get() const noexcept { return fp; }
	explicit operator bool() const noexcept { return fp != nullptr; }
	FILE* release() noexcept { FILE* r = fp; fp = nullptr; return r; }
};

inline int32_t udec2_to_tick32_scalar(const UDecimal<2, 2>& v) noexcept
{
	const int32_t mag = ((static_cast<int32_t>(v.leftPair(0)) * 100
		+ static_cast<int32_t>(v.leftPair(1))) * 100
		+ static_cast<int32_t>(v.rightPair(0))) * 100
		+ static_cast<int32_t>(v.rightPair(1));
	return v.getSign() ? -mag : mag;
}

#if UMAT_HAS_AVX512
UMAT_AVX512_ATTR
inline void umat_udec2_to_ticks_16_avx512_hw(
	const uint8_t l0[16], const uint8_t l1[16],
	const uint8_t r0[16], const uint8_t r1[16],
	const uint8_t sg[16], int32_t out[16]) noexcept
{
	const int32_t c100 = 100;
	__asm__ volatile(
		"vpmovzxbd    (%[l0]), %%zmm0\n\t"
		"vpmovzxbd    (%[l1]), %%zmm1\n\t"
		"vpmovzxbd    (%[r0]), %%zmm2\n\t"
		"vpmovzxbd    (%[r1]), %%zmm3\n\t"
		"vpbroadcastd %[c100], %%zmm4\n\t"
		"vpmulld      %%zmm4, %%zmm0, %%zmm0\n\t"
		"vpaddd       %%zmm1, %%zmm0, %%zmm0\n\t"
		"vpmulld      %%zmm4, %%zmm0, %%zmm0\n\t"
		"vpaddd       %%zmm2, %%zmm0, %%zmm0\n\t"
		"vpmulld      %%zmm4, %%zmm0, %%zmm0\n\t"
		"vpaddd       %%zmm3, %%zmm0, %%zmm0\n\t"
		"vmovdqu8     (%[sg]), %%xmm5\n\t"
		"vptestmb     %%xmm5, %%xmm5, %%k1\n\t"
		"vpxord       %%zmm6, %%zmm6, %%zmm6\n\t"
		"vpsubd       %%zmm0, %%zmm6, %%zmm0 %{%%k1%}\n\t"
		"vmovdqu32    %%zmm0, (%[out])\n\t"
		:
		: [l0]"r"(l0), [l1]"r"(l1), [r0]"r"(r0), [r1]"r"(r1),
		  [sg]"r"(sg), [out]"r"(out), [c100]"m"(c100)
		: "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "k1", "memory"
	);
}

inline void umat_unpack_udec2_avx512(const UDecimal<2, 2>* src, int32_t* dst, size_t n) noexcept
{
	alignas(64) uint8_t l0[16], l1[16], r0[16], r1[16], sg[16];
	size_t i = 0;
	for (; i + 16 <= n; i += 16)
	{
		for (size_t k = 0; k < 16; ++k)
		{
			const UDecimal<2, 2>& v = src[i + k];
			l0[k] = v.leftPair(0);
			l1[k] = v.leftPair(1);
			r0[k] = v.rightPair(0);
			r1[k] = v.rightPair(1);
			sg[k] = v.getSign() ? 1u : 0u;
		}
		umat_udec2_to_ticks_16_avx512_hw(l0, l1, r0, r1, sg, dst + i);
	}
	for (; i < n; ++i)
		dst[i] = udec2_to_tick32_scalar(src[i]);
}

// 4 rows x 16 cols exact int64 dot-product panel kernel (AVX-512 inline asm).
// Precondition: kLen <= 512 (guaranteed no int64 overflow for |tick| <= 99,999,999),
// bPanel is 64-byte aligned with stride 16 int32_t per k, accEven/accOdd are 64-byte aligned.
// Lane mapping: accEven[r][m] = col (2*m), accOdd[r][m] = col (2*m + 1).
UMAT_AVX512_ATTR
inline void umat_panel_dot_4x16_avx512_hw(
	const int32_t* a0, const int32_t* a1, const int32_t* a2, const int32_t* a3,
	const int32_t* bPanel, size_t kLen,
	int64_t accEven[4][8], int64_t accOdd[4][8]) noexcept
{
	__asm__ volatile(
		"vpxorq %%zmm8,  %%zmm8,  %%zmm8\n\t"
		"vpxorq %%zmm9,  %%zmm9,  %%zmm9\n\t"
		"vpxorq %%zmm10, %%zmm10, %%zmm10\n\t"
		"vpxorq %%zmm11, %%zmm11, %%zmm11\n\t"
		"vpxorq %%zmm12, %%zmm12, %%zmm12\n\t"
		"vpxorq %%zmm13, %%zmm13, %%zmm13\n\t"
		"vpxorq %%zmm14, %%zmm14, %%zmm14\n\t"
		"vpxorq %%zmm15, %%zmm15, %%zmm15\n\t"
		"cmp $2, %[n]\n\t"
		"jb 2f\n\t"
		".p2align 4\n\t"
		"1:\n\t"
		// k + 0
		"vmovdqa64    0(%[bp]), %%zmm0\n\t"
		"vpsrlq       $32, %%zmm0, %%zmm1\n\t"
		"vpbroadcastd 0(%[a0]), %%zmm2\n\t"
		"vpbroadcastd 0(%[a1]), %%zmm3\n\t"
		"vpbroadcastd 0(%[a2]), %%zmm4\n\t"
		"vpbroadcastd 0(%[a3]), %%zmm5\n\t"
		"vpmuldq      %%zmm0, %%zmm2, %%zmm6\n\t"
		"vpmuldq      %%zmm1, %%zmm2, %%zmm7\n\t"
		"vpmuldq      %%zmm0, %%zmm3, %%zmm16\n\t"
		"vpmuldq      %%zmm1, %%zmm3, %%zmm17\n\t"
		"vpaddq       %%zmm6,  %%zmm8,  %%zmm8\n\t"
		"vpaddq       %%zmm7,  %%zmm12, %%zmm12\n\t"
		"vpaddq       %%zmm16, %%zmm9,  %%zmm9\n\t"
		"vpaddq       %%zmm17, %%zmm13, %%zmm13\n\t"
		"vpmuldq      %%zmm0, %%zmm4, %%zmm6\n\t"
		"vpmuldq      %%zmm1, %%zmm4, %%zmm7\n\t"
		"vpmuldq      %%zmm0, %%zmm5, %%zmm16\n\t"
		"vpmuldq      %%zmm1, %%zmm5, %%zmm17\n\t"
		"vpaddq       %%zmm6,  %%zmm10, %%zmm10\n\t"
		"vpaddq       %%zmm7,  %%zmm14, %%zmm14\n\t"
		"vpaddq       %%zmm16, %%zmm11, %%zmm11\n\t"
		"vpaddq       %%zmm17, %%zmm15, %%zmm15\n\t"
		// k + 1
		"vmovdqa64    64(%[bp]), %%zmm0\n\t"
		"vpsrlq       $32, %%zmm0, %%zmm1\n\t"
		"vpbroadcastd 4(%[a0]), %%zmm2\n\t"
		"vpbroadcastd 4(%[a1]), %%zmm3\n\t"
		"vpbroadcastd 4(%[a2]), %%zmm4\n\t"
		"vpbroadcastd 4(%[a3]), %%zmm5\n\t"
		"vpmuldq      %%zmm0, %%zmm2, %%zmm6\n\t"
		"vpmuldq      %%zmm1, %%zmm2, %%zmm7\n\t"
		"vpmuldq      %%zmm0, %%zmm3, %%zmm16\n\t"
		"vpmuldq      %%zmm1, %%zmm3, %%zmm17\n\t"
		"vpaddq       %%zmm6,  %%zmm8,  %%zmm8\n\t"
		"vpaddq       %%zmm7,  %%zmm12, %%zmm12\n\t"
		"vpaddq       %%zmm16, %%zmm9,  %%zmm9\n\t"
		"vpaddq       %%zmm17, %%zmm13, %%zmm13\n\t"
		"vpmuldq      %%zmm0, %%zmm4, %%zmm6\n\t"
		"vpmuldq      %%zmm1, %%zmm4, %%zmm7\n\t"
		"vpmuldq      %%zmm0, %%zmm5, %%zmm16\n\t"
		"vpmuldq      %%zmm1, %%zmm5, %%zmm17\n\t"
		"vpaddq       %%zmm6,  %%zmm10, %%zmm10\n\t"
		"vpaddq       %%zmm7,  %%zmm14, %%zmm14\n\t"
		"vpaddq       %%zmm16, %%zmm11, %%zmm11\n\t"
		"vpaddq       %%zmm17, %%zmm15, %%zmm15\n\t"
		"add $128, %[bp]\n\t"
		"add $8, %[a0]\n\t"
		"add $8, %[a1]\n\t"
		"add $8, %[a2]\n\t"
		"add $8, %[a3]\n\t"
		"sub $2, %[n]\n\t"
		"cmp $2, %[n]\n\t"
		"jae 1b\n\t"
		"2:\n\t"
		"test %[n], %[n]\n\t"
		"jz 3f\n\t"
		"vmovdqa64    0(%[bp]), %%zmm0\n\t"
		"vpsrlq       $32, %%zmm0, %%zmm1\n\t"
		"vpbroadcastd 0(%[a0]), %%zmm2\n\t"
		"vpbroadcastd 0(%[a1]), %%zmm3\n\t"
		"vpbroadcastd 0(%[a2]), %%zmm4\n\t"
		"vpbroadcastd 0(%[a3]), %%zmm5\n\t"
		"vpmuldq      %%zmm0, %%zmm2, %%zmm6\n\t"
		"vpmuldq      %%zmm1, %%zmm2, %%zmm7\n\t"
		"vpmuldq      %%zmm0, %%zmm3, %%zmm16\n\t"
		"vpmuldq      %%zmm1, %%zmm3, %%zmm17\n\t"
		"vpaddq       %%zmm6,  %%zmm8,  %%zmm8\n\t"
		"vpaddq       %%zmm7,  %%zmm12, %%zmm12\n\t"
		"vpaddq       %%zmm16, %%zmm9,  %%zmm9\n\t"
		"vpaddq       %%zmm17, %%zmm13, %%zmm13\n\t"
		"vpmuldq      %%zmm0, %%zmm4, %%zmm6\n\t"
		"vpmuldq      %%zmm1, %%zmm4, %%zmm7\n\t"
		"vpmuldq      %%zmm0, %%zmm5, %%zmm16\n\t"
		"vpmuldq      %%zmm1, %%zmm5, %%zmm17\n\t"
		"vpaddq       %%zmm6,  %%zmm10, %%zmm10\n\t"
		"vpaddq       %%zmm7,  %%zmm14, %%zmm14\n\t"
		"vpaddq       %%zmm16, %%zmm11, %%zmm11\n\t"
		"vpaddq       %%zmm17, %%zmm15, %%zmm15\n\t"
		"3:\n\t"
		"vmovdqa64 %%zmm8,    0(%[ae])\n\t"
		"vmovdqa64 %%zmm9,   64(%[ae])\n\t"
		"vmovdqa64 %%zmm10, 128(%[ae])\n\t"
		"vmovdqa64 %%zmm11, 192(%[ae])\n\t"
		"vmovdqa64 %%zmm12,   0(%[ao])\n\t"
		"vmovdqa64 %%zmm13,  64(%[ao])\n\t"
		"vmovdqa64 %%zmm14, 128(%[ao])\n\t"
		"vmovdqa64 %%zmm15, 192(%[ao])\n\t"
		: [a0]"+r"(a0), [a1]"+r"(a1), [a2]"+r"(a2), [a3]"+r"(a3),
		  [bp]"+r"(bPanel), [n]"+r"(kLen)
		: [ae]"r"(accEven), [ao]"r"(accOdd)
		: "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7",
		  "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15",
		  "zmm16", "zmm17", "cc", "memory"
	);
}

UMAT_AVX512_ATTR
inline void umat_panel_dot_1x16_avx512_hw(
	const int32_t* a0, const int32_t* bPanel, size_t kLen,
	int64_t accEven[8], int64_t accOdd[8]) noexcept
{
	__asm__ volatile(
		"vpxorq %%zmm8,  %%zmm8,  %%zmm8\n\t"
		"vpxorq %%zmm12, %%zmm12, %%zmm12\n\t"
		"cmp $2, %[n]\n\t"
		"jb 2f\n\t"
		".p2align 4\n\t"
		"1:\n\t"
		"vmovdqa64    0(%[bp]), %%zmm0\n\t"
		"vpsrlq       $32, %%zmm0, %%zmm1\n\t"
		"vpbroadcastd 0(%[a0]), %%zmm2\n\t"
		"vpmuldq      %%zmm0, %%zmm2, %%zmm6\n\t"
		"vpmuldq      %%zmm1, %%zmm2, %%zmm7\n\t"
		"vpaddq       %%zmm6, %%zmm8,  %%zmm8\n\t"
		"vpaddq       %%zmm7, %%zmm12, %%zmm12\n\t"
		"vmovdqa64    64(%[bp]), %%zmm0\n\t"
		"vpsrlq       $32, %%zmm0, %%zmm1\n\t"
		"vpbroadcastd 4(%[a0]), %%zmm2\n\t"
		"vpmuldq      %%zmm0, %%zmm2, %%zmm6\n\t"
		"vpmuldq      %%zmm1, %%zmm2, %%zmm7\n\t"
		"vpaddq       %%zmm6, %%zmm8,  %%zmm8\n\t"
		"vpaddq       %%zmm7, %%zmm12, %%zmm12\n\t"
		"add $128, %[bp]\n\t"
		"add $8, %[a0]\n\t"
		"sub $2, %[n]\n\t"
		"cmp $2, %[n]\n\t"
		"jae 1b\n\t"
		"2:\n\t"
		"test %[n], %[n]\n\t"
		"jz 3f\n\t"
		"vmovdqa64    0(%[bp]), %%zmm0\n\t"
		"vpsrlq       $32, %%zmm0, %%zmm1\n\t"
		"vpbroadcastd 0(%[a0]), %%zmm2\n\t"
		"vpmuldq      %%zmm0, %%zmm2, %%zmm6\n\t"
		"vpmuldq      %%zmm1, %%zmm2, %%zmm7\n\t"
		"vpaddq       %%zmm6, %%zmm8,  %%zmm8\n\t"
		"vpaddq       %%zmm7, %%zmm12, %%zmm12\n\t"
		"3:\n\t"
		"vmovdqa64 %%zmm8,  0(%[ae])\n\t"
		"vmovdqa64 %%zmm12, 0(%[ao])\n\t"
		: [a0]"+r"(a0), [bp]"+r"(bPanel), [n]"+r"(kLen)
		: [ae]"r"(accEven), [ao]"r"(accOdd)
		: "zmm0", "zmm1", "zmm2", "zmm6", "zmm7", "zmm8", "zmm12", "cc", "memory"
	);
}
#endif  // UMAT_HAS_AVX512

#if UMAT_HAS_AVX2
// 4 rows x 8 cols exact int64 dot-product panel kernel (AVX2 inline asm).
// Precondition: kLen <= 512, bPanel is 32-byte aligned with stride 8 int32_t per k,
// accEven/accOdd are 32-byte aligned.
// Lane mapping: accEven[r][m] = col (2*m), accOdd[r][m] = col (2*m + 1).
UMAT_AVX2_ATTR
inline void umat_panel_dot_4x8_avx2_hw(
	const int32_t* a0, const int32_t* a1, const int32_t* a2, const int32_t* a3,
	const int32_t* bPanel, size_t kLen,
	int64_t accEven[4][4], int64_t accOdd[4][4]) noexcept
{
	__asm__ volatile(
		"vpxor %%ymm8,  %%ymm8,  %%ymm8\n\t"
		"vpxor %%ymm9,  %%ymm9,  %%ymm9\n\t"
		"vpxor %%ymm10, %%ymm10, %%ymm10\n\t"
		"vpxor %%ymm11, %%ymm11, %%ymm11\n\t"
		"vpxor %%ymm12, %%ymm12, %%ymm12\n\t"
		"vpxor %%ymm13, %%ymm13, %%ymm13\n\t"
		"vpxor %%ymm14, %%ymm14, %%ymm14\n\t"
		"vpxor %%ymm15, %%ymm15, %%ymm15\n\t"
		"test %[n], %[n]\n\t"
		"jz 2f\n\t"
		".p2align 4\n\t"
		"1:\n\t"
		"vmovdqa      0(%[bp]), %%ymm0\n\t"
		"vpsrlq       $32, %%ymm0, %%ymm1\n\t"
		"vpbroadcastd 0(%[a0]), %%ymm2\n\t"
		"vpbroadcastd 0(%[a1]), %%ymm3\n\t"
		"vpbroadcastd 0(%[a2]), %%ymm4\n\t"
		"vpbroadcastd 0(%[a3]), %%ymm5\n\t"
		"vpmuldq      %%ymm0, %%ymm2, %%ymm6\n\t"
		"vpmuldq      %%ymm1, %%ymm2, %%ymm7\n\t"
		"vpaddq       %%ymm6, %%ymm8,  %%ymm8\n\t"
		"vpaddq       %%ymm7, %%ymm12, %%ymm12\n\t"
		"vpmuldq      %%ymm0, %%ymm3, %%ymm6\n\t"
		"vpmuldq      %%ymm1, %%ymm3, %%ymm7\n\t"
		"vpaddq       %%ymm6, %%ymm9,  %%ymm9\n\t"
		"vpaddq       %%ymm7, %%ymm13, %%ymm13\n\t"
		"vpmuldq      %%ymm0, %%ymm4, %%ymm6\n\t"
		"vpmuldq      %%ymm1, %%ymm4, %%ymm7\n\t"
		"vpaddq       %%ymm6, %%ymm10, %%ymm10\n\t"
		"vpaddq       %%ymm7, %%ymm14, %%ymm14\n\t"
		"vpmuldq      %%ymm0, %%ymm5, %%ymm6\n\t"
		"vpmuldq      %%ymm1, %%ymm5, %%ymm7\n\t"
		"vpaddq       %%ymm6, %%ymm11, %%ymm11\n\t"
		"vpaddq       %%ymm7, %%ymm15, %%ymm15\n\t"
		"add $32, %[bp]\n\t"
		"add $4, %[a0]\n\t"
		"add $4, %[a1]\n\t"
		"add $4, %[a2]\n\t"
		"add $4, %[a3]\n\t"
		"dec %[n]\n\t"
		"jnz 1b\n\t"
		"2:\n\t"
		"vmovdqa %%ymm8,   0(%[ae])\n\t"
		"vmovdqa %%ymm9,  32(%[ae])\n\t"
		"vmovdqa %%ymm10, 64(%[ae])\n\t"
		"vmovdqa %%ymm11, 96(%[ae])\n\t"
		"vmovdqa %%ymm12,  0(%[ao])\n\t"
		"vmovdqa %%ymm13, 32(%[ao])\n\t"
		"vmovdqa %%ymm14, 64(%[ao])\n\t"
		"vmovdqa %%ymm15, 96(%[ao])\n\t"
		: [a0]"+r"(a0), [a1]"+r"(a1), [a2]"+r"(a2), [a3]"+r"(a3),
		  [bp]"+r"(bPanel), [n]"+r"(kLen)
		: [ae]"r"(accEven), [ao]"r"(accOdd)
		: "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7",
		  "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15",
		  "cc", "memory"
	);
}

UMAT_AVX2_ATTR
inline void umat_panel_dot_1x8_avx2_hw(
	const int32_t* a0, const int32_t* bPanel, size_t kLen,
	int64_t accEven[4], int64_t accOdd[4]) noexcept
{
	__asm__ volatile(
		"vpxor %%ymm8,  %%ymm8,  %%ymm8\n\t"
		"vpxor %%ymm12, %%ymm12, %%ymm12\n\t"
		"test %[n], %[n]\n\t"
		"jz 2f\n\t"
		".p2align 4\n\t"
		"1:\n\t"
		"vmovdqa      0(%[bp]), %%ymm0\n\t"
		"vpsrlq       $32, %%ymm0, %%ymm1\n\t"
		"vpbroadcastd 0(%[a0]), %%ymm2\n\t"
		"vpmuldq      %%ymm0, %%ymm2, %%ymm6\n\t"
		"vpmuldq      %%ymm1, %%ymm2, %%ymm7\n\t"
		"vpaddq       %%ymm6, %%ymm8,  %%ymm8\n\t"
		"vpaddq       %%ymm7, %%ymm12, %%ymm12\n\t"
		"add $32, %[bp]\n\t"
		"add $4, %[a0]\n\t"
		"dec %[n]\n\t"
		"jnz 1b\n\t"
		"2:\n\t"
		"vmovdqa %%ymm8,  0(%[ae])\n\t"
		"vmovdqa %%ymm12, 0(%[ao])\n\t"
		: [a0]"+r"(a0), [bp]"+r"(bPanel), [n]"+r"(kLen)
		: [ae]"r"(accEven), [ao]"r"(accOdd)
		: "ymm0", "ymm1", "ymm2", "ymm6", "ymm7", "ymm8", "ymm12", "cc", "memory"
	);
}
#endif  // UMAT_HAS_AVX2

#if UMAT_HAS_AVX
// 4 rows x 4 cols exact int64 dot-product panel kernel (AVX 1.0 VEX 128-bit inline asm).
// Precondition: kLen <= 512, bPanel is 16-byte aligned with stride 4 int32_t per k,
// accEven/accOdd are 16-byte aligned.
// Lane mapping: accEven[r][m] = col (2*m), accOdd[r][m] = col (2*m + 1) for m in {0, 1}.
UMAT_AVX_ATTR
inline void umat_panel_dot_4x4_avx_hw(
	const int32_t* a0, const int32_t* a1, const int32_t* a2, const int32_t* a3,
	const int32_t* bPanel, size_t kLen,
	int64_t accEven[4][2], int64_t accOdd[4][2]) noexcept
{
	__asm__ volatile(
		"vpxor %%xmm8,  %%xmm8,  %%xmm8\n\t"
		"vpxor %%xmm9,  %%xmm9,  %%xmm9\n\t"
		"vpxor %%xmm10, %%xmm10, %%xmm10\n\t"
		"vpxor %%xmm11, %%xmm11, %%xmm11\n\t"
		"vpxor %%xmm12, %%xmm12, %%xmm12\n\t"
		"vpxor %%xmm13, %%xmm13, %%xmm13\n\t"
		"vpxor %%xmm14, %%xmm14, %%xmm14\n\t"
		"vpxor %%xmm15, %%xmm15, %%xmm15\n\t"
		"test %[n], %[n]\n\t"
		"jz 2f\n\t"
		".p2align 4\n\t"
		"1:\n\t"
		"vmovdqa 0(%[bp]), %%xmm0\n\t"
		"vpsrlq  $32, %%xmm0, %%xmm1\n\t"
		"vmovd   0(%[a0]), %%xmm2\n\t"
		"vpshufd $0, %%xmm2, %%xmm2\n\t"
		"vmovd   0(%[a1]), %%xmm3\n\t"
		"vpshufd $0, %%xmm3, %%xmm3\n\t"
		"vmovd   0(%[a2]), %%xmm4\n\t"
		"vpshufd $0, %%xmm4, %%xmm4\n\t"
		"vmovd   0(%[a3]), %%xmm5\n\t"
		"vpshufd $0, %%xmm5, %%xmm5\n\t"
		"vpmuldq %%xmm0, %%xmm2, %%xmm6\n\t"
		"vpmuldq %%xmm1, %%xmm2, %%xmm7\n\t"
		"vpaddq  %%xmm6, %%xmm8,  %%xmm8\n\t"
		"vpaddq  %%xmm7, %%xmm12, %%xmm12\n\t"
		"vpmuldq %%xmm0, %%xmm3, %%xmm6\n\t"
		"vpmuldq %%xmm1, %%xmm3, %%xmm7\n\t"
		"vpaddq  %%xmm6, %%xmm9,  %%xmm9\n\t"
		"vpaddq  %%xmm7, %%xmm13, %%xmm13\n\t"
		"vpmuldq %%xmm0, %%xmm4, %%xmm6\n\t"
		"vpmuldq %%xmm1, %%xmm4, %%xmm7\n\t"
		"vpaddq  %%xmm6, %%xmm10, %%xmm10\n\t"
		"vpaddq  %%xmm7, %%xmm14, %%xmm14\n\t"
		"vpmuldq %%xmm0, %%xmm5, %%xmm6\n\t"
		"vpmuldq %%xmm1, %%xmm5, %%xmm7\n\t"
		"vpaddq  %%xmm6, %%xmm11, %%xmm11\n\t"
		"vpaddq  %%xmm7, %%xmm15, %%xmm15\n\t"
		"add $16, %[bp]\n\t"
		"add $4, %[a0]\n\t"
		"add $4, %[a1]\n\t"
		"add $4, %[a2]\n\t"
		"add $4, %[a3]\n\t"
		"dec %[n]\n\t"
		"jnz 1b\n\t"
		"2:\n\t"
		"vmovdqa %%xmm8,   0(%[ae])\n\t"
		"vmovdqa %%xmm9,  16(%[ae])\n\t"
		"vmovdqa %%xmm10, 32(%[ae])\n\t"
		"vmovdqa %%xmm11, 48(%[ae])\n\t"
		"vmovdqa %%xmm12,  0(%[ao])\n\t"
		"vmovdqa %%xmm13, 16(%[ao])\n\t"
		"vmovdqa %%xmm14, 32(%[ao])\n\t"
		"vmovdqa %%xmm15, 48(%[ao])\n\t"
		: [a0]"+r"(a0), [a1]"+r"(a1), [a2]"+r"(a2), [a3]"+r"(a3),
		  [bp]"+r"(bPanel), [n]"+r"(kLen)
		: [ae]"r"(accEven), [ao]"r"(accOdd)
		: "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
		  "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15",
		  "cc", "memory"
	);
}

UMAT_AVX_ATTR
inline void umat_panel_dot_1x4_avx_hw(
	const int32_t* a0, const int32_t* bPanel, size_t kLen,
	int64_t accEven[2], int64_t accOdd[2]) noexcept
{
	__asm__ volatile(
		"vpxor %%xmm8,  %%xmm8,  %%xmm8\n\t"
		"vpxor %%xmm12, %%xmm12, %%xmm12\n\t"
		"test %[n], %[n]\n\t"
		"jz 2f\n\t"
		".p2align 4\n\t"
		"1:\n\t"
		"vmovdqa 0(%[bp]), %%xmm0\n\t"
		"vpsrlq  $32, %%xmm0, %%xmm1\n\t"
		"vmovd   0(%[a0]), %%xmm2\n\t"
		"vpshufd $0, %%xmm2, %%xmm2\n\t"
		"vpmuldq %%xmm0, %%xmm2, %%xmm6\n\t"
		"vpmuldq %%xmm1, %%xmm2, %%xmm7\n\t"
		"vpaddq  %%xmm6, %%xmm8,  %%xmm8\n\t"
		"vpaddq  %%xmm7, %%xmm12, %%xmm12\n\t"
		"add $16, %[bp]\n\t"
		"add $4, %[a0]\n\t"
		"dec %[n]\n\t"
		"jnz 1b\n\t"
		"2:\n\t"
		"vmovdqa %%xmm8,  0(%[ae])\n\t"
		"vmovdqa %%xmm12, 0(%[ao])\n\t"
		: [a0]"+r"(a0), [bp]"+r"(bPanel), [n]"+r"(kLen)
		: [ae]"r"(accEven), [ao]"r"(accOdd)
		: "xmm0", "xmm1", "xmm2", "xmm6", "xmm7", "xmm8", "xmm12", "cc", "memory"
	);
}
#endif  // UMAT_HAS_AVX

#if UMAT_HAS_SSE42
// 4 rows x 4 cols exact int64 dot-product panel kernel (SSE4.1/SSE4.2 128-bit inline asm).
UMAT_SSE42_ATTR
inline void umat_panel_dot_4x4_sse42_hw(
	const int32_t* a0, const int32_t* a1, const int32_t* a2, const int32_t* a3,
	const int32_t* bPanel, size_t kLen,
	int64_t accEven[4][2], int64_t accOdd[4][2]) noexcept
{
	__asm__ volatile(
		"pxor %%xmm8,  %%xmm8\n\t"
		"pxor %%xmm9,  %%xmm9\n\t"
		"pxor %%xmm10, %%xmm10\n\t"
		"pxor %%xmm11, %%xmm11\n\t"
		"pxor %%xmm12, %%xmm12\n\t"
		"pxor %%xmm13, %%xmm13\n\t"
		"pxor %%xmm14, %%xmm14\n\t"
		"pxor %%xmm15, %%xmm15\n\t"
		"test %[n], %[n]\n\t"
		"jz 2f\n\t"
		".p2align 4\n\t"
		"1:\n\t"
		"movdqa 0(%[bp]), %%xmm0\n\t"
		"movdqa %%xmm0, %%xmm1\n\t"
		"psrlq  $32, %%xmm1\n\t"
		"movd   0(%[a0]), %%xmm2\n\t"
		"pshufd $0, %%xmm2, %%xmm2\n\t"
		"movd   0(%[a1]), %%xmm3\n\t"
		"pshufd $0, %%xmm3, %%xmm3\n\t"
		"movd   0(%[a2]), %%xmm4\n\t"
		"pshufd $0, %%xmm4, %%xmm4\n\t"
		"movd   0(%[a3]), %%xmm5\n\t"
		"pshufd $0, %%xmm5, %%xmm5\n\t"
		"movdqa %%xmm2, %%xmm6\n\t"
		"pmuldq %%xmm0, %%xmm6\n\t"
		"paddq  %%xmm6, %%xmm8\n\t"
		"pmuldq %%xmm1, %%xmm2\n\t"
		"paddq  %%xmm2, %%xmm12\n\t"
		"movdqa %%xmm3, %%xmm6\n\t"
		"pmuldq %%xmm0, %%xmm6\n\t"
		"paddq  %%xmm6, %%xmm9\n\t"
		"pmuldq %%xmm1, %%xmm3\n\t"
		"paddq  %%xmm3, %%xmm13\n\t"
		"movdqa %%xmm4, %%xmm6\n\t"
		"pmuldq %%xmm0, %%xmm6\n\t"
		"paddq  %%xmm6, %%xmm10\n\t"
		"pmuldq %%xmm1, %%xmm4\n\t"
		"paddq  %%xmm4, %%xmm14\n\t"
		"movdqa %%xmm5, %%xmm6\n\t"
		"pmuldq %%xmm0, %%xmm6\n\t"
		"paddq  %%xmm6, %%xmm11\n\t"
		"pmuldq %%xmm1, %%xmm5\n\t"
		"paddq  %%xmm5, %%xmm15\n\t"
		"add $16, %[bp]\n\t"
		"add $4, %[a0]\n\t"
		"add $4, %[a1]\n\t"
		"add $4, %[a2]\n\t"
		"add $4, %[a3]\n\t"
		"dec %[n]\n\t"
		"jnz 1b\n\t"
		"2:\n\t"
		"movdqa %%xmm8,   0(%[ae])\n\t"
		"movdqa %%xmm9,  16(%[ae])\n\t"
		"movdqa %%xmm10, 32(%[ae])\n\t"
		"movdqa %%xmm11, 48(%[ae])\n\t"
		"movdqa %%xmm12,  0(%[ao])\n\t"
		"movdqa %%xmm13, 16(%[ao])\n\t"
		"movdqa %%xmm14, 32(%[ao])\n\t"
		"movdqa %%xmm15, 48(%[ao])\n\t"
		: [a0]"+r"(a0), [a1]"+r"(a1), [a2]"+r"(a2), [a3]"+r"(a3),
		  [bp]"+r"(bPanel), [n]"+r"(kLen)
		: [ae]"r"(accEven), [ao]"r"(accOdd)
		: "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
		  "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15",
		  "cc", "memory"
	);
}

UMAT_SSE42_ATTR
inline void umat_panel_dot_1x4_sse42_hw(
	const int32_t* a0, const int32_t* bPanel, size_t kLen,
	int64_t accEven[2], int64_t accOdd[2]) noexcept
{
	__asm__ volatile(
		"pxor %%xmm8,  %%xmm8\n\t"
		"pxor %%xmm12, %%xmm12\n\t"
		"test %[n], %[n]\n\t"
		"jz 2f\n\t"
		".p2align 4\n\t"
		"1:\n\t"
		"movdqa 0(%[bp]), %%xmm0\n\t"
		"movdqa %%xmm0, %%xmm1\n\t"
		"psrlq  $32, %%xmm1\n\t"
		"movd   0(%[a0]), %%xmm2\n\t"
		"pshufd $0, %%xmm2, %%xmm2\n\t"
		"movdqa %%xmm2, %%xmm6\n\t"
		"pmuldq %%xmm0, %%xmm6\n\t"
		"paddq  %%xmm6, %%xmm8\n\t"
		"pmuldq %%xmm1, %%xmm2\n\t"
		"paddq  %%xmm2, %%xmm12\n\t"
		"add $16, %[bp]\n\t"
		"add $4, %[a0]\n\t"
		"dec %[n]\n\t"
		"jnz 1b\n\t"
		"2:\n\t"
		"movdqa %%xmm8,  0(%[ae])\n\t"
		"movdqa %%xmm12, 0(%[ao])\n\t"
		: [a0]"+r"(a0), [bp]"+r"(bPanel), [n]"+r"(kLen)
		: [ae]"r"(accEven), [ao]"r"(accOdd)
		: "xmm0", "xmm1", "xmm2", "xmm6", "xmm8", "xmm12", "cc", "memory"
	);
}
#endif  // UMAT_HAS_SSE42


inline size_t checked_product(size_t r, size_t c)
{
	if (r != 0 && c > SIZE_MAX / r)
		throw std::length_error("UMatrix: rows * cols overflows size_t");
	return r * c;
}

inline void add_u128(uint64_t& hi, uint64_t& lo, uint64_t val) noexcept
{
	const uint64_t nextLo = lo + val;
	if (nextLo < lo) ++hi;
	lo = nextLo;
}

// Converts a signed split-128-bit tick-product accumulation into UDecimal<6, 4>.
// Exact for all post-cancellation net magnitudes < 10^20 tick-products
// (|net| <= 999,999,999,999.99999999); larger net magnitudes saturate silently to +/-max.
inline UDecimal<6, 4> u128_signed_to_wide64(
	uint64_t posHi, uint64_t posLo, uint64_t negHi, uint64_t negLo) noexcept
{
	bool neg = false;
	uint64_t hi = 0, lo = 0;
	if (posHi > negHi || (posHi == negHi && posLo >= negLo))
	{
		hi = posHi - negHi;
		lo = posLo - negLo;
		if (posLo < negLo) --hi;
	}
	else
	{
		neg = true;
		hi = negHi - posHi;
		lo = negLo - posLo;
		if (negLo < posLo) --hi;
	}
	UDecimal<6, 4> out;
	if (hi == 0 && lo == 0) return out;
	if (hi == 0)
	{
		uint8_t limbs[10]{};
		for (int p = 0; p < 10; ++p)
		{
			limbs[p] = static_cast<uint8_t>(lo % 100ULL);
			lo /= 100ULL;
		}
		if (lo != 0)
		{
			for (size_t i = 0; i < 6; ++i) out.setLeftPair(i, 99);
			for (size_t i = 0; i < 4; ++i) out.setRightPair(i, 99);
			out.setSignRaw(neg);
			return out;
		}
		for (size_t i = 0; i < 4; ++i) out.setRightPair(3 - i, limbs[i]);
		for (size_t i = 0; i < 6; ++i) out.setLeftPair(5 - i, limbs[4 + i]);
		out.setSignRaw(neg);
		return out;
	}
	uint8_t limbs[10]{};
	for (int p = 0; p < 10; ++p)
	{
		uint64_t rem = 0;
		uint32_t w[4] = {
			static_cast<uint32_t>(hi >> 32),
			static_cast<uint32_t>(hi & 0xFFFFFFFFULL),
			static_cast<uint32_t>(lo >> 32),
			static_cast<uint32_t>(lo & 0xFFFFFFFFULL)
		};
		for (int k = 0; k < 4; ++k)
		{
			const uint64_t cur = (rem << 32) | static_cast<uint64_t>(w[k]);
			w[k] = static_cast<uint32_t>(cur / 100ULL);
			rem = cur % 100ULL;
		}
		hi = (static_cast<uint64_t>(w[0]) << 32) | static_cast<uint64_t>(w[1]);
		lo = (static_cast<uint64_t>(w[2]) << 32) | static_cast<uint64_t>(w[3]);
		limbs[p] = static_cast<uint8_t>(rem);
	}
	if (hi != 0 || lo != 0)
	{
		for (size_t i = 0; i < 6; ++i) out.setLeftPair(i, 99);
		for (size_t i = 0; i < 4; ++i) out.setRightPair(i, 99);
		out.setSignRaw(neg);
		return out;
	}
	for (size_t i = 0; i < 4; ++i) out.setRightPair(3 - i, limbs[i]);
	for (size_t i = 0; i < 6; ++i) out.setLeftPair(5 - i, limbs[4 + i]);
	out.setSignRaw(neg);
	return out;
}

inline UDecimal<2, 2> udec2_from_tick32_scalar(int32_t t) noexcept
{
	if (t > umat_detail::UMAT_UDEC2_MAX_TICK) t = umat_detail::UMAT_UDEC2_MAX_TICK;
	if (t < umat_detail::UMAT_UDEC2_MIN_TICK) t = umat_detail::UMAT_UDEC2_MIN_TICK;
	const bool neg = (t < 0);
	uint32_t mag = static_cast<uint32_t>(neg ? -t : t);
	const uint8_t r1 = static_cast<uint8_t>(mag % 100u); mag /= 100u;
	const uint8_t r0 = static_cast<uint8_t>(mag % 100u); mag /= 100u;
	const uint8_t l1 = static_cast<uint8_t>(mag % 100u); mag /= 100u;
	const uint8_t l0 = static_cast<uint8_t>(mag);
	UDecimal<2, 2> v;
	v.setLeftPair(0, l0);
	v.setLeftPair(1, l1);
	v.setRightPair(0, r0);
	v.setRightPair(1, r1);
	v.setSignRaw(neg);
	return v;
}

inline void pack_tick_panels(
	const int32_t* src, size_t K, size_t N, size_t srcStride, size_t PW,
	AlignedInt32Buf& dst)
{
	const size_t nPanels = (N + PW - 1) / PW;
	const size_t bPanelStride = checked_product(K, PW);
	const size_t bSize = checked_product(nPanels, bPanelStride);
	AlignedInt32Buf out(bSize);
	for (size_t k = 0; k < K; ++k)
	{
		const int32_t* srcRow = src + k * srcStride;
		for (size_t p = 0; p < nPanels; ++p)
		{
			const size_t j0 = p * PW;
			const size_t valid = (N - j0 < PW) ? (N - j0) : PW;
			int32_t* panelDst = out.data() + p * bPanelStride + k * PW;
			UMemory::copyBytes(panelDst, srcRow + j0, valid * sizeof(int32_t));
			if (valid < PW)
				UMemory::zeroBytes(panelDst + valid, (PW - valid) * sizeof(int32_t));
		}
	}
	dst = u_move(out);
}

inline void umat_tick32_matmul_wide_dispatch(
	const int32_t* aPtr, size_t aStride,
	const int32_t* bPtr, size_t bStride,
	const int32_t* prepackedBPanels, size_t prepackedPW,
	UDecimal<6, 4>* outData,
	size_t M, size_t K, size_t N)
{
	if (M == 0 || N == 0) return;
	if (K == 0)
	{
		const UDecimal<6, 4> zero{};
		UAlgorithm::fill(outData, outData + checked_product(M, N), zero);
		return;
	}

#if !defined(__CUDA_ARCH__)
	const UDecBackend eff = udec_effective_backend();
#else
	const int eff = 0;
#endif
	constexpr size_t kFold = 512;  // 512 * (99,999,999)^2 = 5.12e18 < INT64_MAX (9.22e18)

#if UMAT_HAS_AVX512
	if (eff == UDecBackend::Avx512)
	{
		constexpr size_t PW = 16;
		const size_t nPanels = (N + PW - 1) / PW;
		const size_t bPanelStride = checked_product(K, PW);
		AlignedInt32Buf fallbackPanels;
		const int32_t* bpBase = prepackedBPanels;
		if (bpBase == nullptr || prepackedPW != PW)
		{
			pack_tick_panels(bPtr, K, N, bStride, PW, fallbackPanels);
			bpBase = fallbackPanels.data();
		}

		alignas(64) int64_t accEven4[4][8];
		alignas(64) int64_t accOdd4[4][8];
		alignas(64) int64_t accEven1[8];
		alignas(64) int64_t accOdd1[8];
		uint64_t posHi[4][PW], posLo[4][PW], negHi[4][PW], negLo[4][PW];

		for (size_t p = 0; p < nPanels; ++p)
		{
			const size_t j0 = p * PW;
			const size_t validC = (N - j0 < PW) ? (N - j0) : PW;
			const int32_t* bpPanel = bpBase + p * bPanelStride;
			size_t i = 0;
			for (; i + 4 <= M; i += 4)
			{
				UMemory::zeroBytes(posHi, sizeof(posHi));
				UMemory::zeroBytes(posLo, sizeof(posLo));
				UMemory::zeroBytes(negHi, sizeof(negHi));
				UMemory::zeroBytes(negLo, sizeof(negLo));
				for (size_t k0 = 0; k0 < K; k0 += kFold)
				{
					const size_t kLen = (K - k0 < kFold) ? (K - k0) : kFold;
					umat_panel_dot_4x16_avx512_hw(
						aPtr + (i + 0) * aStride + k0,
						aPtr + (i + 1) * aStride + k0,
						aPtr + (i + 2) * aStride + k0,
						aPtr + (i + 3) * aStride + k0,
						bpPanel + k0 * PW, kLen,
						accEven4, accOdd4);
					for (size_t r = 0; r < 4; ++r)
					{
						for (size_t m = 0; m < 8; ++m)
						{
							const size_t cEven = 2 * m;
							const int64_t se = accEven4[r][m];
							if (se > 0) add_u128(posHi[r][cEven], posLo[r][cEven], static_cast<uint64_t>(se));
							else if (se < 0) add_u128(negHi[r][cEven], negLo[r][cEven], 0ULL - static_cast<uint64_t>(se));
							const size_t cOdd = cEven + 1;
							const int64_t so = accOdd4[r][m];
							if (so > 0) add_u128(posHi[r][cOdd], posLo[r][cOdd], static_cast<uint64_t>(so));
							else if (so < 0) add_u128(negHi[r][cOdd], negLo[r][cOdd], 0ULL - static_cast<uint64_t>(so));
						}
					}
				}
				for (size_t r = 0; r < 4; ++r)
				{
					UDecimal<6, 4>* dstRow = outData + (i + r) * N + j0;
					for (size_t c = 0; c < validC; ++c)
						dstRow[c] = u128_signed_to_wide64(posHi[r][c], posLo[r][c], negHi[r][c], negLo[r][c]);
				}
			}
			for (; i < M; ++i)
			{
				uint64_t pHi[PW]{}, pLo[PW]{}, nHi[PW]{}, nLo[PW]{};
				for (size_t k0 = 0; k0 < K; k0 += kFold)
				{
					const size_t kLen = (K - k0 < kFold) ? (K - k0) : kFold;
					umat_panel_dot_1x16_avx512_hw(
						aPtr + i * aStride + k0, bpPanel + k0 * PW, kLen, accEven1, accOdd1);
					for (size_t m = 0; m < 8; ++m)
					{
						const size_t cEven = 2 * m;
						const int64_t se = accEven1[m];
						if (se > 0) add_u128(pHi[cEven], pLo[cEven], static_cast<uint64_t>(se));
						else if (se < 0) add_u128(nHi[cEven], nLo[cEven], 0ULL - static_cast<uint64_t>(se));
						const size_t cOdd = cEven + 1;
						const int64_t so = accOdd1[m];
						if (so > 0) add_u128(pHi[cOdd], pLo[cOdd], static_cast<uint64_t>(so));
						else if (so < 0) add_u128(nHi[cOdd], nLo[cOdd], 0ULL - static_cast<uint64_t>(so));
					}
				}
				UDecimal<6, 4>* dstRow = outData + i * N + j0;
				for (size_t c = 0; c < validC; ++c)
					dstRow[c] = u128_signed_to_wide64(pHi[c], pLo[c], nHi[c], nLo[c]);
			}
		}
		return;
	}
#endif  // UMAT_HAS_AVX512

#if UMAT_HAS_AVX2
	if (eff == UDecBackend::Avx2)
	{
		constexpr size_t PW = 8;
		const size_t nPanels = (N + PW - 1) / PW;
		const size_t bPanelStride = checked_product(K, PW);
		AlignedInt32Buf fallbackPanels;
		const int32_t* bpBase = prepackedBPanels;
		if (bpBase == nullptr || prepackedPW != PW)
		{
			pack_tick_panels(bPtr, K, N, bStride, PW, fallbackPanels);
			bpBase = fallbackPanels.data();
		}

		alignas(32) int64_t accEven4[4][4];
		alignas(32) int64_t accOdd4[4][4];
		alignas(32) int64_t accEven1[4];
		alignas(32) int64_t accOdd1[4];
		uint64_t posHi[4][PW], posLo[4][PW], negHi[4][PW], negLo[4][PW];

		for (size_t p = 0; p < nPanels; ++p)
		{
			const size_t j0 = p * PW;
			const size_t validC = (N - j0 < PW) ? (N - j0) : PW;
			const int32_t* bpPanel = bpBase + p * bPanelStride;
			size_t i = 0;
			for (; i + 4 <= M; i += 4)
			{
				UMemory::zeroBytes(posHi, sizeof(posHi));
				UMemory::zeroBytes(posLo, sizeof(posLo));
				UMemory::zeroBytes(negHi, sizeof(negHi));
				UMemory::zeroBytes(negLo, sizeof(negLo));
				for (size_t k0 = 0; k0 < K; k0 += kFold)
				{
					const size_t kLen = (K - k0 < kFold) ? (K - k0) : kFold;
					umat_panel_dot_4x8_avx2_hw(
						aPtr + (i + 0) * aStride + k0,
						aPtr + (i + 1) * aStride + k0,
						aPtr + (i + 2) * aStride + k0,
						aPtr + (i + 3) * aStride + k0,
						bpPanel + k0 * PW, kLen,
						accEven4, accOdd4);
					for (size_t r = 0; r < 4; ++r)
					{
						for (size_t m = 0; m < 4; ++m)
						{
							const size_t cEven = 2 * m;
							const int64_t se = accEven4[r][m];
							if (se > 0) add_u128(posHi[r][cEven], posLo[r][cEven], static_cast<uint64_t>(se));
							else if (se < 0) add_u128(negHi[r][cEven], negLo[r][cEven], 0ULL - static_cast<uint64_t>(se));
							const size_t cOdd = cEven + 1;
							const int64_t so = accOdd4[r][m];
							if (so > 0) add_u128(posHi[r][cOdd], posLo[r][cOdd], static_cast<uint64_t>(so));
							else if (so < 0) add_u128(negHi[r][cOdd], negLo[r][cOdd], 0ULL - static_cast<uint64_t>(so));
						}
					}
				}
				for (size_t r = 0; r < 4; ++r)
				{
					UDecimal<6, 4>* dstRow = outData + (i + r) * N + j0;
					for (size_t c = 0; c < validC; ++c)
						dstRow[c] = u128_signed_to_wide64(posHi[r][c], posLo[r][c], negHi[r][c], negLo[r][c]);
				}
			}
			for (; i < M; ++i)
			{
				uint64_t pHi[PW]{}, pLo[PW]{}, nHi[PW]{}, nLo[PW]{};
				for (size_t k0 = 0; k0 < K; k0 += kFold)
				{
					const size_t kLen = (K - k0 < kFold) ? (K - k0) : kFold;
					umat_panel_dot_1x8_avx2_hw(
						aPtr + i * aStride + k0, bpPanel + k0 * PW, kLen, accEven1, accOdd1);
					for (size_t m = 0; m < 4; ++m)
					{
						const size_t cEven = 2 * m;
						const int64_t se = accEven1[m];
						if (se > 0) add_u128(pHi[cEven], pLo[cEven], static_cast<uint64_t>(se));
						else if (se < 0) add_u128(nHi[cEven], nLo[cEven], 0ULL - static_cast<uint64_t>(se));
						const size_t cOdd = cEven + 1;
						const int64_t so = accOdd1[m];
						if (so > 0) add_u128(pHi[cOdd], pLo[cOdd], static_cast<uint64_t>(so));
						else if (so < 0) add_u128(nHi[cOdd], nLo[cOdd], 0ULL - static_cast<uint64_t>(so));
					}
				}
				UDecimal<6, 4>* dstRow = outData + i * N + j0;
				for (size_t c = 0; c < validC; ++c)
					dstRow[c] = u128_signed_to_wide64(pHi[c], pLo[c], nHi[c], nLo[c]);
			}
		}
		return;
	}
#endif  // UMAT_HAS_AVX2


#if UMAT_HAS_AVX || UMAT_HAS_SSE42
	if (
#if UMAT_HAS_AVX
		eff == UDecBackend::Avx ||
#endif
#if UMAT_HAS_SSE42
		eff == UDecBackend::Sse42 ||
#endif
		false)
	{
		constexpr size_t PW = 4;
		const size_t nPanels = (N + PW - 1) / PW;
		const size_t bPanelStride = checked_product(K, PW);
		AlignedInt32Buf fallbackPanels;
		const int32_t* bpBase = prepackedBPanels;
		if (bpBase == nullptr || prepackedPW != PW)
		{
			pack_tick_panels(bPtr, K, N, bStride, PW, fallbackPanels);
			bpBase = fallbackPanels.data();
		}

		const bool useAvx =
#if UMAT_HAS_AVX
			(eff == UDecBackend::Avx);
#else
			false;
#endif
		(void)useAvx;

		alignas(16) int64_t accEven4[4][2];
		alignas(16) int64_t accOdd4[4][2];
		alignas(16) int64_t accEven1[2];
		alignas(16) int64_t accOdd1[2];
		uint64_t posHi[4][PW], posLo[4][PW], negHi[4][PW], negLo[4][PW];

		for (size_t p = 0; p < nPanels; ++p)
		{
			const size_t j0 = p * PW;
			const size_t validC = (N - j0 < PW) ? (N - j0) : PW;
			const int32_t* bpPanel = bpBase + p * bPanelStride;
			size_t i = 0;
			for (; i + 4 <= M; i += 4)
			{
				UMemory::zeroBytes(posHi, sizeof(posHi));
				UMemory::zeroBytes(posLo, sizeof(posLo));
				UMemory::zeroBytes(negHi, sizeof(negHi));
				UMemory::zeroBytes(negLo, sizeof(negLo));
				for (size_t k0 = 0; k0 < K; k0 += kFold)
				{
					const size_t kLen = (K - k0 < kFold) ? (K - k0) : kFold;
#if UMAT_HAS_AVX
					if (useAvx)
						umat_panel_dot_4x4_avx_hw(
							aPtr + (i + 0) * aStride + k0,
							aPtr + (i + 1) * aStride + k0,
							aPtr + (i + 2) * aStride + k0,
							aPtr + (i + 3) * aStride + k0,
							bpPanel + k0 * PW, kLen,
							accEven4, accOdd4);
					else
#endif
					{
#if UMAT_HAS_SSE42
						umat_panel_dot_4x4_sse42_hw(
							aPtr + (i + 0) * aStride + k0,
							aPtr + (i + 1) * aStride + k0,
							aPtr + (i + 2) * aStride + k0,
							aPtr + (i + 3) * aStride + k0,
							bpPanel + k0 * PW, kLen,
							accEven4, accOdd4);
#endif
					}
					for (size_t r = 0; r < 4; ++r)
					{
						for (size_t m = 0; m < 2; ++m)
						{
							const size_t cEven = 2 * m;
							const int64_t se = accEven4[r][m];
							if (se > 0) add_u128(posHi[r][cEven], posLo[r][cEven], static_cast<uint64_t>(se));
							else if (se < 0) add_u128(negHi[r][cEven], negLo[r][cEven], 0ULL - static_cast<uint64_t>(se));
							const size_t cOdd = cEven + 1;
							const int64_t so = accOdd4[r][m];
							if (so > 0) add_u128(posHi[r][cOdd], posLo[r][cOdd], static_cast<uint64_t>(so));
							else if (so < 0) add_u128(negHi[r][cOdd], negLo[r][cOdd], 0ULL - static_cast<uint64_t>(so));
						}
					}
				}
				for (size_t r = 0; r < 4; ++r)
				{
					UDecimal<6, 4>* dstRow = outData + (i + r) * N + j0;
					for (size_t c = 0; c < validC; ++c)
						dstRow[c] = u128_signed_to_wide64(posHi[r][c], posLo[r][c], negHi[r][c], negLo[r][c]);
				}
			}
			for (; i < M; ++i)
			{
				uint64_t pHi[PW]{}, pLo[PW]{}, nHi[PW]{}, nLo[PW]{};
				for (size_t k0 = 0; k0 < K; k0 += kFold)
				{
					const size_t kLen = (K - k0 < kFold) ? (K - k0) : kFold;
#if UMAT_HAS_AVX
					if (useAvx)
						umat_panel_dot_1x4_avx_hw(aPtr + i * aStride + k0, bpPanel + k0 * PW, kLen, accEven1, accOdd1);
					else
#endif
					{
#if UMAT_HAS_SSE42
						umat_panel_dot_1x4_sse42_hw(aPtr + i * aStride + k0, bpPanel + k0 * PW, kLen, accEven1, accOdd1);
#endif
					}
					for (size_t m = 0; m < 2; ++m)
					{
						const size_t cEven = 2 * m;
						const int64_t se = accEven1[m];
						if (se > 0) add_u128(pHi[cEven], pLo[cEven], static_cast<uint64_t>(se));
						else if (se < 0) add_u128(nHi[cEven], nLo[cEven], 0ULL - static_cast<uint64_t>(se));
						const size_t cOdd = cEven + 1;
						const int64_t so = accOdd1[m];
						if (so > 0) add_u128(pHi[cOdd], pLo[cOdd], static_cast<uint64_t>(so));
						else if (so < 0) add_u128(nHi[cOdd], nLo[cOdd], 0ULL - static_cast<uint64_t>(so));
					}
				}
				UDecimal<6, 4>* dstRow = outData + i * N + j0;
				for (size_t c = 0; c < validC; ++c)
					dstRow[c] = u128_signed_to_wide64(pHi[c], pLo[c], nHi[c], nLo[c]);
			}
		}
		return;
	}
#endif  // UMAT_HAS_AVX || UMAT_HAS_SSE42

	// Scalar / NEON fallback: reads aligned ticks directly with zero unpack.
	(void)eff;
	(void)prepackedBPanels;
	(void)prepackedPW;
	UVector<uint64_t> rowPosHi(N), rowPosLo(N), rowNegHi(N), rowNegLo(N);
	UVector<int64_t> rowAcc(N);
	for (size_t i = 0; i < M; ++i)
	{
		UAlgorithm::fill(rowPosHi.begin(), rowPosHi.end(), 0ULL);
		UAlgorithm::fill(rowPosLo.begin(), rowPosLo.end(), 0ULL);
		UAlgorithm::fill(rowNegHi.begin(), rowNegHi.end(), 0ULL);
		UAlgorithm::fill(rowNegLo.begin(), rowNegLo.end(), 0ULL);
		const int32_t* aRow = aPtr + i * aStride;
		for (size_t k0 = 0; k0 < K; k0 += kFold)
		{
			const size_t kEnd = (k0 + kFold < K) ? (k0 + kFold) : K;
			UAlgorithm::fill(rowAcc.begin(), rowAcc.end(), 0LL);
			for (size_t k = k0; k < kEnd; ++k)
			{
				const int64_t aik = aRow[k];
				if (aik == 0) continue;
				const int32_t* bRow = bPtr + k * bStride;
				for (size_t j = 0; j < N; ++j)
					rowAcc[j] += aik * static_cast<int64_t>(bRow[j]);
			}
			for (size_t j = 0; j < N; ++j)
			{
				const int64_t s = rowAcc[j];
				if (s > 0) add_u128(rowPosHi[j], rowPosLo[j], static_cast<uint64_t>(s));
				else if (s < 0) add_u128(rowNegHi[j], rowNegLo[j], 0ULL - static_cast<uint64_t>(s));
			}
		}
		UDecimal<6, 4>* dstRow = outData + i * N;
		for (size_t j = 0; j < N; ++j)
			dstRow[j] = u128_signed_to_wide64(rowPosHi[j], rowPosLo[j], rowNegHi[j], rowNegLo[j]);
	}
}

} // namespace umat_detail

class UMatrixTick32;

template <size_t L, size_t R = L>
class UMatrix
{
public:
	using Scalar = UDecimal<L, R>;
	static constexpr size_t WIDE_L = 2 * L + 2;
	static constexpr size_t WIDE_R = 2 * R;
	using WideScalar = UDecimal<WIDE_L, WIDE_R>;
	using WideMatrix = UMatrix<WIDE_L, WIDE_R>;
#ifndef __CUDA_ARCH__
	using Exact = UDecimalExact;
#endif

private:
	size_t rows_{0};
	size_t cols_{0};
	UVector<Scalar> data_{};

	static size_t checkedProduct(size_t r, size_t c)
	{
		if (r != 0 && c > SIZE_MAX / r)
			throw std::length_error("UMatrix: rows * cols overflows size_t");
		return r * c;
	}

	void checkSameShape(const UMatrix& o, const char* op) const
	{
		if (rows_ != o.rows_ || cols_ != o.cols_)
			throw std::invalid_argument(op);
	}

#ifndef __CUDA_ARCH__
	static void addU128(uint64_t& hi, uint64_t& lo, uint64_t val) noexcept
	{
		const uint64_t nextLo = lo + val;
		if (nextLo < lo) ++hi;
		lo = nextLo;
	}

	static UDecimal<6, 4> u128SignedToWide64(
		uint64_t posHi, uint64_t posLo, uint64_t negHi, uint64_t negLo) noexcept
	{
		bool neg = false;
		uint64_t hi = 0, lo = 0;
		if (posHi > negHi || (posHi == negHi && posLo >= negLo))
		{
			hi = posHi - negHi;
			lo = posLo - negLo;
			if (posLo < negLo) --hi;
		}
		else
		{
			neg = true;
			hi = negHi - posHi;
			lo = negLo - posLo;
			if (negLo < posLo) --hi;
		}
		UDecimal<6, 4> out;
		if (hi == 0 && lo == 0) return out;
		if (hi == 0)
		{
			uint8_t limbs[10]{};
			for (int p = 0; p < 10; ++p)
			{
				limbs[p] = static_cast<uint8_t>(lo % 100ULL);
				lo /= 100ULL;
			}
			if (lo != 0)
			{
				for (size_t i = 0; i < 6; ++i) out.setLeftPair(i, 99);
				for (size_t i = 0; i < 4; ++i) out.setRightPair(i, 99);
				out.setSignRaw(neg);
				return out;
			}
			for (size_t i = 0; i < 4; ++i) out.setRightPair(3 - i, limbs[i]);
			for (size_t i = 0; i < 6; ++i) out.setLeftPair(5 - i, limbs[4 + i]);
			out.setSignRaw(neg);
			return out;
		}
		uint8_t limbs[10]{};
		for (int p = 0; p < 10; ++p)
		{
			uint64_t rem = 0;
			uint32_t w[4] = {
				static_cast<uint32_t>(hi >> 32),
				static_cast<uint32_t>(hi & 0xFFFFFFFFULL),
				static_cast<uint32_t>(lo >> 32),
				static_cast<uint32_t>(lo & 0xFFFFFFFFULL)
			};
			for (int k = 0; k < 4; ++k)
			{
				const uint64_t cur = (rem << 32) | static_cast<uint64_t>(w[k]);
				w[k] = static_cast<uint32_t>(cur / 100ULL);
				rem = cur % 100ULL;
			}
			hi = (static_cast<uint64_t>(w[0]) << 32) | static_cast<uint64_t>(w[1]);
			lo = (static_cast<uint64_t>(w[2]) << 32) | static_cast<uint64_t>(w[3]);
			limbs[p] = static_cast<uint8_t>(rem);
		}
		if (hi != 0 || lo != 0)
		{
			for (size_t i = 0; i < 6; ++i) out.setLeftPair(i, 99);
			for (size_t i = 0; i < 4; ++i) out.setRightPair(i, 99);
			out.setSignRaw(neg);
			return out;
		}
		for (size_t i = 0; i < 4; ++i) out.setRightPair(3 - i, limbs[i]);
		for (size_t i = 0; i < 6; ++i) out.setLeftPair(5 - i, limbs[4 + i]);
		out.setSignRaw(neg);
		return out;
	}

	static int64_t udec2ToTick64(const UDecimal<2, 2>& v) noexcept
	{
		const int64_t mag = ((static_cast<int64_t>(v.leftPair(0)) * 100LL
			+ static_cast<int64_t>(v.leftPair(1))) * 100LL
			+ static_cast<int64_t>(v.rightPair(0))) * 100LL
			+ static_cast<int64_t>(v.rightPair(1));
		return v.getSign() ? -mag : mag;
	}
#endif

public:
	UMatrix() = default;
	UMatrix(size_t rows, size_t cols)
		: rows_(rows), cols_(cols), data_(checkedProduct(rows, cols), Scalar{})
	{
	}
	UMatrix(size_t rows, size_t cols, const Scalar& fillVal)
		: rows_(rows), cols_(cols), data_(checkedProduct(rows, cols), fillVal)
	{
	}

	UMatrix(const UMatrix&) = default;
	UMatrix& operator=(const UMatrix&) = default;

	// Move leaves the source as a 0 x 0 matrix, so a moved-from matrix stays consistent.
	UMatrix(UMatrix&& other) noexcept
		: rows_(other.rows_), cols_(other.cols_), data_(u_move(other.data_))
	{
		other.rows_ = 0;
		other.cols_ = 0;
	}

	UMatrix& operator=(UMatrix&& other) noexcept
	{
		if (this != &other)
		{
			rows_ = other.rows_;
			cols_ = other.cols_;
			data_ = u_move(other.data_);
			other.rows_ = 0;
			other.cols_ = 0;
		}
		return *this;
	}

	~UMatrix() = default;

	[[nodiscard]] size_t rows() const noexcept { return rows_; }
	[[nodiscard]] size_t cols() const noexcept { return cols_; }
	[[nodiscard]] size_t size() const noexcept { return data_.size(); }
	[[nodiscard]] size_t byteSize() const noexcept { return data_.size() * sizeof(Scalar); }
	[[nodiscard]] bool empty() const noexcept { return data_.empty(); }

	[[nodiscard]] Scalar* data() noexcept { return data_.data(); }
	[[nodiscard]] const Scalar* data() const noexcept { return data_.data(); }

	[[nodiscard]] Scalar& operator()(size_t r, size_t c) noexcept { return data_[r * cols_ + c]; }
	[[nodiscard]] const Scalar& operator()(size_t r, size_t c) const noexcept { return data_[r * cols_ + c]; }

	[[nodiscard]] Scalar& at(size_t r, size_t c)
	{
		if (r >= rows_ || c >= cols_)
			throw std::out_of_range("UMatrix::at: index out of range");
		return data_[r * cols_ + c];
	}
	[[nodiscard]] const Scalar& at(size_t r, size_t c) const
	{
		if (r >= rows_ || c >= cols_)
			throw std::out_of_range("UMatrix::at: index out of range");
		return data_[r * cols_ + c];
	}

	void fill(const Scalar& val) noexcept
	{
		const Scalar sv = val;
		for (size_t i = 0; i < data_.size(); ++i) data_[i] = sv;
	}

	// Strong exception-safe resize: allocates before mutating object state.
	void resize(size_t rows, size_t cols, const Scalar& val = Scalar{})
	{
		UVector<Scalar> tmp(checkedProduct(rows, cols), val);
		rows_ = rows;
		cols_ = cols;
		data_.swap(tmp);
	}

	// ---------- Elementwise ops (zero allocation when output is pre-sized) ----------
	void addInto(const UMatrix& rhs, UMatrix& out) const
	{
		checkSameShape(rhs, "UMatrix::addInto: rhs shape mismatch");
		checkSameShape(out, "UMatrix::addInto: out shape mismatch");
#if !defined(__CUDA_ARCH__)
		if constexpr (L == 2 && R == 2)
		{
			udec2_add_batch(data_.data(), rhs.data_.data(), out.data_.data(), data_.size());
			return;
		}
#endif
		for (size_t i = 0; i < data_.size(); ++i) out.data_[i] = data_[i] + rhs.data_[i];
	}
	[[nodiscard]] UMatrix add(const UMatrix& rhs) const
	{
		checkSameShape(rhs, "UMatrix::add: shape mismatch");
		UMatrix out(rows_, cols_);
		addInto(rhs, out);
		return out;
	}

	void subInto(const UMatrix& rhs, UMatrix& out) const
	{
		checkSameShape(rhs, "UMatrix::subInto: rhs shape mismatch");
		checkSameShape(out, "UMatrix::subInto: out shape mismatch");
#if !defined(__CUDA_ARCH__)
		if constexpr (L == 2 && R == 2)
		{
			udec2_sub_batch(data_.data(), rhs.data_.data(), out.data_.data(), data_.size());
			return;
		}
#endif
		for (size_t i = 0; i < data_.size(); ++i) out.data_[i] = data_[i] - rhs.data_[i];
	}
	[[nodiscard]] UMatrix sub(const UMatrix& rhs) const
	{
		checkSameShape(rhs, "UMatrix::sub: shape mismatch");
		UMatrix out(rows_, cols_);
		subInto(rhs, out);
		return out;
	}

	void hadamardInto(const UMatrix& rhs, UMatrix& out) const
	{
		checkSameShape(rhs, "UMatrix::hadamardInto: rhs shape mismatch");
		checkSameShape(out, "UMatrix::hadamardInto: out shape mismatch");
#if !defined(__CUDA_ARCH__)
		if constexpr (L == 2 && R == 2)
		{
			udec2_mul_batch(data_.data(), rhs.data_.data(), out.data_.data(), data_.size());
			return;
		}
#endif
		for (size_t i = 0; i < data_.size(); ++i) out.data_[i] = data_[i] * rhs.data_[i];
	}
	[[nodiscard]] UMatrix hadamard(const UMatrix& rhs) const
	{
		checkSameShape(rhs, "UMatrix::hadamard: shape mismatch");
		UMatrix out(rows_, cols_);
		hadamardInto(rhs, out);
		return out;
	}

	void scaleInto(const Scalar& s, UMatrix& out) const
	{
		checkSameShape(out, "UMatrix::scaleInto: out shape mismatch");
		const Scalar sv = s;  // Guard self-aliasing (e.g., m.scaleInto(m(0,0), m)).
#if !defined(__CUDA_ARCH__)
		if constexpr (L == 2 && R == 2)
		{
			const UDecBackend eff = udec_effective_backend();
			if (eff != UDecBackend::Scalar)
			{
				Scalar s16[16];
				for (size_t k = 0; k < 16; ++k) s16[k] = sv;
				const size_t n = data_.size();
				size_t i = 0;
				while (i < n)
				{
					const size_t chunk = (n - i >= 16) ? 16 : (n - i);
					udec_detail::udec2_op_batch_with_backend(
						udec_detail::UDecOpKind::Mul, data_.data() + i, s16, out.data_.data() + i, chunk, eff);
					i += chunk;
				}
				return;
			}
		}
#endif
		for (size_t i = 0; i < data_.size(); ++i) out.data_[i] = data_[i] * sv;
	}
	[[nodiscard]] UMatrix scale(const Scalar& s) const
	{
		UMatrix out(rows_, cols_);
		scaleInto(s, out);
		return out;
	}

	// ---------- Cache-friendly 32x32 tiled transpose ----------
	void transposeInto(UMatrix& out) const
	{
		if (&out == this)
			throw std::invalid_argument("UMatrix::transposeInto: output aliases input");
		if (out.rows_ != cols_ || out.cols_ != rows_)
			throw std::invalid_argument("UMatrix::transposeInto: out shape mismatch");
		constexpr size_t kTile = 32;
		for (size_t r0 = 0; r0 < rows_; r0 += kTile)
		{
			const size_t rEnd = (r0 + kTile < rows_) ? (r0 + kTile) : rows_;
			for (size_t c0 = 0; c0 < cols_; c0 += kTile)
			{
				const size_t cEnd = (c0 + kTile < cols_) ? (c0 + kTile) : cols_;
				for (size_t r = r0; r < rEnd; ++r)
				{
					const size_t rowBase = r * cols_;
					for (size_t c = c0; c < cEnd; ++c)
						out.data_[c * rows_ + r] = data_[rowBase + c];
				}
			}
		}
	}
	[[nodiscard]] UMatrix transpose() const
	{
		UMatrix out(cols_, rows_);
		transposeInto(out);
		return out;
	}

	// ---------- Matrix-vector multiply: y = A * x ----------
	// Narrow path: rounds after every product and every add (documented
	// per-step semantics). matVecExact() below is the accuracy-preserving
	// route: wide accumulation with a single final rounding.
	// Accepts any contiguous vector container (UVector<Scalar> or UVector<Scalar>).
	template <typename VecX, typename VecY>
	void matVecInto(const VecX& x, VecY& y) const
	{
		if (static_cast<const void*>(&y) == static_cast<const void*>(&x))
			throw std::invalid_argument("UMatrix::matVecInto: output aliases input");
		if (x.size() != cols_ || y.size() != rows_)
			throw std::invalid_argument("UMatrix::matVecInto: dimension mismatch");
		for (size_t r = 0; r < rows_; ++r)
		{
			const size_t rowBase = r * cols_;
			Scalar acc{};
			for (size_t c = 0; c < cols_; ++c)
			{
				const Scalar wrc = data_[rowBase + c];
				if (wrc.isZero()) continue;
				const Scalar xc = x[c];
				if (xc.isZero()) continue;
				acc += wrc * xc;
			}
			y[r] = acc;
		}
	}
	template <typename VecX>
	[[nodiscard]] VecX matVec(const VecX& x) const
	{
		if (x.size() != cols_)
			throw std::invalid_argument("UMatrix::matVec: dimension mismatch");
		VecX y(rows_, Scalar{});
		matVecInto(x, y);
		return y;
	}

	// ---------- Cache-friendly i-k-j matrix multiply: out = A * rhs ----------
	// Narrow path: rounds after every product and every add (documented
	// per-step semantics). matMulExact() below is the accuracy-preserving
	// route: wide accumulation with a single final rounding.
	void matMulInto(const UMatrix& rhs, UMatrix& out) const
	{
		if (&out == this || &out == &rhs)
			throw std::invalid_argument("UMatrix::matMulInto: output aliases input");
		if (cols_ != rhs.rows_ || out.rows_ != rows_ || out.cols_ != rhs.cols_)
			throw std::invalid_argument("UMatrix::matMulInto: dimension mismatch");
		out.fill(Scalar{});
		for (size_t i = 0; i < rows_; ++i)
		{
			const size_t aBase = i * cols_;
			const size_t cBase = i * rhs.cols_;
			for (size_t k = 0; k < cols_; ++k)
			{
				const Scalar aik = data_[aBase + k];
				if (aik.isZero()) continue;
				const size_t bBase = k * rhs.cols_;
				for (size_t j = 0; j < rhs.cols_; ++j)
					out.data_[cBase + j] += aik * rhs.data_[bBase + j];
			}
		}
	}
	[[nodiscard]] UMatrix matMul(const UMatrix& rhs) const
	{
		if (cols_ != rhs.rows_)
			throw std::invalid_argument("UMatrix::matMul: dimension mismatch");
		UMatrix out(rows_, rhs.cols_);
		matMulInto(rhs, out);
		return out;
	}

	// ---------- Lossless wide-accumulator matrix-vector & matrix-matrix multiply ----------
	// For L == 2 && R == 2, Scalar, AVX-512, AVX2, and NEON paths accumulate split positive and
	// negative exact 128-bit tick sums (identical even for K > 10,000 cancelling terms!).
	// Generic <L, R> uses exact non-saturating split uint64 limb accumulators.
	void matVecWideInto(const UMatrix& x, WideMatrix& out) const
	{
		if (x.rows_ != cols_ || x.cols_ != 1)
			throw std::invalid_argument("UMatrix::matVecWideInto: x must be (cols x 1)");
		if (out.rows() != rows_ || out.cols() != 1)
			throw std::invalid_argument("UMatrix::matVecWideInto: out must be (rows x 1)");
#if !defined(__CUDA_ARCH__)
		if constexpr (L == 2 && R == 2)
		{
			const UDecBackend eff = udec_effective_backend();
			if (eff != UDecBackend::Scalar)
			{
				alignas(64) int64_t prod16[16]{};
				for (size_t r = 0; r < rows_; ++r)
				{
					const size_t rowBase = r * cols_;
					uint64_t posHi = 0, posLo = 0, negHi = 0, negLo = 0;
					size_t c = 0;
					while (c < cols_)
					{
						const size_t chunk = (cols_ - c >= 16) ? 16 : (cols_ - c);
						udec2_mul_ticks64_chunk16_with_backend(
							data_.data() + rowBase + c, x.data_.data() + c, prod16, chunk, eff);
						for (size_t k = 0; k < chunk; ++k)
						{
							const int64_t pk = prod16[k];
							if (pk > 0) addU128(posHi, posLo, static_cast<uint64_t>(pk));
							else if (pk < 0) addU128(negHi, negLo, 0ULL - static_cast<uint64_t>(pk));
						}
						c += chunk;
					}
					out(r, 0) = u128SignedToWide64(posHi, posLo, negHi, negLo);
				}
				return;
			}
			for (size_t r = 0; r < rows_; ++r)
			{
				const size_t rowBase = r * cols_;
				uint64_t posHi = 0, posLo = 0, negHi = 0, negLo = 0;
				for (size_t c = 0; c < cols_; ++c)
				{
					const int64_t pk = udec2ToTick64(data_[rowBase + c]) * udec2ToTick64(x.data_[c]);
					if (pk > 0) addU128(posHi, posLo, static_cast<uint64_t>(pk));
					else if (pk < 0) addU128(negHi, negLo, 0ULL - static_cast<uint64_t>(pk));
				}
				out(r, 0) = u128SignedToWide64(posHi, posLo, negHi, negLo);
			}
			return;
		}
		constexpr size_t kProdLimbs = 2 * L + 2 * R;
		constexpr size_t kNormLimbs = kProdLimbs + 10;
		UVector<uint64_t> posLimbs(kNormLimbs, 0ULL);
		UVector<uint64_t> negLimbs(kNormLimbs, 0ULL);
		UVector<uint8_t> posNorm(kNormLimbs, 0u);
		UVector<uint8_t> negNorm(kNormLimbs, 0u);
		for (size_t r = 0; r < rows_; ++r)
		{
			const size_t rowBase = r * cols_;
			UAlgorithm::fill(posLimbs.begin(), posLimbs.end(), 0ULL);
			UAlgorithm::fill(negLimbs.begin(), negLimbs.end(), 0ULL);
			for (size_t c = 0; c < cols_; ++c)
			{
				const Scalar wrc = data_[rowBase + c];
				if (wrc.isZero()) continue;
				const Scalar xc = x.data_[c];
				if (xc.isZero()) continue;
				addProdToLimbs(posLimbs.data(), negLimbs.data(), wrc.mulWide(xc));
			}
			out(r, 0) = finalizeSplitLimbs(posLimbs.data(), negLimbs.data(), posNorm.data(), negNorm.data());
		}
#else
		(void)x;
		(void)out;
#endif
	}
	[[nodiscard]] WideMatrix matVecWide(const UMatrix& x) const
	{
		if (x.rows_ != cols_ || x.cols_ != 1)
			throw std::invalid_argument("UMatrix::matVecWide: x must be (cols x 1)");
		WideMatrix out(rows_, 1);
		matVecWideInto(x, out);
		return out;
	}

	void matMulWideInto(const UMatrix& rhs, WideMatrix& out) const
	{
		if (cols_ != rhs.rows_ || out.rows() != rows_ || out.cols() != rhs.cols_)
			throw std::invalid_argument("UMatrix::matMulWideInto: dimension mismatch");
#if !defined(__CUDA_ARCH__)
		if constexpr (L == 2 && R == 2)
		{
			const size_t M = rows_;
			const size_t K = cols_;
			const size_t N = rhs.cols_;
			WideScalar* outData = out.data();
			if (M == 0 || N == 0) return;
			if (K == 0)
			{
				const WideScalar zero{};
				UAlgorithm::fill(outData, outData + checkedProduct(M, N), zero);
				return;
			}

			const UDecBackend eff = udec_effective_backend();
			constexpr size_t kFold = 512;  // 512 * (99,999,999)^2 = 5.12e18 < INT64_MAX (9.22e18)

#if UMAT_HAS_AVX512
			if (eff == UDecBackend::Avx512)
			{
				constexpr size_t PW = 16;
				const size_t nPanels = (N + PW - 1) / PW;
				const size_t aSize = checkedProduct(M, K);
				const size_t bPanelStride = checkedProduct(K, PW);
				const size_t bSize = checkedProduct(nPanels, bPanelStride);

				umat_detail::AlignedInt32Buf aTicks(aSize);
				umat_detail::AlignedInt32Buf bPanels(bSize);
				umat_detail::AlignedInt32Buf bRow(N);

				// Pre-unpack LHS once into contiguous 64B-aligned row-major int32_t ticks.
				umat_detail::umat_unpack_udec2_avx512(data_.data(), aTicks.data(), aSize);

				// Pre-unpack RHS once and panel-pack into contiguous [panel][k][0..15] (zero-padded tail).
				for (size_t k = 0; k < K; ++k)
				{
					umat_detail::umat_unpack_udec2_avx512(rhs.data_.data() + k * N, bRow.data(), N);
					const int32_t* br = bRow.data();
					for (size_t p = 0; p < nPanels; ++p)
					{
						const size_t j0 = p * PW;
						const size_t valid = (N - j0 < PW) ? (N - j0) : PW;
						int32_t* dst = bPanels.data() + p * bPanelStride + k * PW;
						UMemory::copyBytes(dst, br + j0, valid * sizeof(int32_t));
						if (valid < PW)
							UMemory::zeroBytes(dst + valid, (PW - valid) * sizeof(int32_t));
					}
				}

				const int32_t* aPtr = aTicks.data();
				const int32_t* bpBase = bPanels.data();
				alignas(64) int64_t accEven4[4][8];
				alignas(64) int64_t accOdd4[4][8];
				alignas(64) int64_t accEven1[8];
				alignas(64) int64_t accOdd1[8];
				uint64_t posHi[4][PW], posLo[4][PW], negHi[4][PW], negLo[4][PW];

				for (size_t p = 0; p < nPanels; ++p)
				{
					const size_t j0 = p * PW;
					const size_t validC = (N - j0 < PW) ? (N - j0) : PW;
					const int32_t* bpPanel = bpBase + p * bPanelStride;
					size_t i = 0;
					for (; i + 4 <= M; i += 4)
					{
						UMemory::zeroBytes(posHi, sizeof(posHi));
						UMemory::zeroBytes(posLo, sizeof(posLo));
						UMemory::zeroBytes(negHi, sizeof(negHi));
						UMemory::zeroBytes(negLo, sizeof(negLo));
						for (size_t k0 = 0; k0 < K; k0 += kFold)
						{
							const size_t kLen = (K - k0 < kFold) ? (K - k0) : kFold;
							umat_detail::umat_panel_dot_4x16_avx512_hw(
								aPtr + (i + 0) * K + k0,
								aPtr + (i + 1) * K + k0,
								aPtr + (i + 2) * K + k0,
								aPtr + (i + 3) * K + k0,
								bpPanel + k0 * PW, kLen,
								accEven4, accOdd4);
							for (size_t r = 0; r < 4; ++r)
							{
								for (size_t m = 0; m < 8; ++m)
								{
									const size_t cEven = 2 * m;
									const int64_t se = accEven4[r][m];
									if (se > 0) addU128(posHi[r][cEven], posLo[r][cEven], static_cast<uint64_t>(se));
									else if (se < 0) addU128(negHi[r][cEven], negLo[r][cEven], 0ULL - static_cast<uint64_t>(se));
									const size_t cOdd = cEven + 1;
									const int64_t so = accOdd4[r][m];
									if (so > 0) addU128(posHi[r][cOdd], posLo[r][cOdd], static_cast<uint64_t>(so));
									else if (so < 0) addU128(negHi[r][cOdd], negLo[r][cOdd], 0ULL - static_cast<uint64_t>(so));
								}
							}
						}
						for (size_t r = 0; r < 4; ++r)
						{
							WideScalar* dstRow = outData + (i + r) * N + j0;
							for (size_t c = 0; c < validC; ++c)
								dstRow[c] = u128SignedToWide64(posHi[r][c], posLo[r][c], negHi[r][c], negLo[r][c]);
						}
					}
					for (; i < M; ++i)
					{
						uint64_t pHi[PW]{}, pLo[PW]{}, nHi[PW]{}, nLo[PW]{};
						for (size_t k0 = 0; k0 < K; k0 += kFold)
						{
							const size_t kLen = (K - k0 < kFold) ? (K - k0) : kFold;
							umat_detail::umat_panel_dot_1x16_avx512_hw(
								aPtr + i * K + k0, bpPanel + k0 * PW, kLen, accEven1, accOdd1);
							for (size_t m = 0; m < 8; ++m)
							{
								const size_t cEven = 2 * m;
								const int64_t se = accEven1[m];
								if (se > 0) addU128(pHi[cEven], pLo[cEven], static_cast<uint64_t>(se));
								else if (se < 0) addU128(nHi[cEven], nLo[cEven], 0ULL - static_cast<uint64_t>(se));
								const size_t cOdd = cEven + 1;
								const int64_t so = accOdd1[m];
								if (so > 0) addU128(pHi[cOdd], pLo[cOdd], static_cast<uint64_t>(so));
								else if (so < 0) addU128(nHi[cOdd], nLo[cOdd], 0ULL - static_cast<uint64_t>(so));
							}
						}
						WideScalar* dstRow = outData + i * N + j0;
						for (size_t c = 0; c < validC; ++c)
							dstRow[c] = u128SignedToWide64(pHi[c], pLo[c], nHi[c], nLo[c]);
					}
				}
				return;
			}
#endif  // UMAT_HAS_AVX512

#if UMAT_HAS_AVX2
			if (eff == UDecBackend::Avx2)
			{
				constexpr size_t PW = 8;
				const size_t nPanels = (N + PW - 1) / PW;
				const size_t aSize = checkedProduct(M, K);
				const size_t bPanelStride = checkedProduct(K, PW);
				const size_t bSize = checkedProduct(nPanels, bPanelStride);

				umat_detail::AlignedInt32Buf aTicks(aSize);
				umat_detail::AlignedInt32Buf bPanels(bSize);

				int32_t* aPtrMut = aTicks.data();
				for (size_t idx = 0; idx < aSize; ++idx)
					aPtrMut[idx] = umat_detail::udec2_to_tick32_scalar(data_[idx]);

				for (size_t k = 0; k < K; ++k)
				{
					const Scalar* srcRow = rhs.data_.data() + k * N;
					for (size_t p = 0; p < nPanels; ++p)
					{
						const size_t j0 = p * PW;
						const size_t valid = (N - j0 < PW) ? (N - j0) : PW;
						int32_t* dst = bPanels.data() + p * bPanelStride + k * PW;
						for (size_t c = 0; c < valid; ++c)
							dst[c] = umat_detail::udec2_to_tick32_scalar(srcRow[j0 + c]);
						for (size_t c = valid; c < PW; ++c)
							dst[c] = 0;
					}
				}

				const int32_t* aPtr = aTicks.data();
				const int32_t* bpBase = bPanels.data();
				alignas(32) int64_t accEven4[4][4];
				alignas(32) int64_t accOdd4[4][4];
				alignas(32) int64_t accEven1[4];
				alignas(32) int64_t accOdd1[4];
				uint64_t posHi[4][PW], posLo[4][PW], negHi[4][PW], negLo[4][PW];

				for (size_t p = 0; p < nPanels; ++p)
				{
					const size_t j0 = p * PW;
					const size_t validC = (N - j0 < PW) ? (N - j0) : PW;
					const int32_t* bpPanel = bpBase + p * bPanelStride;
					size_t i = 0;
					for (; i + 4 <= M; i += 4)
					{
						UMemory::zeroBytes(posHi, sizeof(posHi));
						UMemory::zeroBytes(posLo, sizeof(posLo));
						UMemory::zeroBytes(negHi, sizeof(negHi));
						UMemory::zeroBytes(negLo, sizeof(negLo));
						for (size_t k0 = 0; k0 < K; k0 += kFold)
						{
							const size_t kLen = (K - k0 < kFold) ? (K - k0) : kFold;
							umat_detail::umat_panel_dot_4x8_avx2_hw(
								aPtr + (i + 0) * K + k0,
								aPtr + (i + 1) * K + k0,
								aPtr + (i + 2) * K + k0,
								aPtr + (i + 3) * K + k0,
								bpPanel + k0 * PW, kLen,
								accEven4, accOdd4);
							for (size_t r = 0; r < 4; ++r)
							{
								for (size_t m = 0; m < 4; ++m)
								{
									const size_t cEven = 2 * m;
									const int64_t se = accEven4[r][m];
									if (se > 0) addU128(posHi[r][cEven], posLo[r][cEven], static_cast<uint64_t>(se));
									else if (se < 0) addU128(negHi[r][cEven], negLo[r][cEven], 0ULL - static_cast<uint64_t>(se));
									const size_t cOdd = cEven + 1;
									const int64_t so = accOdd4[r][m];
									if (so > 0) addU128(posHi[r][cOdd], posLo[r][cOdd], static_cast<uint64_t>(so));
									else if (so < 0) addU128(negHi[r][cOdd], negLo[r][cOdd], 0ULL - static_cast<uint64_t>(so));
								}
							}
						}
						for (size_t r = 0; r < 4; ++r)
						{
							WideScalar* dstRow = outData + (i + r) * N + j0;
							for (size_t c = 0; c < validC; ++c)
								dstRow[c] = u128SignedToWide64(posHi[r][c], posLo[r][c], negHi[r][c], negLo[r][c]);
						}
					}
					for (; i < M; ++i)
					{
						uint64_t pHi[PW]{}, pLo[PW]{}, nHi[PW]{}, nLo[PW]{};
						for (size_t k0 = 0; k0 < K; k0 += kFold)
						{
							const size_t kLen = (K - k0 < kFold) ? (K - k0) : kFold;
							umat_detail::umat_panel_dot_1x8_avx2_hw(
								aPtr + i * K + k0, bpPanel + k0 * PW, kLen, accEven1, accOdd1);
							for (size_t m = 0; m < 4; ++m)
							{
								const size_t cEven = 2 * m;
								const int64_t se = accEven1[m];
								if (se > 0) addU128(pHi[cEven], pLo[cEven], static_cast<uint64_t>(se));
								else if (se < 0) addU128(nHi[cEven], nLo[cEven], 0ULL - static_cast<uint64_t>(se));
								const size_t cOdd = cEven + 1;
								const int64_t so = accOdd1[m];
								if (so > 0) addU128(pHi[cOdd], pLo[cOdd], static_cast<uint64_t>(so));
								else if (so < 0) addU128(nHi[cOdd], nLo[cOdd], 0ULL - static_cast<uint64_t>(so));
							}
						}
						WideScalar* dstRow = outData + i * N + j0;
						for (size_t c = 0; c < validC; ++c)
							dstRow[c] = u128SignedToWide64(pHi[c], pLo[c], nHi[c], nLo[c]);
					}
				}
				return;
			}
#endif  // UMAT_HAS_AVX2
#if UMAT_HAS_AVX || UMAT_HAS_SSE42
			if (
#if UMAT_HAS_AVX
				eff == UDecBackend::Avx ||
#endif
#if UMAT_HAS_SSE42
				eff == UDecBackend::Sse42 ||
#endif
				false)
			{
				const size_t aSize = checkedProduct(M, K);
				const size_t bSize = checkedProduct(K, N);
				umat_detail::AlignedInt32Buf aTicks(aSize);
				umat_detail::AlignedInt32Buf bTicks(bSize);
				udec2_to_ticks_batch(data_.data(), aTicks.data(), aSize);
				udec2_to_ticks_batch(rhs.data_.data(), bTicks.data(), bSize);
				umat_detail::umat_tick32_matmul_wide_dispatch(
					aTicks.data(), K, bTicks.data(), N,
					nullptr, 0, outData, M, K, N);
				return;
			}
#endif  // UMAT_HAS_AVX || UMAT_HAS_SSE42

			// Pre-unpacked contiguous tick fallback for Scalar / NEON.
			(void)eff;
			const size_t aSize = checkedProduct(M, K);
			const size_t bSize = checkedProduct(K, N);
			UVector<int32_t> aTicks(aSize);
			UVector<int32_t> bTicks(bSize);
			for (size_t idx = 0; idx < aSize; ++idx)
				aTicks[idx] = umat_detail::udec2_to_tick32_scalar(data_[idx]);
			for (size_t idx = 0; idx < bSize; ++idx)
				bTicks[idx] = umat_detail::udec2_to_tick32_scalar(rhs.data_[idx]);
			UVector<uint64_t> rowPosHi(N), rowPosLo(N), rowNegHi(N), rowNegLo(N);
			UVector<int64_t> rowAcc(N);
			for (size_t i = 0; i < M; ++i)
			{
				UAlgorithm::fill(rowPosHi.begin(), rowPosHi.end(), 0ULL);
				UAlgorithm::fill(rowPosLo.begin(), rowPosLo.end(), 0ULL);
				UAlgorithm::fill(rowNegHi.begin(), rowNegHi.end(), 0ULL);
				UAlgorithm::fill(rowNegLo.begin(), rowNegLo.end(), 0ULL);
				const int32_t* aRow = aTicks.data() + i * K;
				for (size_t k0 = 0; k0 < K; k0 += kFold)
				{
					const size_t kEnd = (k0 + kFold < K) ? (k0 + kFold) : K;
					UAlgorithm::fill(rowAcc.begin(), rowAcc.end(), 0LL);
					for (size_t k = k0; k < kEnd; ++k)
					{
						const int64_t aik = aRow[k];
						if (aik == 0) continue;
						const int32_t* bRow = bTicks.data() + k * N;
						for (size_t j = 0; j < N; ++j)
							rowAcc[j] += aik * static_cast<int64_t>(bRow[j]);
					}
					for (size_t j = 0; j < N; ++j)
					{
						const int64_t s = rowAcc[j];
						if (s > 0) addU128(rowPosHi[j], rowPosLo[j], static_cast<uint64_t>(s));
						else if (s < 0) addU128(rowNegHi[j], rowNegLo[j], 0ULL - static_cast<uint64_t>(s));
					}
				}
				WideScalar* dstRow = outData + i * N;
				for (size_t j = 0; j < N; ++j)
					dstRow[j] = u128SignedToWide64(rowPosHi[j], rowPosLo[j], rowNegHi[j], rowNegLo[j]);
			}
			return;
		}
		// Generic <L, R>: exact non-saturating split uint64 limb accumulators in i-k-j order.
		const size_t nCols = rhs.cols_;
		constexpr size_t kProdLimbs = 2 * L + 2 * R;
		constexpr size_t kNormLimbs = kProdLimbs + 10;
		const size_t rowStride = checkedProduct(nCols, kProdLimbs);
		UVector<uint64_t> rowPos(rowStride, 0ULL);
		UVector<uint64_t> rowNeg(rowStride, 0ULL);
		UVector<uint8_t> posNorm(kNormLimbs, 0u);
		UVector<uint8_t> negNorm(kNormLimbs, 0u);
		WideScalar* outData = out.data();
		for (size_t i = 0; i < rows_; ++i)
		{
			const size_t aBase = i * cols_;
			const size_t cBase = i * nCols;
			UAlgorithm::fill(rowPos.begin(), rowPos.end(), 0ULL);
			UAlgorithm::fill(rowNeg.begin(), rowNeg.end(), 0ULL);
			for (size_t k = 0; k < cols_; ++k)
			{
				const Scalar aik = data_[aBase + k];
				if (aik.isZero()) continue;
				const size_t bBase = k * nCols;
				for (size_t j = 0; j < nCols; ++j)
				{
					const Scalar bkj = rhs.data_[bBase + j];
					if (bkj.isZero()) continue;
					addProdToLimbs(rowPos.data() + j * kProdLimbs, rowNeg.data() + j * kProdLimbs, aik.mulWide(bkj));
				}
			}
			for (size_t j = 0; j < nCols; ++j)
			{
				outData[cBase + j] = finalizeSplitLimbs(
					rowPos.data() + j * kProdLimbs, rowNeg.data() + j * kProdLimbs,
					posNorm.data(), negNorm.data());
			}
		}
#else
		(void)rhs;
		(void)out;
#endif
	}
	[[nodiscard]] WideMatrix matMulWide(const UMatrix& rhs) const
	{
		if (cols_ != rhs.rows_)
			throw std::invalid_argument("UMatrix::matMulWide: dimension mismatch");
		WideMatrix out(rows_, rhs.cols_);
		matMulWideInto(rhs, out);
		return out;
	}

	// ---------- Exact matrix-vector & matrix-matrix multiply: wide accumulate, quantize once ----------
	// matVecExact / matMulExact compose the lossless *Wide accumulation with a
	// single quantizeInto() narrowing back to <L, R>: no intermediate product
	// or partial sum is ever rounded, so the result is the correctly rounded
	// exact product (saturating only at the <L, R> format maximum). Prefer
	// these over matVec / matMul wherever accuracy matters more than the wide
	// temporary. Allocation follows the *Wide pattern: the returning forms
	// allocate their result, and the *Into forms allocate one wide temporary
	// of the result shape (the generic *Wide paths also keep limb scratch).
	template <typename VecX, typename VecY>
	void matVecExactInto(const VecX& x, VecY& y) const
	{
		if (static_cast<const void*>(&y) == static_cast<const void*>(&x))
			throw std::invalid_argument("UMatrix::matVecExactInto: output aliases input");
		if (x.size() != cols_ || y.size() != rows_)
			throw std::invalid_argument("UMatrix::matVecExactInto: dimension mismatch");
		UMatrix xCol(cols_, 1);
		for (size_t c = 0; c < cols_; ++c) xCol(c, 0) = x[c];
		WideMatrix w(rows_, 1);
		matVecWideInto(xCol, w);
		for (size_t r = 0; r < rows_; ++r) y[r] = w(r, 0).template castTo<L, R>();
	}
	template <typename VecX>
	[[nodiscard]] VecX matVecExact(const VecX& x) const
	{
		if (x.size() != cols_)
			throw std::invalid_argument("UMatrix::matVecExact: dimension mismatch");
		VecX y(rows_, Scalar{});
		matVecExactInto(x, y);
		return y;
	}

	void matMulExactInto(const UMatrix& rhs, UMatrix& out) const
	{
		if (&out == this || &out == &rhs)
			throw std::invalid_argument("UMatrix::matMulExactInto: output aliases input");
		if (cols_ != rhs.rows_ || out.rows_ != rows_ || out.cols_ != rhs.cols_)
			throw std::invalid_argument("UMatrix::matMulExactInto: dimension mismatch");
		WideMatrix w(rows_, rhs.cols_);
		matMulWideInto(rhs, w);
		w.quantizeInto(out);
	}
	[[nodiscard]] UMatrix matMulExact(const UMatrix& rhs) const
	{
		if (cols_ != rhs.rows_)
			throw std::invalid_argument("UMatrix::matMulExact: dimension mismatch");
		UMatrix out(rows_, rhs.cols_);
		matMulExactInto(rhs, out);
		return out;
	}

	// Single-step exact RNE quantization to UMatrix<L2, R2>, delegating each element to
	// UDecimal::castTo<L2, R2>. When outStatuses is non-null it is resized to the element
	// count and receives each element's UDecimalQuantizationStatus.
	template <size_t L2, size_t R2>
	void quantizeInto(UMatrix<L2, R2>& out, decltype(nullptr)) const
	{
		quantizeInto<L2, R2, UVector<UDecimalQuantizationStatus>>(out, static_cast<UVector<UDecimalQuantizationStatus>*>(nullptr));
	}
	template <size_t L2, size_t R2, typename StatusVec = UVector<UDecimalQuantizationStatus>>
	void quantizeInto(UMatrix<L2, R2>& out, StatusVec* outStatuses = nullptr) const
	{
		if (rows_ != out.rows() || cols_ != out.cols())
			throw std::invalid_argument("UMatrix::quantizeInto: shape mismatch");
		const size_t n = data_.size();
		if (outStatuses != nullptr) outStatuses->assign(n, UDecimalQuantizationStatus{});
		for (size_t idx = 0; idx < n; ++idx)
		{
			UDecimalQuantizationStatus st{};
			out.data()[idx] = data_[idx].template castTo<L2, R2>(&st);
			if (outStatuses != nullptr) (*outStatuses)[idx] = st;
		}
	}

	// ---------- Operator overloads (including hidden-friend left scalar multiply) ----------
	[[nodiscard]] UMatrix operator+(const UMatrix& rhs) const { return add(rhs); }
	UMatrix& operator+=(const UMatrix& rhs) { addInto(rhs, *this); return *this; }

	[[nodiscard]] UMatrix operator-(const UMatrix& rhs) const { return sub(rhs); }
	UMatrix& operator-=(const UMatrix& rhs) { subInto(rhs, *this); return *this; }

	[[nodiscard]] UMatrix operator-() const
	{
		UMatrix out(rows_, cols_);
		for (size_t i = 0; i < data_.size(); ++i) out.data_[i] = -data_[i];
		return out;
	}

	[[nodiscard]] UMatrix operator*(const UMatrix& rhs) const { return matMul(rhs); }
	[[nodiscard]] UMatrix operator*(const Scalar& s) const { return scale(s); }
	[[nodiscard]] friend UMatrix operator*(const Scalar& s, const UMatrix& m) { return m.scale(s); }

	UMatrix& operator*=(const Scalar& s)
	{
		const Scalar sv = s;
		scaleInto(sv, *this);
		return *this;
	}
	UMatrix& operator*=(const UMatrix& rhs)
	{
		UMatrix tmp = matMul(rhs);
		*this = u_move(tmp);
		return *this;
	}

	[[nodiscard]] bool operator==(const UMatrix& rhs) const noexcept
	{
		if (rows_ != rhs.rows_ || cols_ != rhs.cols_) return false;
		for (size_t i = 0; i < data_.size(); ++i)
			if (data_[i] != rhs.data_[i]) return false;
		return true;
	}
	[[nodiscard]] bool operator!=(const UMatrix& rhs) const noexcept { return !(*this == rhs); }

#ifndef __CUDA_ARCH__
	// ---------- Residual-conserving exact weight-space delta update ----------
	template <typename DeltaVec, typename ResidVec>
	void applyDeltaInto(const DeltaVec& deltas,
						ResidVec& residuals,
						decltype(nullptr))
	{
		applyDeltaInto<DeltaVec, ResidVec, UVector<UDecimalQuantizationStatus>>(deltas, residuals, static_cast<UVector<UDecimalQuantizationStatus>*>(nullptr));
	}
	template <typename DeltaVec, typename ResidVec, typename StatusVec = UVector<UDecimalQuantizationStatus>>
	void applyDeltaInto(const DeltaVec& deltas,
						ResidVec& residuals,
						StatusVec* statuses = nullptr)
	{
		if (deltas.size() != data_.size() || residuals.size() != data_.size())
			throw std::invalid_argument("UMatrix::applyDeltaInto: buffer size mismatch");
		if (statuses != nullptr && statuses->size() != data_.size())
			throw std::invalid_argument("UMatrix::applyDeltaInto: status size mismatch");
		for (size_t i = 0; i < data_.size(); ++i)
		{
			UDecimalQuantizationStatus st = data_[i].applyExactUpdate(deltas[i], residuals[i]);
			if (statuses != nullptr) (*statuses)[i] = st;
		}
	}
#endif  // __CUDA_ARCH__

#ifndef __CUDA_ARCH__
	// ---------- Versioned C FILE* binary checkpoint I/O with 64-bit FNV-1a checksum ----------
	static constexpr uint64_t fnv1a64Update(uint64_t h, const uint8_t* bytes, size_t len) noexcept
	{
		for (size_t i = 0; i < len; ++i)
		{
			h ^= static_cast<uint64_t>(bytes[i]);
			h *= 1099511628211ULL;
		}
		return h;
	}

	static constexpr uint64_t fnv1a64(const uint8_t* bytes, size_t len) noexcept
	{
		return fnv1a64Update(14695981039346656037ULL, bytes, len);
	}

	static void writeLeU32(uint8_t* dst, uint32_t v) noexcept
	{
		for (size_t i = 0; i < 4; ++i) dst[i] = static_cast<uint8_t>((v >> (8u * i)) & 0xFFu);
	}
	static void writeLeU64(uint8_t* dst, uint64_t v) noexcept
	{
		for (size_t i = 0; i < 8; ++i) dst[i] = static_cast<uint8_t>((v >> (8u * i)) & 0xFFu);
	}
	static uint32_t readLeU32(const uint8_t* src) noexcept
	{
		uint32_t v = 0;
		for (size_t i = 0; i < 4; ++i) v |= static_cast<uint32_t>(src[i]) << (8u * i);
		return v;
	}
	static uint64_t readLeU64(const uint8_t* src) noexcept
	{
		uint64_t v = 0;
		for (size_t i = 0; i < 8; ++i) v |= static_cast<uint64_t>(src[i]) << (8u * i);
		return v;
	}

	static FILE* openBinaryFile(const char* path, const char* mode) noexcept
	{
#ifdef _MSC_VER
		FILE* f = nullptr;
		return (fopen_s(&f, path, mode) == 0) ? f : nullptr;
#else
		return fopen(path, mode);
#endif
	}

	static bool getFileSizeBytes(FILE* fp, uint64_t& outSize) noexcept
	{
#if defined(_WIN32)
		const __int64 cur = _ftelli64(fp);
		if (cur < 0) return false;
		if (_fseeki64(fp, 0, SEEK_END) != 0) return false;
		const __int64 endPos = _ftelli64(fp);
		if (endPos < 0) return false;
		if (_fseeki64(fp, cur, SEEK_SET) != 0) return false;
		outSize = static_cast<uint64_t>(endPos);
		return true;
#else
		const off_t cur = ::ftello(fp);
		if (cur < 0) return false;
		if (::fseeko(fp, 0, SEEK_END) != 0) return false;
		const off_t endPos = ::ftello(fp);
		if (endPos < 0) return false;
		if (::fseeko(fp, cur, SEEK_SET) != 0) return false;
		outSize = static_cast<uint64_t>(endPos);
		return true;
#endif
	}

	static void addProdToLimbs(
		uint64_t* posLimbs, uint64_t* negLimbs, const UDecimal<2 * L, 2 * R>& p) noexcept
	{
		uint64_t* dst = p.getSign() ? negLimbs : posLimbs;
		for (size_t i = 0; i < 2 * R; ++i)
			dst[i] += static_cast<uint64_t>(p.rightPair(2 * R - 1 - i));
		for (size_t i = 0; i < 2 * L; ++i)
			dst[2 * R + i] += static_cast<uint64_t>(p.leftPair(2 * L - 1 - i));
	}

	static WideScalar finalizeSplitLimbs(
		const uint64_t* posRaw, const uint64_t* negRaw,
		uint8_t* posNorm, uint8_t* negNorm) noexcept
	{
		constexpr size_t kProdLimbs = 2 * L + 2 * R;
		constexpr size_t kNormLimbs = kProdLimbs + 10;
		uint64_t carryP = 0, carryN = 0;
		for (size_t i = 0; i < kNormLimbs; ++i)
		{
			const uint64_t vp = ((i < kProdLimbs) ? posRaw[i] : 0ULL) + carryP;
			posNorm[i] = static_cast<uint8_t>(vp % 100ULL);
			carryP = vp / 100ULL;
			const uint64_t vn = ((i < kProdLimbs) ? negRaw[i] : 0ULL) + carryN;
			negNorm[i] = static_cast<uint8_t>(vn % 100ULL);
			carryN = vn / 100ULL;
		}
		int cmp = 0;
		if (carryP != carryN)
		{
			cmp = (carryP > carryN) ? 1 : -1;
		}
		else
		{
			for (size_t i = kNormLimbs; i-- > 0;)
			{
				if (posNorm[i] != negNorm[i])
				{
					cmp = (posNorm[i] > negNorm[i]) ? 1 : -1;
					break;
				}
			}
		}
		WideScalar out;
		if (cmp == 0) return out;
		const bool neg = (cmp < 0);
		const uint8_t* big = neg ? negNorm : posNorm;
		const uint8_t* sml = neg ? posNorm : negNorm;
		const uint64_t bigCarry = neg ? carryN : carryP;
		const uint64_t smlCarry = neg ? carryP : carryN;
		uint64_t borrow = 0;
		constexpr size_t kWideTotal = WIDE_L + WIDE_R;
		bool sat = false;
		// Reuse posNorm as diff buffer (safe: read big[i], sml[i] before writing diff[i]).
		uint8_t* diffNorm = posNorm;
		for (size_t i = 0; i < kNormLimbs; ++i)
		{
			int d = static_cast<int>(big[i]) - static_cast<int>(sml[i]) - static_cast<int>(borrow);
			if (d < 0) { d += 100; borrow = 1; }
			else { borrow = 0; }
			diffNorm[i] = static_cast<uint8_t>(d);
		}
		if (bigCarry - smlCarry > borrow) sat = true;
		for (size_t i = kWideTotal; i < kNormLimbs; ++i)
			if (diffNorm[i] != 0u) { sat = true; break; }
		if (sat)
		{
			for (size_t i = 0; i < WIDE_L; ++i) out.setLeftPair(i, 99u);
			for (size_t i = 0; i < WIDE_R; ++i) out.setRightPair(i, 99u);
		}
		else
		{
			for (size_t i = 0; i < WIDE_R; ++i)
				out.setRightPair(WIDE_R - 1 - i, (i < kNormLimbs) ? diffNorm[i] : 0u);
			for (size_t i = 0; i < WIDE_L; ++i)
				out.setLeftPair(WIDE_L - 1 - i, (WIDE_R + i < kNormLimbs) ? diffNorm[WIDE_R + i] : 0u);
		}
		out.setSignRaw(neg);
		return out;
	}

	[[nodiscard]] bool saveBinary(const char* path) const noexcept
	{
		static_assert(sizeof(bool) == 1, "UMatrix binary format requires sizeof(bool) == 1");
		static_assert(sizeof(Scalar) == L + R + 1, "UMatrix binary format requires packed Scalar layout");
		static_assert(u_is_trivially_copyable<Scalar>::value, "UMatrix binary format requires trivially copyable Scalar");
		if (path == nullptr || path[0] == '\0') return false;
		try
		{
			constexpr size_t kElemBytes = L + R + 1;
			constexpr size_t kHeaderMetaBytes = 40;
			constexpr size_t kHeaderTotalBytes = 48;
			uint8_t hdr[kHeaderTotalBytes]{};
			hdr[0] = 'U'; hdr[1] = 'M'; hdr[2] = 'A'; hdr[3] = 'T';
			writeLeU32(hdr + 4, 1u);
			writeLeU64(hdr + 8, static_cast<uint64_t>(L));
			writeLeU64(hdr + 16, static_cast<uint64_t>(R));
			writeLeU64(hdr + 24, static_cast<uint64_t>(rows_));
			writeLeU64(hdr + 32, static_cast<uint64_t>(cols_));

			// Compute canonical FNV-1a 64-bit checksum over header metadata + explicit element bytes.
			uint64_t hash = fnv1a64Update(14695981039346656037ULL, hdr, kHeaderMetaBytes);
			UVector<uint8_t> elemBuf(kElemBytes);
			for (size_t idx = 0; idx < data_.size(); ++idx)
			{
				const Scalar& v = data_[idx];
				for (size_t i = 0; i < L; ++i) elemBuf[i] = v.leftPair(i);
				for (size_t i = 0; i < R; ++i) elemBuf[L + i] = v.rightPair(i);
				elemBuf[L + R] = static_cast<uint8_t>((v.getSign() && !v.isZero()) ? 1u : 0u);
				hash = fnv1a64Update(hash, elemBuf.data(), kElemBytes);
			}
			writeLeU64(hdr + kHeaderMetaBytes, hash);

			UVector<char> tmpPath;
			bool tmpCreated = false;
			try
			{
				static std::atomic<uint64_t> tmpSeq{ 0u };
				const uint64_t seq = tmpSeq.fetch_add(1u, std::memory_order_relaxed);
#if defined(_WIN32)
				const unsigned long pid = static_cast<unsigned long>(GetCurrentProcessId());
#else
				const unsigned long pid = static_cast<unsigned long>(::getpid());
#endif
				char suffix[64];
				const int sufLen = snprintf(suffix, sizeof(suffix), ".tmp.%lu.%llu", pid, static_cast<unsigned long long>(seq));
				if (sufLen <= 0 || static_cast<size_t>(sufLen) >= sizeof(suffix)) return false;
				const size_t pathLen = strlen(path);
				tmpPath.resize(pathLen + static_cast<size_t>(sufLen) + 1u);
				UMemory::copyBytes(tmpPath.data(), path, pathLen);
				UMemory::copyBytes(tmpPath.data() + pathLen, suffix, static_cast<size_t>(sufLen) + 1u);
				umat_detail::UFileGuard fp(openBinaryFile(tmpPath.data(), "wb"));
				if (!fp) return false;
				tmpCreated = true;
				bool ok = (fwrite(hdr, 1, kHeaderTotalBytes, fp.get()) == kHeaderTotalBytes);
				constexpr size_t kChunkTargetBytes = 65536u;
				const size_t chunkElems = (kElemBytes < kChunkTargetBytes) ? (kChunkTargetBytes / kElemBytes) : 1u;
				UVector<uint8_t> ioBuf(chunkElems * kElemBytes);
				size_t buffered = 0u;
				for (size_t idx = 0; ok && idx < data_.size(); ++idx)
				{
					const Scalar& v = data_[idx];
					uint8_t* dst = ioBuf.data() + buffered * kElemBytes;
					for (size_t i = 0; i < L; ++i) dst[i] = v.leftPair(i);
					for (size_t i = 0; i < R; ++i) dst[L + i] = v.rightPair(i);
					dst[L + R] = static_cast<uint8_t>((v.getSign() && !v.isZero()) ? 1u : 0u);
					++buffered;
					if (buffered == chunkElems)
					{
						const size_t bytes = buffered * kElemBytes;
						ok = (fwrite(ioBuf.data(), 1, bytes, fp.get()) == bytes);
						buffered = 0u;
					}
				}
				if (ok && buffered > 0u)
				{
					const size_t bytes = buffered * kElemBytes;
					ok = (fwrite(ioBuf.data(), 1, bytes, fp.get()) == bytes);
				}
				if (ok && fflush(fp.get()) != 0) ok = false;
#if defined(_WIN32) && !defined(__CUDA_ARCH__)
				if (ok)
				{
					const int fd = _fileno(fp.get());
					if (fd < 0 || _commit(fd) != 0) ok = false;
				}
#elif !defined(__CUDA_ARCH__)
				if (ok)
				{
					const int fd = ::fileno(fp.get());
					if (fd < 0 || ::fsync(fd) != 0) ok = false;
				}
#endif
				FILE* rawFp = fp.release();
				if (fclose(rawFp) != 0) ok = false;
				if (!ok)
				{
					remove(tmpPath.data());
					return false;
				}
#if defined(_WIN32)
				if (MoveFileExA(tmpPath.data(), path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) == 0)
				{
					remove(tmpPath.data());
					return false;
				}
#else
				if (rename(tmpPath.data(), path) != 0)
				{
					remove(tmpPath.data());
					return false;
				}
#if !defined(__CUDA_ARCH__)
				{
					const char* lastSlash = strrchr(path, '/');
					UVector<char> dirBuf;
					const char* dirCStr = ".";
					if (lastSlash != nullptr)
					{
						if (lastSlash == path)
						{
							dirCStr = "/";
						}
						else
						{
							const size_t dlen = static_cast<size_t>(lastSlash - path);
							dirBuf.resize(dlen + 1u);
							UMemory::copyBytes(dirBuf.data(), path, dlen);
							dirBuf[dlen] = '\0';
							dirCStr = dirBuf.data();
						}
					}
					const int dirFd = ::open(dirCStr, O_RDONLY);
					if (dirFd >= 0)
					{
						(void)::fsync(dirFd);
						::close(dirFd);
					}
				}
#endif
#endif
				return true;
			}
			catch (...)
			{
				if (tmpCreated && !tmpPath.empty()) remove(tmpPath.data());
				return false;
			}
		}
		catch (...)
		{
			return false;
		}
	}

	[[nodiscard]] bool loadBinary(const char* path)
	{
		static_assert(sizeof(bool) == 1, "UMatrix binary format requires sizeof(bool) == 1");
		static_assert(sizeof(Scalar) == L + R + 1, "UMatrix binary format requires packed Scalar layout");
		static_assert(u_is_trivially_copyable<Scalar>::value, "UMatrix binary format requires trivially copyable Scalar");
		if (path == nullptr || path[0] == '\0') return false;
		constexpr size_t kElemBytes = L + R + 1;
		constexpr size_t kHeaderMetaBytes = 40;
		constexpr size_t kHeaderTotalBytes = 48;
		umat_detail::UFileGuard fp(openBinaryFile(path, "rb"));
		if (!fp) return false;
		uint8_t hdr[kHeaderTotalBytes]{};
		if (fread(hdr, 1, kHeaderTotalBytes, fp.get()) != kHeaderTotalBytes) return false;
		if (hdr[0] != 'U' || hdr[1] != 'M' || hdr[2] != 'A' || hdr[3] != 'T') return false;
		if (readLeU32(hdr + 4) != 1u) return false;
		if (readLeU64(hdr + 8) != static_cast<uint64_t>(L)) return false;
		if (readLeU64(hdr + 16) != static_cast<uint64_t>(R)) return false;
		const uint64_t hdrRows = readLeU64(hdr + 24);
		const uint64_t hdrCols = readLeU64(hdr + 32);
		const uint64_t expectedSum = readLeU64(hdr + kHeaderMetaBytes);
		if (hdrRows > static_cast<uint64_t>(SIZE_MAX) ||
			hdrCols > static_cast<uint64_t>(SIZE_MAX))
			return false;
		const size_t newRows = static_cast<size_t>(hdrRows);
		const size_t newCols = static_cast<size_t>(hdrCols);
		size_t count = 0;
		try { count = checkedProduct(newRows, newCols); }
		catch (const std::length_error&) { return false; }
		if (count > SIZE_MAX / kElemBytes) return false;
		const size_t payloadBytes = count * kElemBytes;

		// Verify exact file size BEFORE allocating payload buffer.
		uint64_t fileSize = 0;
		if (!getFileSizeBytes(fp.get(), fileSize)) return false;
		if (fileSize < static_cast<uint64_t>(kHeaderTotalBytes)) return false;
		if (fileSize - static_cast<uint64_t>(kHeaderTotalBytes) != static_cast<uint64_t>(payloadBytes))
			return false;

		UVector<uint8_t> buf(payloadBytes);
		if (payloadBytes > 0 && fread(buf.data(), 1, payloadBytes, fp.get()) != payloadBytes)
			return false;
		uint8_t extra = 0;
		const bool exactEof = (fread(&extra, 1, 1, fp.get()) == 0) && (feof(fp.get()) != 0);
		FILE* rawFp = fp.release();
		const bool closeOk = (fclose(rawFp) == 0);
		if (!exactEof || !closeOk) return false;

		uint64_t actualSum = fnv1a64Update(14695981039346656037ULL, hdr, kHeaderMetaBytes);
		if (payloadBytes > 0) actualSum = fnv1a64Update(actualSum, buf.data(), payloadBytes);
		if (actualSum != expectedSum) return false;

		// Validate every element invariant before populating Scalar storage.
		UVector<Scalar> next(count);
		for (size_t idx = 0; idx < count; ++idx)
		{
			const uint8_t* e = buf.data() + idx * kElemBytes;
			bool allZero = true;
			Scalar val;
			for (size_t i = 0; i < L; ++i)
			{
				if (e[i] > 99u) return false;
				if (e[i] != 0u) allZero = false;
				val.setLeftPair(i, e[i]);
			}
			for (size_t i = 0; i < R; ++i)
			{
				if (e[L + i] > 99u) return false;
				if (e[L + i] != 0u) allZero = false;
				val.setRightPair(i, e[L + i]);
			}
			const uint8_t signByte = e[L + R];
			if (signByte > 1u) return false;
			if (signByte == 1u && allZero) return false;
			val.setSignRaw(signByte != 0u);
			next[idx] = val;
		}
		rows_ = newRows;
		cols_ = newCols;
		data_.swap(next);
		return true;
	}

#endif  // __CUDA_ARCH__

	// Convert UMatrix<2, 2> into a 64-byte-aligned 4-byte int32_t tick matrix
	// (optionally pre-packing RHS micro-panels for zero-unpack matMulWideInto).
	template <size_t L2 = L, size_t R2 = R,
	          typename u_enable_if<L2 == 2 && R2 == 2, int>::type = 0>
	[[nodiscard]] UMatrixTick32 freeze(bool packAsRhs = true) const;
};
// 64-byte-aligned 4-byte int32_t tick storage for frozen UMatrix<2, 2> weights
// and activations (Option C + Option B):
//   - sizeof(int32_t) == 4 (20% smaller than 5-byte UDecimal<2, 2>)
//   - Every row starts on a 64-byte cache-line / AVX-512 ZMM boundary
//     (m_rowStride is a multiple of 16 int32_t with zeroed trailing pad slots)
//   - Optional pre-packed RHS micro-panels eliminate per-call allocation and
//     5-byte unpack in matMulWideInto while remaining 100% bit-identical to
//     UMatrix<2, 2>::matMulWideInto across Scalar, AVX2, and AVX-512.
#if defined(_MSC_VER)
#  pragma warning(push)
#  pragma warning(disable : 4324)
#endif
class alignas(64) UMatrixTick32
{
private:
	size_t m_rows{0};
	size_t m_cols{0};
	size_t m_rowStride{0};
	umat_detail::AlignedInt32Buf m_ticks{};
	umat_detail::AlignedInt32Buf m_bPanels{};
	size_t m_bPanelWidth{0};

	static size_t computeRowStride(size_t cols)
	{
		if (cols == 0) return 0;
		if (cols > SIZE_MAX - 15u)
			throw std::length_error("UMatrixTick32: row stride overflows size_t");
		return (cols + 15u) & ~size_t{15u};
	}

	static int32_t clampTick(int32_t t) noexcept
	{
		if (t > umat_detail::UMAT_UDEC2_MAX_TICK) return umat_detail::UMAT_UDEC2_MAX_TICK;
		if (t < umat_detail::UMAT_UDEC2_MIN_TICK) return umat_detail::UMAT_UDEC2_MIN_TICK;
		return t;
	}

public:
	UMatrixTick32() = default;

	UMatrixTick32(size_t rows, size_t cols)
		: m_rows(rows)
		, m_cols(cols)
		, m_rowStride(computeRowStride(cols))
		, m_ticks(umat_detail::checked_product(rows, m_rowStride))
	{
		const size_t total = m_ticks.count;
		if (total > 0)
			UMemory::zeroBytes(m_ticks.data(), total * sizeof(int32_t));
	}

	UMatrixTick32(const UMatrixTick32& other)
		: m_rows(other.m_rows)
		, m_cols(other.m_cols)
		, m_rowStride(other.m_rowStride)
		, m_ticks(other.m_ticks.count)
		, m_bPanels(other.m_bPanels.count)
		, m_bPanelWidth(other.m_bPanelWidth)
	{
		if (m_ticks.count > 0)
			UMemory::copyBytes(m_ticks.data(), other.m_ticks.data(), m_ticks.count * sizeof(int32_t));
		if (m_bPanels.count > 0)
			UMemory::copyBytes(m_bPanels.data(), other.m_bPanels.data(), m_bPanels.count * sizeof(int32_t));
	}

	UMatrixTick32& operator=(const UMatrixTick32& other)
	{
		if (this != &other)
		{
			UMatrixTick32 tmp(other);
			*this = u_move(tmp);
		}
		return *this;
	}

	UMatrixTick32(UMatrixTick32&& other) noexcept
		: m_rows(other.m_rows)
		, m_cols(other.m_cols)
		, m_rowStride(other.m_rowStride)
		, m_ticks(u_move(other.m_ticks))
		, m_bPanels(u_move(other.m_bPanels))
		, m_bPanelWidth(other.m_bPanelWidth)
	{
		other.m_rows = 0;
		other.m_cols = 0;
		other.m_rowStride = 0;
		other.m_bPanelWidth = 0;
	}

	UMatrixTick32& operator=(UMatrixTick32&& other) noexcept
	{
		if (this != &other)
		{
			m_rows = other.m_rows;
			m_cols = other.m_cols;
			m_rowStride = other.m_rowStride;
			m_ticks = u_move(other.m_ticks);
			m_bPanels = u_move(other.m_bPanels);
			m_bPanelWidth = other.m_bPanelWidth;
			other.m_rows = 0;
			other.m_cols = 0;
			other.m_rowStride = 0;
			other.m_bPanelWidth = 0;
		}
		return *this;
	}

	[[nodiscard]] static UMatrixTick32 fromMatrix(
		const UMatrix<2, 2>& src, bool packAsRhs = false)
	{
		const size_t R = src.rows();
		const size_t C = src.cols();
		UMatrixTick32 out(R, C);
		if (R > 0 && C > 0)
		{
			const UDecimal<2, 2>* srcData = src.data();
#if UMAT_HAS_AVX512
			const bool useAvx512 = (udec_effective_backend() == UDecBackend::Avx512);
#endif
			for (size_t r = 0; r < R; ++r)
			{
				const UDecimal<2, 2>* srcRow = srcData + r * C;
				int32_t* dstRow = out.m_ticks.data() + r * out.m_rowStride;
#if UMAT_HAS_AVX512
				if (useAvx512)
				{
					umat_detail::umat_unpack_udec2_avx512(srcRow, dstRow, C);
				}
				else
#endif
				{
					for (size_t c = 0; c < C; ++c)
						dstRow[c] = umat_detail::udec2_to_tick32_scalar(srcRow[c]);
				}
			}
		}
		if (packAsRhs) out.packForRhs();
		return out;
	}

	[[nodiscard]] UMatrix<2, 2> toMatrix() const
	{
		UMatrix<2, 2> out(m_rows, m_cols);
		if (m_rows > 0 && m_cols > 0)
		{
			UDecimal<2, 2>* dstData = out.data();
			for (size_t r = 0; r < m_rows; ++r)
			{
				const int32_t* srcRow = rowPtr(r);
				UDecimal<2, 2>* dstRow = dstData + r * m_cols;
				for (size_t c = 0; c < m_cols; ++c)
					dstRow[c] = umat_detail::udec2_from_tick32_scalar(srcRow[c]);
			}
		}
		return out;
	}

	[[nodiscard]] size_t rows() const noexcept { return m_rows; }
	[[nodiscard]] size_t cols() const noexcept { return m_cols; }
	[[nodiscard]] size_t rowStride() const noexcept { return m_rowStride; }
	[[nodiscard]] bool empty() const noexcept { return m_rows == 0 || m_cols == 0; }
	[[nodiscard]] size_t size() const noexcept { return m_rows * m_cols; }

	// Drops any pre-packed RHS panels so later edits through mutable pointers cannot leave them stale.
	void invalidateRhsCache() noexcept
	{
		m_bPanels = umat_detail::AlignedInt32Buf{};
		m_bPanelWidth = 0;
	}

	// Mutable access: invalidates pre-packed RHS panels; call packForRhs() again after bulk edits to restore zero-allocation packing.
	// Mutable access invalidates packed RHS panels; use the const overload for read-only access.
	[[nodiscard]] int32_t* data() noexcept { invalidateRhsCache(); return m_ticks.data(); }
	[[nodiscard]] const int32_t* data() const noexcept { return m_ticks.data(); }

	// Mutable access: invalidates pre-packed RHS panels; call packForRhs() again after bulk edits to restore zero-allocation packing.
	// Mutable access invalidates packed RHS panels; use the const overload for read-only access.
	[[nodiscard]] int32_t* rowPtr(size_t r) noexcept { invalidateRhsCache(); return m_ticks.data() + r * m_rowStride; }
	[[nodiscard]] const int32_t* rowPtr(size_t r) const noexcept { return m_ticks.data() + r * m_rowStride; }

	[[nodiscard]] int32_t tickAt(size_t r, size_t c) const noexcept
	{
		return m_ticks.data()[r * m_rowStride + c];
	}

	[[nodiscard]] int32_t at(size_t r, size_t c) const
	{
		if (r >= m_rows || c >= m_cols)
			throw std::out_of_range("UMatrixTick32::at: index out of range");
		return m_ticks.data()[r * m_rowStride + c];
	}

	[[nodiscard]] UDecimal<2, 2> getDecimal(size_t r, size_t c) const
	{
		return umat_detail::udec2_from_tick32_scalar(at(r, c));
	}

	void setTick(size_t r, size_t c, int32_t tick)
	{
		if (r >= m_rows || c >= m_cols)
			throw std::out_of_range("UMatrixTick32::setTick: index out of range");
		m_ticks.data()[r * m_rowStride + c] = clampTick(tick);
		invalidateRhsCache();
	}

	void setDecimal(size_t r, size_t c, const UDecimal<2, 2>& v)
	{
		setTick(r, c, umat_detail::udec2_to_tick32_scalar(v));
	}

	void packForRhs()
	{
		if (m_rows == 0 || m_cols == 0)
		{
			invalidateRhsCache();
			return;
		}
#if !defined(__CUDA_ARCH__)
		const UDecBackend eff = udec_effective_backend();
#else
		const int eff = 0;
#endif
		size_t pw = 0;
#if UMAT_HAS_AVX512
		if (eff == UDecBackend::Avx512) pw = 16;
#endif
#if UMAT_HAS_AVX2
		if (pw == 0 && eff == UDecBackend::Avx2) pw = 8;
#endif
#if UMAT_HAS_AVX
		if (pw == 0 && eff == UDecBackend::Avx) pw = 4;
#endif
#if UMAT_HAS_SSE42
		if (pw == 0 && eff == UDecBackend::Sse42) pw = 4;
#endif
		(void)eff;
		if (pw == 0)
		{
			invalidateRhsCache();
			return;
		}
		umat_detail::pack_tick_panels(m_ticks.data(), m_rows, m_cols, m_rowStride, pw, m_bPanels);
		m_bPanelWidth = pw;
	}

	[[nodiscard]] bool isPackedForRhs() const noexcept
	{
		return m_bPanelWidth != 0 && m_bPanels.data() != nullptr;
	}

	[[nodiscard]] size_t packedPanelWidth() const noexcept { return m_bPanelWidth; }

	[[nodiscard]] size_t packedPaddedCols() const noexcept
	{
		if (m_bPanelWidth == 0 || m_cols == 0) return 0;
		return ((m_cols + m_bPanelWidth - 1) / m_bPanelWidth) * m_bPanelWidth;
	}

	[[nodiscard]] const int32_t* bPanelsData() const noexcept { return m_bPanels.data(); }

	static void matMulWideInto(
		const UMatrixTick32& a, const UMatrixTick32& b, UMatrix<6, 4>& out)
	{
		if (a.m_cols != b.m_rows || out.rows() != a.m_rows || out.cols() != b.m_cols)
			throw std::invalid_argument("UMatrixTick32::matMulWideInto: dimension mismatch");
		umat_detail::umat_tick32_matmul_wide_dispatch(
			a.m_ticks.data(), a.m_rowStride,
			b.m_ticks.data(), b.m_rowStride,
			b.m_bPanels.data(), b.m_bPanelWidth,
			out.data(), a.m_rows, a.m_cols, b.m_cols);
	}

	static void matMulWideInto(
		const UMatrix<2, 2>& a, const UMatrixTick32& b, UMatrix<6, 4>& out)
	{
		if (a.cols() != b.m_rows || out.rows() != a.rows() || out.cols() != b.m_cols)
			throw std::invalid_argument("UMatrixTick32::matMulWideInto: dimension mismatch");
		const size_t M = a.rows();
		const size_t K = a.cols();
		const size_t N = b.m_cols;
		if (M == 0 || N == 0) return;
		if (K == 0)
		{
			const UDecimal<6, 4> zero{};
			UAlgorithm::fill(out.data(), out.data() + umat_detail::checked_product(M, N), zero);
			return;
		}
		const size_t aSize = umat_detail::checked_product(M, K);
		umat_detail::AlignedInt32Buf aTicks(aSize);
#if UMAT_HAS_AVX512
		if (udec_effective_backend() == UDecBackend::Avx512)
		{
			umat_detail::umat_unpack_udec2_avx512(a.data(), aTicks.data(), aSize);
		}
		else
#endif
		{
			const UDecimal<2, 2>* src = a.data();
			int32_t* dst = aTicks.data();
			for (size_t idx = 0; idx < aSize; ++idx)
				dst[idx] = umat_detail::udec2_to_tick32_scalar(src[idx]);
		}
		umat_detail::umat_tick32_matmul_wide_dispatch(
			aTicks.data(), K,
			b.m_ticks.data(), b.m_rowStride,
			b.m_bPanels.data(), b.m_bPanelWidth,
			out.data(), M, K, N);
	}

	static void matVecWideInto(
		const UMatrixTick32& a, const int32_t* xTicks, size_t xLen, UMatrix<6, 4>& out)
	{
		if (xLen != a.m_cols || out.rows() != a.m_rows || out.cols() != 1)
			throw std::invalid_argument("UMatrixTick32::matVecWideInto: dimension mismatch");
		if (xLen > 0 && xTicks == nullptr)
			throw std::invalid_argument("UMatrixTick32::matVecWideInto: null xTicks");
		if (a.m_rows == 0) return;
		UDecimal<6, 4>* outData = out.data();
		if (xLen == 0)
		{
			const UDecimal<6, 4> zero{};
			UAlgorithm::fill(outData, outData + a.m_rows, zero);
			return;
		}
		constexpr size_t kFold = 512;
		for (size_t r = 0; r < a.m_rows; ++r)
		{
			const int32_t* row = a.rowPtr(r);
			uint64_t posHi = 0, posLo = 0, negHi = 0, negLo = 0;
			for (size_t k0 = 0; k0 < xLen; k0 += kFold)
			{
				const size_t kEnd = (k0 + kFold < xLen) ? (k0 + kFold) : xLen;
				int64_t acc = 0;
				for (size_t c = k0; c < kEnd; ++c)
					acc += static_cast<int64_t>(row[c]) * static_cast<int64_t>(xTicks[c]);
				if (acc > 0) umat_detail::add_u128(posHi, posLo, static_cast<uint64_t>(acc));
				else if (acc < 0) umat_detail::add_u128(negHi, negLo, 0ULL - static_cast<uint64_t>(acc));
			}
			outData[r] = umat_detail::u128_signed_to_wide64(posHi, posLo, negHi, negLo);
		}
	}

	static void matVecWideInto(
		const UMatrixTick32& a, const UMatrixTick32& x, UMatrix<6, 4>& out)
	{
		if (x.m_rows != a.m_cols || x.m_cols != 1 || out.rows() != a.m_rows || out.cols() != 1)
			throw std::invalid_argument("UMatrixTick32::matVecWideInto: dimension mismatch");
		if (a.m_rows == 0) return;
		if (x.m_rows == 0)
		{
			const UDecimal<6, 4> zero{};
			UAlgorithm::fill(out.data(), out.data() + a.m_rows, zero);
			return;
		}
		umat_detail::AlignedInt32Buf xContig(x.m_rows);
		int32_t* xp = xContig.data();
		for (size_t c = 0; c < x.m_rows; ++c)
			xp[c] = x.tickAt(c, 0);
		matVecWideInto(a, xp, x.m_rows, out);
	}
};
#if defined(_MSC_VER)
#  pragma warning(pop)
#endif

template <size_t L, size_t R>
template <size_t L2, size_t R2, typename u_enable_if<L2 == 2 && R2 == 2, int>::type>
inline UMatrixTick32 UMatrix<L, R>::freeze(bool packAsRhs) const
{
	return UMatrixTick32::fromMatrix(*this, packAsRhs);
}

#ifdef UMAT_HAS_AVX512
#  undef UMAT_HAS_AVX512
#endif
#ifdef UMAT_AVX512_ATTR
#  undef UMAT_AVX512_ATTR
#endif
#ifdef UMAT_HAS_AVX2
#  undef UMAT_HAS_AVX2
#endif
#ifdef UMAT_AVX2_ATTR
#  undef UMAT_AVX2_ATTR
#endif
#ifdef UMAT_HAS_AVX
#  undef UMAT_HAS_AVX
#endif
#ifdef UMAT_AVX_ATTR
#  undef UMAT_AVX_ATTR
#endif
#ifdef UMAT_HAS_SSE42
#  undef UMAT_HAS_SSE42
#endif
#ifdef UMAT_SSE42_ATTR
#  undef UMAT_SSE42_ATTR
#endif

#endif  // UDECIMAL_INCLUDE_UMATRIX_H_
