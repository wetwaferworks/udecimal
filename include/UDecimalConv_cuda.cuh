// UDecimalConv_cuda.cuh
// CUDA inline PTX bit-exact format converter for UDecimal<2, 2>.
// Computes exact FP64 bits via PTX div.rn.f64, then rounds directly from
// 64-bit IEEE-754 binary64 integer bits to BF16 and FP16 with ZERO FP32
// intermediate (0 double-rounding across all 199,999,999 UDecimal<2,2> values).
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
// Credits:
//   - Idea: Jaydee Wetwork (direct integer bit-level packing, zero double-rounding)
//   - Inline PTX batch converter: Master Chief
//   - Direct 64-bit integer FP64->BF16/FP16 upgrade (0 double-rounding): Cortana

#ifndef UDECIMAL_INCLUDE_UDECIMAL_CONV_CUDA_CUH_
#define UDECIMAL_INCLUDE_UDECIMAL_CONV_CUDA_CUH_

#include "UDecimal.h"

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#  define UDEC_CC_HD __host__ __device__
#else
#  define UDEC_CC_HD
#endif

namespace udec_conv_cuda {

inline constexpr int32_t UDEC2_MAX_TICK = 99999999;
inline constexpr int32_t UDEC2_MIN_TICK = -99999999;

// Direct pure-integer FP64 bits -> BF16 bits (single-rounded RNE, zero FP32 intermediate).
// Host-callable for CPU qualification testing and device-callable inside PTX kernels.
UDEC_CC_HD inline uint16_t fp64_bits_to_bf16_bits_direct(uint64_t f64) noexcept {
	const uint16_t sign = static_cast<uint16_t>((f64 >> 48) & 0x8000u);
	const uint64_t abs_d = f64 & 0x7FFFFFFFFFFFFFFFULL;
	const uint32_t expField = static_cast<uint32_t>((abs_d >> 52) & 0x7FFu);
	const uint64_t mant = abs_d & 0x000FFFFFFFFFFFFFULL;

	if (expField == 0x7FFu) {
		return static_cast<uint16_t>(sign | ((mant != 0ULL) ? 0x7FC0u : 0x7F80u));
	}
	if (abs_d == 0ULL) {
		return sign;
	}
	const int e = (expField == 0u) ? -1022 : (static_cast<int>(expField) - 1023);
	if (e >= -126 && e <= 127) {
		const uint64_t rb = abs_d - (uint64_t{896} << 52); // rebias 1023 -> 127
		const uint64_t lsb = (rb >> 45) & 1ULL;
		const uint64_t res = (rb + 0x00000FFFFFFFFFFFULL + lsb) >> 45;
		return static_cast<uint16_t>(sign | static_cast<uint16_t>(res));
	}
	if (e > 127) {
		return static_cast<uint16_t>(sign | 0x7F80u);
	}
	if (e < -134) {
		return sign;
	}
	// Subnormal BF16: e in [-134, -127]
	const uint64_t sig = (expField == 0u) ? mant : ((uint64_t{1} << 52) | mant);
	const int rsh = 45 + (-126 - e); // in [46, 53]
	uint64_t q = sig >> rsh;
	const uint64_t rem = sig & ((uint64_t{1} << rsh) - 1ULL);
	const uint64_t half = uint64_t{1} << (rsh - 1);
	if (rem > half || (rem == half && (q & 1ULL) != 0ULL)) ++q;
	return static_cast<uint16_t>(sign | static_cast<uint16_t>(q));
}

// Direct pure-integer FP64 bits -> FP16 bits (single-rounded RNE, zero FP32 intermediate).
UDEC_CC_HD inline uint16_t fp64_bits_to_fp16_bits_direct(uint64_t f64) noexcept {
	const uint16_t sign = static_cast<uint16_t>((f64 >> 48) & 0x8000u);
	const uint64_t abs_d = f64 & 0x7FFFFFFFFFFFFFFFULL;
	const uint32_t expField = static_cast<uint32_t>((abs_d >> 52) & 0x7FFu);
	const uint64_t mant = abs_d & 0x000FFFFFFFFFFFFFULL;

	if (expField == 0x7FFu) {
		return static_cast<uint16_t>(sign | ((mant != 0ULL) ? 0x7E00u : 0x7C00u));
	}
	if (abs_d == 0ULL) {
		return sign;
	}
	const int e = (expField == 0u) ? -1022 : (static_cast<int>(expField) - 1023);
	if (e >= -14 && e <= 15) {
		const uint64_t rb = abs_d - (uint64_t{1008} << 52); // rebias 1023 -> 15
		const uint64_t lsb = (rb >> 42) & 1ULL;
		const uint64_t res = (rb + 0x000001FFFFFFFFFFULL + lsb) >> 42;
		return static_cast<uint16_t>(sign | static_cast<uint16_t>(res));
	}
	if (e > 15) {
		return static_cast<uint16_t>(sign | 0x7C00u);
	}
	if (e < -25) {
		return sign;
	}
	// Subnormal FP16: e in [-25, -15]
	const uint64_t sig = (expField == 0u) ? mant : ((uint64_t{1} << 52) | mant);
	const int rsh = 42 + (-14 - e); // in [43, 53]
	uint64_t q = sig >> rsh;
	const uint64_t rem = sig & ((uint64_t{1} << rsh) - 1ULL);
	const uint64_t half = uint64_t{1} << (rsh - 1);
	if (rem > half || (rem == half && (q & 1ULL) != 0ULL)) ++q;
	return static_cast<uint16_t>(sign | static_cast<uint16_t>(q));
}

#if defined(__CUDACC__)

__device__ __forceinline__ int32_t udec2_to_tick_dev(const UDecimal<2, 2>& v) noexcept {
	const int32_t mag =
		static_cast<int32_t>(v.leftPair(0)) * 1000000 +
		static_cast<int32_t>(v.leftPair(1)) * 10000 +
		static_cast<int32_t>(v.rightPair(0)) * 100 +
		static_cast<int32_t>(v.rightPair(1));
	return (v.getSign() && mag != 0) ? -mag : mag;
}

// Inline PTX: int32 tick -> exact IEEE-754 FP64 bits (uint64_t)
__device__ __forceinline__ uint64_t tick_to_fp64_bits_ptx(int32_t tick) noexcept {
	uint64_t outBits = 0;
	asm("{\n\t"
	    ".reg .f64 d_t, d_10k, d_q;\n\t"
	    "cvt.rn.f64.s32 d_t, %1;\n\t"
	    "mov.f64        d_10k, 0d40c3880000000000;\n\t" // exact 10000.0
	    "div.rn.f64     d_q, d_t, d_10k;\n\t"
	    "mov.b64        %0, d_q;\n\t"
	    "}"
	    : "=l"(outBits)
	    : "r"(tick));
	return outBits;
}

// Inline PTX: int32 tick -> exact IEEE-754 FP32 bits (uint32_t)
__device__ __forceinline__ uint32_t tick_to_fp32_bits_ptx(int32_t tick) noexcept {
	uint32_t outBits = 0;
	asm("{\n\t"
	    ".reg .f64 d_t, d_10k, d_q;\n\t"
	    ".reg .f32 f_q;\n\t"
	    "cvt.rn.f64.s32 d_t, %1;\n\t"
	    "mov.f64        d_10k, 0d40c3880000000000;\n\t"
	    "div.rn.f64     d_q, d_t, d_10k;\n\t"
	    "cvt.rn.f32.f64 f_q, d_q;\n\t"
	    "mov.b32        %0, f_q;\n\t"
	    "}"
	    : "=r"(outBits)
	    : "r"(tick));
	return outBits;
}

// Inline PTX: int32 tick -> exact BF16 bits via direct 64-bit integer FP64 -> BF16 RNE.
// ZERO FP32 intermediate, ZERO double-rounding (matches pure-integer rational oracle bit-for-bit).
__device__ __forceinline__ uint16_t tick_to_bf16_bits_ptx(int32_t tick) noexcept {
	if (tick == 0) return 0x0000u;
	return fp64_bits_to_bf16_bits_direct(tick_to_fp64_bits_ptx(tick));
}

// Inline PTX: int32 tick -> exact FP16 bits via direct 64-bit integer FP64 -> FP16 RNE.
// ZERO FP32 intermediate, ZERO double-rounding.
__device__ __forceinline__ uint16_t tick_to_fp16_bits_ptx(int32_t tick) noexcept {
	if (tick == 0) return 0x0000u;
	return fp64_bits_to_fp16_bits_direct(tick_to_fp64_bits_ptx(tick));
}

// Pure-integer exact dyadic unpacker: FP64 bits (uint64_t) -> clamped signed UDecimal<2,2> tick.
// Matches udec_conv::detail::dyadic_to_udec2_tick bit-for-bit with ZERO double-rounding
// (e.g., 0x3f30624dd2f1a9fc -> exact tick 3, never double-rounded to 2).
__device__ __forceinline__ int32_t fp64_bits_to_tick_ptx(uint64_t bits) noexcept {
	const bool neg = ((bits >> 63) & 1u) != 0u;
	const uint32_t expField = static_cast<uint32_t>((bits >> 52) & 0x7FFu);
	const uint64_t mant = bits & ((uint64_t{1} << 52) - 1u);
	if (expField == 0x7FFu) {
		if (mant != 0u) return 0; // NaN -> 0
		return neg ? UDEC2_MIN_TICK : UDEC2_MAX_TICK;
	}
	if (expField == 0u && mant == 0u) return 0;

	const uint64_t sig = (expField == 0u) ? mant : ((uint64_t{1} << 52) | mant);
	const int exp2 = (expField == 0u) ? (1 - 1023 - 52) : (static_cast<int>(expField) - 1023 - 52);

	// Exact 128-bit product: prod = sig * 10000 (< 2^67, fits in 128 bits).
	const uint64_t prodLo = sig * 10000ULL;
	const uint64_t prodHi = __umul64hi(sig, 10000ULL);
	const int pBits = (prodHi != 0ULL) ? (127 - __clzll(static_cast<long long>(prodHi)))
	                                   : (63 - __clzll(static_cast<long long>(prodLo)));

	if (pBits + exp2 >= 27) return neg ? UDEC2_MIN_TICK : UDEC2_MAX_TICK;
	if (pBits + exp2 < -2) return 0;

	uint64_t mag = 0ULL;
	if (exp2 >= 0) {
		// pBits + exp2 < 27 guarantees prodLo << exp2 fits in 64 bits with prodHi == 0.
		mag = prodLo << exp2;
	} else {
		const int rsh = -exp2;
		if (rsh >= 127) return 0;
		uint64_t remHi = 0ULL, remLo = 0ULL;
		uint64_t halfHi = 0ULL, halfLo = 0ULL;
		if (rsh < 64) {
			mag = (prodLo >> rsh) | (prodHi << (64 - rsh));
			remLo = prodLo & ((uint64_t{1} << rsh) - 1ULL);
			halfLo = uint64_t{1} << (rsh - 1);
		} else if (rsh == 64) {
			mag = prodHi;
			remLo = prodLo;
			halfLo = uint64_t{1} << 63;
		} else {
			const int hiShift = rsh - 64;
			mag = prodHi >> hiShift;
			remLo = prodLo;
			remHi = prodHi & ((uint64_t{1} << hiShift) - 1ULL);
			halfHi = uint64_t{1} << (hiShift - 1);
		}
		const bool gtHalf = (remHi > halfHi) || (remHi == halfHi && remLo > halfLo);
		const bool eqHalf = (remHi == halfHi && remLo == halfLo);
		if (gtHalf || (eqHalf && (mag & 1ULL) != 0ULL)) ++mag;
	}

	if (mag > static_cast<uint64_t>(UDEC2_MAX_TICK)) {
		return neg ? UDEC2_MIN_TICK : UDEC2_MAX_TICK;
	}
	const int32_t t = static_cast<int32_t>(mag);
	return neg ? -t : t;
}

static __global__ void udec2_conv_batch_kernel(
	const UDecimal<2, 2>* __restrict__ in,
	uint64_t* __restrict__ outFp64,
	uint32_t* __restrict__ outFp32,
	uint16_t* __restrict__ outBf16,
	uint16_t* __restrict__ outFp16,
	size_t n)
{
	const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	     idx < n;
	     idx += stride) {
		const int32_t t = udec2_to_tick_dev(in[idx]);
		if (outFp64) outFp64[idx] = tick_to_fp64_bits_ptx(t);
		if (outFp32) outFp32[idx] = tick_to_fp32_bits_ptx(t);
		if (outBf16) outBf16[idx] = tick_to_bf16_bits_ptx(t);
		if (outFp16) outFp16[idx] = tick_to_fp16_bits_ptx(t);
	}
}

#endif // __CUDACC__

} // namespace udec_conv_cuda

#undef UDEC_CC_HD

#endif // UDECIMAL_INCLUDE_UDECIMAL_CONV_CUDA_CUH_
