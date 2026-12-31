// UDecimal_cuda.cuh
// Portable C++ CUDA device kernels for UDecimal<L, R>, zero-loss widening /
// divRem primitives, and UMatrix<L, R> (including wide-accumulator matVecWide /
// matMulWide), executing UDecimal directly on GPU via UDEC_HD methods with
// grid-stride loops, stack-scratch static_assert guards, and zero inline PTX.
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

#ifndef UDECIMAL_INCLUDE_UDECIMAL_CUDA_CUH_
#define UDECIMAL_INCLUDE_UDECIMAL_CUDA_CUH_

#include "UDecimal.h"

#include <stddef.h>
#include <stdint.h>

#if defined(__CUDACC__)
#include <cuda_runtime.h>

static constexpr int32_t UDEC2_CUDA_MAX_TICK = 99999999;
static constexpr int32_t UDEC2_CUDA_MIN_TICK = -99999999;

static __global__ void udec2_add_kernel(
	const UDecimal<2>* a, const UDecimal<2>* b, UDecimal<2>* out, size_t n)
{
	const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride)
		out[idx] = a[idx] + b[idx];
}

static __global__ void udec2_sub_kernel(
	const UDecimal<2>* a, const UDecimal<2>* b, UDecimal<2>* out, size_t n)
{
	const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride)
		out[idx] = a[idx] - b[idx];
}

static __global__ void udec2_mul_kernel(
	const UDecimal<2>* a, const UDecimal<2>* b, UDecimal<2>* out, size_t n)
{
	const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride)
		out[idx] = a[idx] * b[idx];
}

static __global__ void udec2_div_kernel(
	const UDecimal<2>* a, const UDecimal<2>* b, UDecimal<2>* out, size_t n)
{
	const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride)
		out[idx] = a[idx] / b[idx];
}

static __global__ void udec2_to_ticks_kernel(
	const UDecimal<2>* in, int32_t* out, size_t n)
{
	const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride)
	{
		const UDecimal<2>& v = in[idx];
		int32_t mag = ((static_cast<int32_t>(v.leftPair(0)) * 100
			+ static_cast<int32_t>(v.leftPair(1))) * 100
			+ static_cast<int32_t>(v.rightPair(0))) * 100
			+ static_cast<int32_t>(v.rightPair(1));
		out[idx] = (v.getSign() && mag != 0) ? -mag : mag;
	}
}

static __global__ void ticks_to_udec2_kernel(
	const int32_t* in, UDecimal<2>* out, size_t n)
{
	const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride)
	{
		int32_t t = in[idx];
		if (t > UDEC2_CUDA_MAX_TICK) t = UDEC2_CUDA_MAX_TICK;
		if (t < UDEC2_CUDA_MIN_TICK) t = UDEC2_CUDA_MIN_TICK;
		bool neg = (t < 0);
		uint32_t m = static_cast<uint32_t>(neg ? -t : t);
		uint8_t r1 = static_cast<uint8_t>(m % 100u); m /= 100u;
		uint8_t r0 = static_cast<uint8_t>(m % 100u); m /= 100u;
		uint8_t l1 = static_cast<uint8_t>(m % 100u); m /= 100u;
		uint8_t l0 = static_cast<uint8_t>(m);
		UDecimal<2> v;
		v.setLeftPair(0, l0);
		v.setLeftPair(1, l1);
		v.setRightPair(0, r0);
		v.setRightPair(1, r1);
		v.setSignRaw(neg);
		out[idx] = v;
	}
}

// ---------- Generic UMatrix<L, R> CUDA Kernels (L + R <= 2048, stack-only) ----------

template <size_t L, size_t R>
static __global__ void umatrix_add_kernel(
	const UDecimal<L, R>* a, const UDecimal<L, R>* b, UDecimal<L, R>* out, size_t n)
{
	static_assert(L + R <= udec_detail::UDEC_STACK_LIMIT_TOTAL, "CUDA kernel requires L + R <= UDEC_STACK_LIMIT_TOTAL");
	const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride)
		out[idx] = a[idx] + b[idx];
}

template <size_t L, size_t R>
static __global__ void umatrix_sub_kernel(
	const UDecimal<L, R>* a, const UDecimal<L, R>* b, UDecimal<L, R>* out, size_t n)
{
	static_assert(L + R <= udec_detail::UDEC_STACK_LIMIT_TOTAL, "CUDA kernel requires L + R <= UDEC_STACK_LIMIT_TOTAL");
	const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride)
		out[idx] = a[idx] - b[idx];
}

template <size_t L, size_t R>
static __global__ void umatrix_hadamard_kernel(
	const UDecimal<L, R>* a, const UDecimal<L, R>* b, UDecimal<L, R>* out, size_t n)
{
	static_assert(L + R <= udec_detail::UDEC_STACK_LIMIT_TOTAL, "CUDA kernel requires L + R <= UDEC_STACK_LIMIT_TOTAL");
	const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride)
		out[idx] = a[idx] * b[idx];
}

template <size_t L, size_t R>
static __global__ void umatrix_scale_kernel(
	const UDecimal<L, R>* a, UDecimal<L, R> s, UDecimal<L, R>* out, size_t n)
{
	static_assert(L + R <= udec_detail::UDEC_STACK_LIMIT_TOTAL, "CUDA kernel requires L + R <= UDEC_STACK_LIMIT_TOTAL");
	const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride)
		out[idx] = a[idx] * s;
}

template <size_t L, size_t R>
static __global__ void umatrix_matvec_kernel(
	const UDecimal<L, R>* w, const UDecimal<L, R>* x, UDecimal<L, R>* y,
	size_t rows, size_t cols)
{
	static_assert(L + R <= udec_detail::UDEC_STACK_LIMIT_TOTAL, "CUDA kernel requires L + R <= UDEC_STACK_LIMIT_TOTAL");
	const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
	for (size_t r = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < rows; r += stride)
	{
		const size_t base = r * cols;
		UDecimal<L, R> acc{};
		for (size_t c = 0; c < cols; ++c)
		{
			const UDecimal<L, R> wc = w[base + c];
			if (!wc.isZero()) acc += wc * x[c];
		}
		y[r] = acc;
	}
}

template <size_t L, size_t R>
static __global__ void umatrix_matmul_kernel(
	const UDecimal<L, R>* a, const UDecimal<L, R>* b, UDecimal<L, R>* c,
	size_t rows, size_t inner, size_t cols)
{
	static_assert(L + R <= udec_detail::UDEC_STACK_LIMIT_TOTAL, "CUDA kernel requires L + R <= UDEC_STACK_LIMIT_TOTAL");
	const size_t total = rows * cols;
	const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const size_t i = idx / cols;
		const size_t j = idx % cols;
		const size_t aBase = i * inner;
		UDecimal<L, R> acc{};
		for (size_t k = 0; k < inner; ++k)
		{
			const UDecimal<L, R> aik = a[aBase + k];
			if (!aik.isZero()) acc += aik * b[k * cols + j];
		}
		c[idx] = acc;
	}
}


// 16x16 __shared__ tiled matrix multiply preserving exact sequential k accumulation order.
// Preconditions:
//   - Launch with blockDim == (TILE, TILE).
//   - Output c must not alias input a or input b.
//   - Static shared memory 2 * TILE * TILE * sizeof(UDecimal<L, R>) must fit in 48 KiB.
template <size_t L, size_t R, int TILE = 16>
static __global__ void umatrix_matmul_tiled_kernel(
	const UDecimal<L, R>* a, const UDecimal<L, R>* b, UDecimal<L, R>* c,
	size_t rows, size_t inner, size_t cols)
{
	static_assert(TILE > 0, "umatrix_matmul_tiled_kernel requires TILE > 0");
	static_assert(L + R <= udec_detail::UDEC_STACK_LIMIT_TOTAL, "CUDA kernel requires L + R <= UDEC_STACK_LIMIT_TOTAL");
	static_assert(2 * static_cast<size_t>(TILE) * static_cast<size_t>(TILE) * sizeof(UDecimal<L, R>) <= 48 * 1024,
		"tiled matMul shared memory exceeds 48 KiB: reduce TILE or use umatrix_matmul_kernel");
	__shared__ UDecimal<L, R> As[TILE][TILE];
	__shared__ UDecimal<L, R> Bs[TILE][TILE];
	const size_t row = static_cast<size_t>(blockIdx.y) * TILE + threadIdx.y;
	const size_t col = static_cast<size_t>(blockIdx.x) * TILE + threadIdx.x;
	UDecimal<L, R> acc{};
	const size_t numTiles = (inner + static_cast<size_t>(TILE) - 1) / static_cast<size_t>(TILE);
	for (size_t t = 0; t < numTiles; ++t)
	{
		const size_t aCol = t * static_cast<size_t>(TILE) + threadIdx.x;
		const size_t bRow = t * static_cast<size_t>(TILE) + threadIdx.y;
		As[threadIdx.y][threadIdx.x] = (row < rows && aCol < inner) ? a[row * inner + aCol] : UDecimal<L, R>{};
		Bs[threadIdx.y][threadIdx.x] = (bRow < inner && col < cols) ? b[bRow * cols + col] : UDecimal<L, R>{};
		__syncthreads();
		const size_t kBase = t * static_cast<size_t>(TILE);
		const size_t kEnd = ((inner - kBase) < static_cast<size_t>(TILE)) ? (inner - kBase) : static_cast<size_t>(TILE);
		for (size_t k = 0; k < kEnd; ++k)
		{
			const UDecimal<L, R> aik = As[threadIdx.y][k];
			if (!aik.isZero()) acc += aik * Bs[k][threadIdx.x];
		}
		__syncthreads();
	}
	if (row < rows && col < cols) c[row * cols + col] = acc;
}

// ---------- Zero-Loss Widening, DivRem & Wide-Accumulator UMatrix Kernels ----------

template <size_t L, size_t R>
static __global__ void udec_add_wide_kernel(
	const UDecimal<L, R>* a, const UDecimal<L, R>* b,
	UDecimal<L + 1, R>* out, size_t n)
{
	static_assert(L + R + 1 <= udec_detail::UDEC_STACK_LIMIT_TOTAL, "CUDA kernel requires L + R + 1 <= UDEC_STACK_LIMIT_TOTAL");
	const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride)
		out[idx] = a[idx].addWide(b[idx]);
}

template <size_t L, size_t R>
static __global__ void udec_sub_wide_kernel(
	const UDecimal<L, R>* a, const UDecimal<L, R>* b,
	UDecimal<L + 1, R>* out, size_t n)
{
	static_assert(L + R + 1 <= udec_detail::UDEC_STACK_LIMIT_TOTAL, "CUDA kernel requires L + R + 1 <= UDEC_STACK_LIMIT_TOTAL");
	const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride)
		out[idx] = a[idx].subWide(b[idx]);
}

template <size_t L, size_t R>
static __global__ void udec_mul_wide_kernel(
	const UDecimal<L, R>* a, const UDecimal<L, R>* b,
	UDecimal<2 * L, 2 * R>* out, size_t n)
{
	static_assert(2 * (L + R) <= udec_detail::UDEC_STACK_LIMIT_TOTAL, "CUDA kernel requires 2*(L+R) <= UDEC_STACK_LIMIT_TOTAL");
	const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride)
		out[idx] = a[idx].mulWide(b[idx]);
}

template <size_t L, size_t R>
static __global__ void udec_div_rem_kernel(
	const UDecimal<L, R>* a, const UDecimal<L, R>* b,
	typename UDecimal<L, R>::DivRemResult* out, uint8_t* idOk, size_t n)
{
	static_assert(2 * (L + R) <= udec_detail::UDEC_STACK_LIMIT_TOTAL, "CUDA kernel requires 2*(L+R) <= UDEC_STACK_LIMIT_TOTAL");
	const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride)
	{
		typename UDecimal<L, R>::DivRemResult dr = a[idx].divRem(b[idx]);
		out[idx] = dr;
		if (idOk != nullptr)
		{
			if (!dr.divByZero && !dr.saturated)
			{
				UDecimal<2 * L, 2 * R> recon = dr.quotient.mulWide(b[idx]) + dr.remainder;
				idOk[idx] = (recon == a[idx].template widen<2 * L, 2 * R>()) ? 1u : 0u;
			}
			else
			{
				idOk[idx] = 1u;
			}
		}
	}
}

// Non-saturating split base-100 limb accumulators for the generic wide kernels,
// matching the CPU UMatrix generic path: positive and negative products are summed
// separately in uint64_t limbs, then normalized, subtracted, and clamped once.
// Each product limb is at most 99, so a limb sum stays below 2^64 for K up to ~1.8e17.
template <size_t L, size_t R>
static __host__ __device__ inline void wide_split_add_product(
	uint64_t* posLimbs, uint64_t* negLimbs, const UDecimal<2 * L, 2 * R>& p) noexcept
{
	uint64_t* dst = p.getSign() ? negLimbs : posLimbs;
	for (size_t i = 0; i < 2 * R; ++i)
		dst[i] += static_cast<uint64_t>(p.rightPair(2 * R - 1 - i));
	for (size_t i = 0; i < 2 * L; ++i)
		dst[2 * R + i] += static_cast<uint64_t>(p.leftPair(2 * L - 1 - i));
}

template <size_t L, size_t R>
static __host__ __device__ inline UDecimal<2 * L + 2, 2 * R> wide_split_finalize(
	const uint64_t* posRaw, const uint64_t* negRaw) noexcept
{
	constexpr size_t kProdLimbs = 2 * L + 2 * R;
	constexpr size_t kNormLimbs = kProdLimbs + 10;
	constexpr size_t kWideL = 2 * L + 2;
	constexpr size_t kWideR = 2 * R;
	constexpr size_t kWideTotal = kWideL + kWideR;
	uint8_t posNorm[kNormLimbs];
	uint8_t negNorm[kNormLimbs];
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
	UDecimal<kWideL, kWideR> out;
	if (cmp == 0) return out;
	const bool neg = (cmp < 0);
	const uint8_t* big = neg ? negNorm : posNorm;
	const uint8_t* sml = neg ? posNorm : negNorm;
	const uint64_t bigCarry = neg ? carryN : carryP;
	const uint64_t smlCarry = neg ? carryP : carryN;
	uint64_t borrow = 0;
	bool sat = false;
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
		for (size_t i = 0; i < kWideL; ++i) out.setLeftPair(i, 99u);
		for (size_t i = 0; i < kWideR; ++i) out.setRightPair(i, 99u);
	}
	else
	{
		for (size_t i = 0; i < kWideR; ++i)
			out.setRightPair(kWideR - 1 - i, diffNorm[i]);
		for (size_t i = 0; i < kWideL; ++i)
			out.setLeftPair(kWideL - 1 - i, (kWideR + i < kNormLimbs) ? diffNorm[kWideR + i] : 0u);
	}
	out.setSignRaw(neg);
	return out;
}

template <size_t L, size_t R>
static __global__ void umatrix_matvec_wide_kernel(
	const UDecimal<L, R>* w, const UDecimal<L, R>* x,
	UDecimal<2 * L + 2, 2 * R>* y,
	size_t rows, size_t cols)
{
	static_assert(2 * (L + R) + 2 <= udec_detail::UDEC_STACK_LIMIT_TOTAL, "CUDA kernel requires 2*(L+R)+2 <= UDEC_STACK_LIMIT_TOTAL");
	constexpr size_t kProdLimbs = 2 * L + 2 * R;
	const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
	for (size_t r = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < rows; r += stride)
	{
		const size_t base = r * cols;
		uint64_t pos[kProdLimbs];
		uint64_t neg[kProdLimbs];
		for (size_t i = 0; i < kProdLimbs; ++i) { pos[i] = 0ULL; neg[i] = 0ULL; }
		for (size_t c = 0; c < cols; ++c)
		{
			const UDecimal<L, R> wc = w[base + c];
			if (wc.isZero()) continue;
			const UDecimal<L, R> xc = x[c];
			if (xc.isZero()) continue;
			wide_split_add_product<L, R>(pos, neg, wc.mulWide(xc));
		}
		y[r] = wide_split_finalize<L, R>(pos, neg);
	}
}

template <size_t L, size_t R>
static __global__ void umatrix_matmul_wide_kernel(
	const UDecimal<L, R>* a, const UDecimal<L, R>* b,
	UDecimal<2 * L + 2, 2 * R>* c,
	size_t rows, size_t inner, size_t cols)
{
	static_assert(2 * (L + R) + 2 <= udec_detail::UDEC_STACK_LIMIT_TOTAL, "CUDA kernel requires 2*(L+R)+2 <= UDEC_STACK_LIMIT_TOTAL");
	constexpr size_t kProdLimbs = 2 * L + 2 * R;
	const size_t total = rows * cols;
	const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const size_t i = idx / cols;
		const size_t j = idx % cols;
		const size_t aBase = i * inner;
		uint64_t pos[kProdLimbs];
		uint64_t neg[kProdLimbs];
		for (size_t k = 0; k < kProdLimbs; ++k) { pos[k] = 0ULL; neg[k] = 0ULL; }
		for (size_t k = 0; k < inner; ++k)
		{
			const UDecimal<L, R> aik = a[aBase + k];
			if (aik.isZero()) continue;
			const UDecimal<L, R> bkj = b[k * cols + j];
			if (bkj.isZero()) continue;
			wide_split_add_product<L, R>(pos, neg, aik.mulWide(bkj));
		}
		c[idx] = wide_split_finalize<L, R>(pos, neg);
	}
}

#endif  // __CUDACC__

// ---------- Seven: PTX u128 Deferred-Saturation Wide Accumulators ----------
// Host+device safe 128-bit positive/negative accumulators (eliminates early
// saturation drift vs AVX-512 on large inner dimensions with sign cancellation).
#if defined(__CUDACC__)
#  define UDEC_CUDA_HD __host__ __device__
#else
#  define UDEC_CUDA_HD
#endif

namespace udec_cuda {

struct U128Acc {
	uint64_t hi{0};
	uint64_t lo{0};

	UDEC_CUDA_HD inline void addU64(uint64_t v) noexcept {
#if defined(__CUDA_ARCH__)
		asm("add.cc.u64 %0, %0, %2;\n\t"
		    "addc.u64 %1, %1, 0;"
		    : "+l"(lo), "+l"(hi)
		    : "l"(v));
#else
		const uint64_t prev = lo;
		lo += v;
		if (lo < prev) ++hi;
#endif
	}

	UDEC_CUDA_HD inline void addU128(uint64_t ohi, uint64_t olo) noexcept {
#if defined(__CUDA_ARCH__)
		asm("add.cc.u64 %0, %0, %2;\n\t"
		    "addc.u64 %1, %1, %3;"
		    : "+l"(lo), "+l"(hi)
		    : "l"(olo), "l"(ohi));
#else
		const uint64_t prev = lo;
		lo += olo;
		hi += ohi + (lo < prev ? 1ULL : 0ULL);
#endif
	}

	UDEC_CUDA_HD inline void subU128(uint64_t ohi, uint64_t olo) noexcept {
#if defined(__CUDA_ARCH__)
		asm("sub.cc.u64 %0, %0, %2;\n\t"
		    "subc.u64 %1, %1, %3;"
		    : "+l"(lo), "+l"(hi)
		    : "l"(olo), "l"(ohi));
#else
		const uint64_t borrow = (lo < olo) ? 1ULL : 0ULL;
		lo -= olo;
		hi -= ohi + borrow;
#endif
	}
};

UDEC_CUDA_HD inline int32_t udec2ToTick(const UDecimal<2, 2>& v) noexcept {
	const int32_t mag = ((static_cast<int32_t>(v.leftPair(0)) * 100
		+ static_cast<int32_t>(v.leftPair(1))) * 100
		+ static_cast<int32_t>(v.rightPair(0))) * 100
		+ static_cast<int32_t>(v.rightPair(1));
	return (v.getSign() && mag != 0) ? -mag : mag;
}

UDEC_CUDA_HD inline uint8_t u128DivMod100(uint64_t& hi, uint64_t& lo) noexcept {
	uint32_t w[4] = {
		static_cast<uint32_t>(hi >> 32),
		static_cast<uint32_t>(hi & 0xFFFFFFFFULL),
		static_cast<uint32_t>(lo >> 32),
		static_cast<uint32_t>(lo & 0xFFFFFFFFULL)
	};
	uint64_t rem = 0;
	for (int i = 0; i < 4; ++i) {
		const uint64_t cur = (rem << 32) | w[i];
		w[i] = static_cast<uint32_t>(cur / 100ULL);
		rem = cur % 100ULL;
	}
	hi = (static_cast<uint64_t>(w[0]) << 32) | w[1];
	lo = (static_cast<uint64_t>(w[2]) << 32) | w[3];
	return static_cast<uint8_t>(rem);
}

UDEC_CUDA_HD inline UDecimal<6, 4> u128DiffToWide64(const U128Acc& pos, const U128Acc& neg) noexcept {
	const bool isNeg = (neg.hi > pos.hi) || (neg.hi == pos.hi && neg.lo > pos.lo);
	U128Acc diff = isNeg ? neg : pos;
	const U128Acc& smaller = isNeg ? pos : neg;
	diff.subU128(smaller.hi, smaller.lo);

	UDecimal<6, 4> out{};
	if (diff.hi == 0ULL && diff.lo == 0ULL) return out;

	uint64_t hi = diff.hi;
	uint64_t lo = diff.lo;
	for (size_t k = 0; k < 4; ++k) out.setRightPair(3 - k, u128DivMod100(hi, lo));
	for (size_t k = 0; k < 6; ++k) out.setLeftPair(5 - k, u128DivMod100(hi, lo));

	if (hi != 0ULL || lo != 0ULL) {
		for (size_t i = 0; i < 6; ++i) out.setLeftPair(i, 99u);
		for (size_t i = 0; i < 4; ++i) out.setRightPair(i, 99u);
	}
	out.setSignRaw(isNeg);
	return out;
}

inline void matMulWideU128HostRef(
	const UDecimal<2, 2>* a, const UDecimal<2, 2>* b,
	UDecimal<6, 4>* c, size_t rows, size_t inner, size_t cols) noexcept
{
	for (size_t i = 0; i < rows; ++i) {
		for (size_t j = 0; j < cols; ++j) {
			U128Acc pos{}, neg{};
			for (size_t k = 0; k < inner; ++k) {
				const int64_t prod = static_cast<int64_t>(udec2ToTick(a[i * inner + k]))
				                   * static_cast<int64_t>(udec2ToTick(b[k * cols + j]));
				if (prod > 0) pos.addU64(static_cast<uint64_t>(prod));
				else if (prod < 0) neg.addU64(static_cast<uint64_t>(-prod));
			}
			c[i * cols + j] = u128DiffToWide64(pos, neg);
		}
	}
}

// ---------- Kelly: Adaptive CUDA Tile Sizing & Safe Launch Helpers ----------

inline constexpr size_t kStaticSharedBudgetBytes = 48u * 1024u;
inline constexpr size_t kDefaultDeviceStackBytes = 1024u;
inline constexpr size_t kMaxGridDimY = 65535u;

template <size_t L, size_t R>
constexpr int adaptive_tile_size(size_t sharedBudgetBytes = kStaticSharedBudgetBytes) noexcept {
	constexpr size_t elemBytes = sizeof(UDecimal<L, R>);
	if (2u * 16u * 16u * elemBytes <= sharedBudgetBytes) return 16;
	if (2u * 8u * 8u * elemBytes <= sharedBudgetBytes) return 8;
	if (2u * 4u * 4u * elemBytes <= sharedBudgetBytes) return 4;
	return 0;
}

template <size_t L, size_t R>
constexpr size_t adaptive_shared_bytes(size_t sharedBudgetBytes = kStaticSharedBudgetBytes) noexcept {
	const int tile = adaptive_tile_size<L, R>(sharedBudgetBytes);
	return (tile > 0)
		? (2u * static_cast<size_t>(tile) * static_cast<size_t>(tile) * sizeof(UDecimal<L, R>))
		: 0u;
}

template <size_t L, size_t R>
constexpr size_t estimated_thread_stack_bytes() noexcept {
	// Includes 512 B headroom for debug/non-optimized frame and PTX spill overhead.
	return 8u * (L + R) + 4u * sizeof(UDecimal<L, R>) + 512u;
}

template <size_t L, size_t R>
constexpr bool needs_stack_limit_raise() noexcept {
	return estimated_thread_stack_bytes<L, R>() > kDefaultDeviceStackBytes;
}

inline bool safe_mul3_size(size_t a, size_t b, size_t c, size_t& out) noexcept {
	if (a == 0u || b == 0u || c == 0u) { out = 0u; return true; }
	constexpr size_t kMaxSize = ~size_t{0};
	if (a > kMaxSize / b) return false;
	const size_t ab = a * b;
	if (ab > kMaxSize / c) return false;
	out = ab * c;
	return true;
}

// Wraparound-safe byte-range overlap check (no uintptr_t addition overflow).
inline bool pointers_overlap(
	const void* p1, size_t n1Bytes, const void* p2, size_t n2Bytes) noexcept {
	if (n1Bytes == 0u || n2Bytes == 0u) return false;
	const uintptr_t a0 = reinterpret_cast<uintptr_t>(p1);
	const uintptr_t b0 = reinterpret_cast<uintptr_t>(p2);
	return (a0 <= b0) ? ((b0 - a0) < n1Bytes) : ((a0 - b0) < n2Bytes);
}

#if defined(__CUDACC__)

// [16][17] bank-conflict-free tiled wide matMul with PTX u128 deferred saturation.
template <int TILE = 16>
static __global__ void umatrix_matmul_wide_tiled_u128_kernel(
	const UDecimal<2, 2>* __restrict__ a,
	const UDecimal<2, 2>* __restrict__ b,
	UDecimal<6, 4>* __restrict__ c,
	size_t rows, size_t inner, size_t cols)
{
	static_assert(TILE > 0, "umatrix_matmul_wide_tiled_u128_kernel requires TILE > 0");
	__shared__ int32_t sA[TILE][TILE + 1];
	__shared__ int32_t sB[TILE][TILE + 1];

	const size_t row = static_cast<size_t>(blockIdx.y) * TILE + threadIdx.y;
	const size_t col = static_cast<size_t>(blockIdx.x) * TILE + threadIdx.x;

	U128Acc pos{}, neg{};
	const size_t numTiles = (inner + TILE - 1) / TILE;
	for (size_t t = 0; t < numTiles; ++t) {
		const size_t kA = t * TILE + threadIdx.x;
		const size_t kB = t * TILE + threadIdx.y;
		sA[threadIdx.y][threadIdx.x] = (row < rows && kA < inner) ? udec2ToTick(a[row * inner + kA]) : 0;
		sB[threadIdx.y][threadIdx.x] = (kB < inner && col < cols) ? udec2ToTick(b[kB * cols + col]) : 0;
		__syncthreads();
		#pragma unroll
		for (int k = 0; k < TILE; ++k) {
			const int64_t prod = static_cast<int64_t>(sA[threadIdx.y][k])
			                   * static_cast<int64_t>(sB[k][threadIdx.x]);
			if (prod > 0) pos.addU64(static_cast<uint64_t>(prod));
			else if (prod < 0) neg.addU64(static_cast<uint64_t>(-prod));
		}
		__syncthreads();
	}
	if (row < rows && col < cols) {
		c[row * cols + col] = u128DiffToWide64(pos, neg);
	}
}

// 32-lane warp-reduced wide matVec with PTX u128 deferred saturation.
// Requires warp-aligned 1D launch: blockDim.x >= 32 and (blockDim.x % 32) == 0.
static __global__ void umatrix_matvec_wide_warp_u128_kernel(
	const UDecimal<2, 2>* __restrict__ w,
	const UDecimal<2, 2>* __restrict__ x,
	UDecimal<6, 4>* __restrict__ y,
	size_t rows, size_t cols)
{
	if (blockDim.x < 32u || (blockDim.x & 31u) != 0u) return;
	const uint32_t warpsPerBlock = blockDim.x >> 5;
	const size_t warpId = static_cast<size_t>(blockIdx.x) * warpsPerBlock + (threadIdx.x >> 5);
	const unsigned lane = static_cast<unsigned>(threadIdx.x & 31u);
	const size_t totalWarps = static_cast<size_t>(gridDim.x) * warpsPerBlock;

	for (size_t r = warpId; r < rows; r += totalWarps) {
		const size_t base = r * cols;
		U128Acc pos{}, neg{};
		for (size_t c = lane; c < cols; c += 32) {
			const int64_t prod = static_cast<int64_t>(udec2ToTick(w[base + c]))
			                   * static_cast<int64_t>(udec2ToTick(x[c]));
			if (prod > 0) pos.addU64(static_cast<uint64_t>(prod));
			else if (prod < 0) neg.addU64(static_cast<uint64_t>(-prod));
		}
		const unsigned mask = 0xFFFFFFFFu;
		#pragma unroll
		for (int offset = 16; offset > 0; offset >>= 1) {
			const uint64_t pHi = __shfl_down_sync(mask, pos.hi, offset);
			const uint64_t pLo = __shfl_down_sync(mask, pos.lo, offset);
			const uint64_t nHi = __shfl_down_sync(mask, neg.hi, offset);
			const uint64_t nLo = __shfl_down_sync(mask, neg.lo, offset);
			pos.addU128(pHi, pLo);
			neg.addU128(nHi, nLo);
		}
		if (lane == 0) {
			y[r] = u128DiffToWide64(pos, neg);
		}
	}
}

// Host launcher for [TILE][TILE+1] bank-conflict-free wide UDecimal<2,2> -> UDecimal<6,4> matMul.
template <int TILE = 16>
inline cudaError_t launch_matmul_wide_tiled_u128(
	const UDecimal<2, 2>* d_a,
	const UDecimal<2, 2>* d_b,
	UDecimal<6, 4>* d_c,
	size_t rows,
	size_t inner,
	size_t cols,
	cudaStream_t stream = nullptr)
{
	static_assert(TILE > 0, "launch_matmul_wide_tiled_u128 requires TILE > 0");
	if (rows == 0u || cols == 0u) return cudaSuccess;
	if (d_c == nullptr) return cudaErrorInvalidValue;
	if (inner > 0u && (d_a == nullptr || d_b == nullptr)) return cudaErrorInvalidValue;

	size_t cBytes = 0u, aBytes = 0u, bBytes = 0u;
	if (!safe_mul3_size(rows, cols, sizeof(UDecimal<6, 4>), cBytes) ||
	    !safe_mul3_size(rows, inner, sizeof(UDecimal<2, 2>), aBytes) ||
	    !safe_mul3_size(inner, cols, sizeof(UDecimal<2, 2>), bBytes))
	{
		return cudaErrorInvalidValue;
	}
	if (pointers_overlap(d_c, cBytes, d_a, aBytes) ||
	    pointers_overlap(d_c, cBytes, d_b, bBytes))
	{
		return cudaErrorInvalidValue;
	}

	const size_t gy = (rows + static_cast<size_t>(TILE) - 1u) / static_cast<size_t>(TILE);
	const size_t gx = (cols + static_cast<size_t>(TILE) - 1u) / static_cast<size_t>(TILE);
	if (gy > kMaxGridDimY || gx > 0x7fffffffu) return cudaErrorInvalidConfiguration;
	dim3 block(static_cast<unsigned>(TILE), static_cast<unsigned>(TILE));
	dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
	umatrix_matmul_wide_tiled_u128_kernel<TILE><<<grid, block, 0, stream>>>(
		d_a, d_b, d_c, rows, inner, cols);
	return cudaGetLastError();
}

// [TILE][TILE+1] bank-conflict-free coalesced 4-byte int32_t tick wide matMul
// with PTX u128 deferred saturation (matches UMatrixTick32::matMulWideInto bit-for-bit).
template <int TILE = 16>
static __global__ void umatrix_tick32_matmul_wide_u128_kernel(
	const int32_t* __restrict__ d_a, size_t aStride,
	const int32_t* __restrict__ d_b, size_t bStride,
	UDecimal<6, 4>* __restrict__ d_c,
	size_t rows, size_t inner, size_t cols)
{
	static_assert(TILE > 0, "umatrix_tick32_matmul_wide_u128_kernel requires TILE > 0");
	__shared__ int32_t sA[TILE][TILE + 1];
	__shared__ int32_t sB[TILE][TILE + 1];

	const size_t row = static_cast<size_t>(blockIdx.y) * TILE + threadIdx.y;
	const size_t col = static_cast<size_t>(blockIdx.x) * TILE + threadIdx.x;

	U128Acc pos{}, neg{};
	const size_t numTiles = (inner + TILE - 1) / TILE;
	for (size_t t = 0; t < numTiles; ++t) {
		const size_t kA = t * TILE + threadIdx.x;
		const size_t kB = t * TILE + threadIdx.y;
		sA[threadIdx.y][threadIdx.x] = (row < rows && kA < inner) ? d_a[row * aStride + kA] : 0;
		sB[threadIdx.y][threadIdx.x] = (kB < inner && col < cols) ? d_b[kB * bStride + col] : 0;
		__syncthreads();
		#pragma unroll
		for (int k = 0; k < TILE; ++k) {
			const int64_t prod = static_cast<int64_t>(sA[threadIdx.y][k])
			                   * static_cast<int64_t>(sB[k][threadIdx.x]);
			if (prod > 0) pos.addU64(static_cast<uint64_t>(prod));
			else if (prod < 0) neg.addU64(static_cast<uint64_t>(-prod));
		}
		__syncthreads();
	}
	if (row < rows && col < cols) {
		d_c[row * cols + col] = u128DiffToWide64(pos, neg);
	}
}

// Host launcher for coalesced 4-byte int32_t tick wide matMul -> UDecimal<6, 4>.
template <int TILE = 16>
inline cudaError_t launch_tick32_matmul_wide(
	const int32_t* d_a, size_t aStride,
	const int32_t* d_b, size_t bStride,
	UDecimal<6, 4>* d_c,
	size_t rows, size_t inner, size_t cols,
	cudaStream_t stream = nullptr)
{
	static_assert(TILE > 0, "launch_tick32_matmul_wide requires TILE > 0");
	if (rows == 0u || cols == 0u) return cudaSuccess;
	if (d_c == nullptr) return cudaErrorInvalidValue;
	if (inner > 0u) {
		if (d_a == nullptr || d_b == nullptr) return cudaErrorInvalidValue;
		if (aStride < inner || bStride < cols) return cudaErrorInvalidValue;
	}

	size_t cBytes = 0u, aBytes = 0u, bBytes = 0u;
	if (!safe_mul3_size(rows, cols, sizeof(UDecimal<6, 4>), cBytes))
		return cudaErrorInvalidValue;
	if (inner > 0u) {
		if (!safe_mul3_size(rows, aStride, sizeof(int32_t), aBytes) ||
		    !safe_mul3_size(inner, bStride, sizeof(int32_t), bBytes))
			return cudaErrorInvalidValue;
	}
	if (pointers_overlap(d_c, cBytes, d_a, aBytes) ||
	    pointers_overlap(d_c, cBytes, d_b, bBytes))
	{
		return cudaErrorInvalidValue;
	}

	const size_t gy = (rows + static_cast<size_t>(TILE) - 1u) / static_cast<size_t>(TILE);
	const size_t gx = (cols + static_cast<size_t>(TILE) - 1u) / static_cast<size_t>(TILE);
	if (gy > kMaxGridDimY || gx > 0x7fffffffu) return cudaErrorInvalidConfiguration;
	dim3 block(static_cast<unsigned>(TILE), static_cast<unsigned>(TILE));
	dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
	umatrix_tick32_matmul_wide_u128_kernel<TILE><<<grid, block, 0, stream>>>(
		d_a, aStride, d_b, bStride, d_c, rows, inner, cols);
	return cudaGetLastError();
}

// Host launcher for warp-reduced wide UDecimal<2,2> -> UDecimal<6,4> matVec.
inline cudaError_t launch_matvec_wide_warp_u128(
	const UDecimal<2, 2>* d_w,
	const UDecimal<2, 2>* d_x,
	UDecimal<6, 4>* d_y,
	size_t rows,
	size_t cols,
	cudaStream_t stream = nullptr,
	unsigned blockThreads = 256u)
{
	if (rows == 0u) return cudaSuccess;
	if (d_y == nullptr) return cudaErrorInvalidValue;
	if (cols > 0u && (d_w == nullptr || d_x == nullptr)) return cudaErrorInvalidValue;
	if (blockThreads < 32u || blockThreads > 1024u || (blockThreads & 31u) != 0u) return cudaErrorInvalidConfiguration;

	size_t yBytes = 0u, wBytes = 0u, xBytes = 0u;
	if (!safe_mul3_size(rows, 1u, sizeof(UDecimal<6, 4>), yBytes) ||
	    !safe_mul3_size(rows, cols, sizeof(UDecimal<2, 2>), wBytes) ||
	    !safe_mul3_size(cols, 1u, sizeof(UDecimal<2, 2>), xBytes))
	{
		return cudaErrorInvalidValue;
	}
	if (pointers_overlap(d_y, yBytes, d_w, wBytes) ||
	    pointers_overlap(d_y, yBytes, d_x, xBytes))
	{
		return cudaErrorInvalidValue;
	}

	const unsigned warpsPerBlock = blockThreads >> 5;
	const size_t blocks = (rows + warpsPerBlock - 1u) / warpsPerBlock;
	const unsigned gridX = static_cast<unsigned>(blocks > 65535u ? 65535u : blocks);
	umatrix_matvec_wide_warp_u128_kernel<<<gridX, blockThreads, 0, stream>>>(
		d_w, d_x, d_y, rows, cols);
	return cudaGetLastError();
}

// Aliasing-checked adaptive host launcher with automatic cudaLimitStackSize adjustment.
// Note: when needs_stack_limit_raise<L, R>() is true, cudaDeviceSetLimit(cudaLimitStackSize, ...)
// is a device-global setting that requires the device to be idle (no concurrent kernels in flight).
template <size_t L, size_t R>
inline cudaError_t launch_matmul_adaptive(
	const UDecimal<L, R>* d_a,
	const UDecimal<L, R>* d_b,
	UDecimal<L, R>* d_c,
	size_t rows,
	size_t inner,
	size_t cols,
	cudaStream_t stream = nullptr)
{
	static_assert(L + R <= udec_detail::UDEC_STACK_LIMIT_TOTAL,
		"CUDA kernel requires L + R <= UDEC_STACK_LIMIT_TOTAL");
	if (rows == 0u || cols == 0u) return cudaSuccess;
	if (d_c == nullptr) return cudaErrorInvalidValue;
	if (inner > 0u && (d_a == nullptr || d_b == nullptr)) return cudaErrorInvalidValue;

	const size_t elemBytes = sizeof(UDecimal<L, R>);
	size_t cBytes = 0u, aBytes = 0u, bBytes = 0u;
	if (!safe_mul3_size(rows, cols, elemBytes, cBytes) ||
	    !safe_mul3_size(rows, inner, elemBytes, aBytes) ||
	    !safe_mul3_size(inner, cols, elemBytes, bBytes))
	{
		return cudaErrorInvalidValue;
	}
	if (pointers_overlap(d_c, cBytes, d_a, aBytes) ||
		pointers_overlap(d_c, cBytes, d_b, bBytes))
	{
		return cudaErrorInvalidValue;
	}

	if constexpr (needs_stack_limit_raise<L, R>()) {
		size_t currentLimit = 0;
		cudaError_t st = cudaDeviceGetLimit(&currentLimit, cudaLimitStackSize);
		if (st != cudaSuccess) return st;
		const size_t needed = (estimated_thread_stack_bytes<L, R>() + 255u) & ~size_t{255u};
		if (currentLimit < needed) {
			st = cudaDeviceSetLimit(cudaLimitStackSize, needed);
			if (st != cudaSuccess) return st;
		}
	}

	constexpr int kTile = adaptive_tile_size<L, R>();
	if constexpr (kTile > 0) {
		const size_t gy = (rows + static_cast<size_t>(kTile) - 1u) / static_cast<size_t>(kTile);
		const size_t gx = (cols + static_cast<size_t>(kTile) - 1u) / static_cast<size_t>(kTile);
		if (gy <= kMaxGridDimY && gx <= 0x7fffffffu) {
			dim3 block(static_cast<unsigned>(kTile), static_cast<unsigned>(kTile));
			dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
			umatrix_matmul_tiled_kernel<L, R, kTile><<<grid, block, 0, stream>>>(
				d_a, d_b, d_c, rows, inner, cols);
			return cudaGetLastError();
		}
	}

	const size_t total = rows * cols;
	const unsigned threads = 256u;
	const size_t blocks = (total + threads - 1u) / threads;
	const unsigned gridX = static_cast<unsigned>(blocks > 65535u ? 65535u : blocks);
	umatrix_matmul_kernel<L, R><<<gridX, threads, 0, stream>>>(d_a, d_b, d_c, rows, inner, cols);
	return cudaGetLastError();
}

#endif // __CUDACC__

} // namespace udec_cuda

#undef UDEC_CUDA_HD

#endif  // UDECIMAL_INCLUDE_UDECIMAL_CUDA_CUH_
