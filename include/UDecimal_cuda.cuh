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

#include <cstddef>
#include <cstdint>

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

template <size_t L, size_t R>
static __global__ void umatrix_matvec_wide_kernel(
	const UDecimal<L, R>* w, const UDecimal<L, R>* x,
	UDecimal<2 * L + 2, 2 * R>* y,
	size_t rows, size_t cols)
{
	static_assert(2 * (L + R) + 2 <= udec_detail::UDEC_STACK_LIMIT_TOTAL, "CUDA kernel requires 2*(L+R)+2 <= UDEC_STACK_LIMIT_TOTAL");
	const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
	for (size_t r = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < rows; r += stride)
	{
		const size_t base = r * cols;
		UDecimal<2 * L + 2, 2 * R> acc{};
		for (size_t c = 0; c < cols; ++c)
		{
			const UDecimal<L, R> wc = w[base + c];
			if (wc.isZero()) continue;
			const UDecimal<L, R> xc = x[c];
			if (xc.isZero()) continue;
			acc += wc.mulWide(xc).template widen<2 * L + 2, 2 * R>();
		}
		y[r] = acc;
	}
}

template <size_t L, size_t R>
static __global__ void umatrix_matmul_wide_kernel(
	const UDecimal<L, R>* a, const UDecimal<L, R>* b,
	UDecimal<2 * L + 2, 2 * R>* c,
	size_t rows, size_t inner, size_t cols)
{
	static_assert(2 * (L + R) + 2 <= udec_detail::UDEC_STACK_LIMIT_TOTAL, "CUDA kernel requires 2*(L+R)+2 <= UDEC_STACK_LIMIT_TOTAL");
	const size_t total = rows * cols;
	const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const size_t i = idx / cols;
		const size_t j = idx % cols;
		const size_t aBase = i * inner;
		UDecimal<2 * L + 2, 2 * R> acc{};
		for (size_t k = 0; k < inner; ++k)
		{
			const UDecimal<L, R> aik = a[aBase + k];
			if (aik.isZero()) continue;
			const UDecimal<L, R> bkj = b[k * cols + j];
			if (bkj.isZero()) continue;
			acc += aik.mulWide(bkj).template widen<2 * L + 2, 2 * R>();
		}
		c[idx] = acc;
	}
}

#endif  // __CUDACC__
#endif  // UDECIMAL_INCLUDE_UDECIMAL_CUDA_CUH_
