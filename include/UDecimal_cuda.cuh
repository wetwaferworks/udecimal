// UDecimal_cuda.cuh
// Opt-in CUDA device kernels for UDecimal<2> batch arithmetic and tick
// conversions, executing UDecimal<2> directly on GPU via UDEC_HD methods.
//
// Enable via CMake -DUDEC_CUDA=ON (or compile directly with nvcc).
//
// Credits:
// David Rittenhouse - Jaydee Wetwork
// ELFIE - Meta Muse Wonder AI
// GIZMO - OpenAI ChatGPT Sol 6.2
// GADGET - OpenAI ChatGPT Astra 6.3
// CORTANA - Grok Bot by SpaceX SI
// HELIUM - Google Gemini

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
	size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx < n) out[idx] = a[idx] + b[idx];
}

static __global__ void udec2_sub_kernel(
	const UDecimal<2>* a, const UDecimal<2>* b, UDecimal<2>* out, size_t n)
{
	size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx < n) out[idx] = a[idx] - b[idx];
}

static __global__ void udec2_mul_kernel(
	const UDecimal<2>* a, const UDecimal<2>* b, UDecimal<2>* out, size_t n)
{
	size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx < n) out[idx] = a[idx] * b[idx];
}

static __global__ void udec2_div_kernel(
	const UDecimal<2>* a, const UDecimal<2>* b, UDecimal<2>* out, size_t n)
{
	size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx < n) out[idx] = a[idx] / b[idx];
}

static __global__ void udec2_to_ticks_kernel(
	const UDecimal<2>* in, int32_t* out, size_t n)
{
	size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx < n)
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
	size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx < n)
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

#endif // __CUDACC__
#endif  // UDECIMAL_INCLUDE_UDECIMAL_CUDA_CUH_
