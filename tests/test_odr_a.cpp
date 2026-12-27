// test_odr_a.cpp
// Multi-TU ODR & header macro-hygiene test (translation unit A).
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
// Maintainers: Cortana, Kelly.

#include "UDecimal.h"
#include "UDecimalConv.h"
#include "UDecimalConv_cuda.cuh"
#include "UDecimal_cuda.cuh"
#include "UAlgorithm.h"
#include "UMath.h"
#include "UMatrix.h"
#include "UMemory.h"
#include "UTraits.h"
#include "UVector.h"

#include <cstdio>

#if defined(UDEC_HD) || defined(UDEC_HAS_AVX512_IMPL) || defined(UDEC_HAS_AVX2_IMPL) || defined(UDEC_HAS_AVX_IMPL) || defined(UDEC_HAS_SSE42_IMPL) || defined(UDEC_HAS_NEON_IMPL)
#  error "Internal UDecimal.h macro leaked into consumer TU!"
#endif
#if defined(UDEC_CONV_AVX512_TARGET) || defined(UDEC_CONV_AVX2_TARGET) || defined(UDEC_CONV_AVX_TARGET) || defined(UDEC_CONV_SSE42_TARGET) || defined(UDEC_CONV_HD)
#  error "Internal UDecimalConv.h macro leaked into consumer TU!"
#endif
#if defined(UDEC_CC_HD) || defined(UDEC_CUDA_HD)
#  error "Internal CUDA header macro leaked into consumer TU!"
#endif
#if defined(U_TRAITS_HD) || defined(U_MEM_HD) || defined(U_MATH_HD) || defined(U_ALG_HD) || defined(U_VEC_HD) || defined(U_MEM_HAS_AVX) || defined(U_MEM_HAS_SSE42) || defined(U_MATH_HAS_AVX) || defined(U_MATH_HAS_SSE42) || defined(U_ALG_HAS_AVX) || defined(U_ALG_HAS_SSE42) || defined(UMAT_HAS_AVX) || defined(UMAT_HAS_SSE42)
#  error "Internal U-header macro leaked into consumer TU!"
#endif

extern int udec_odr_tu_b_check();
extern const UDecCpuInfo* udec_odr_tu_b_cpu_info_ptr();
extern UDecBackend udec_odr_tu_b_get_backend();

int main()
{
	const UDecimal<2, 2> a("12.3450");
	const UDecimal<2, 2> b("2.0000");
	const UDecimal<2, 2> c = UDecimal<2, 2>::fma(a, b, UDecimal<2, 2>("0.3100"));
	const UDecimal<2, 2> r = UDecimal<2, 2>("9.0000").sqrt();
	const UDecimal<4, 4> w = c.castTo<4, 4>();
	const uint16_t bf = udec_conv::udec2_to_bf16_bits_scalar(UDecimal<2, 2>("1995.9999"));
	const uint16_t bfGeneric = udec_bitconv::toBF16Bits(UDecimal<4, 4>("1995.9999"));
	UMatrix<2, 2> m(2, 2);
	m(0, 0) = a; m(0, 1) = b;
	m(1, 0) = c; m(1, 1) = r;
	const bool okA = (c == UDecimal<2, 2>("25.0000")) &&
		(r == UDecimal<2, 2>("3.0000")) &&
		(w == UDecimal<4, 4>("25.0000")) &&
		(m(1, 1) == r) &&
		(bf == 0x44F9u) &&
		(bfGeneric == 0x44F9u);
	const int okB = udec_odr_tu_b_check();
	const bool ptrSame = (&udec_cpu_info() == udec_odr_tu_b_cpu_info_ptr());
	const UDecBackend prevB = udec_get_backend();
	udec_set_backend(UDecBackend::Scalar);
	const bool visScalar = (udec_odr_tu_b_get_backend() == UDecBackend::Scalar) &&
		(udec_effective_backend() == UDecBackend::Scalar);
	udec_set_backend(UDecBackend::Auto);
	const bool visAuto = (udec_odr_tu_b_get_backend() == UDecBackend::Auto);
	udec_set_backend(prevB);
	const bool okXtu = ptrSame && visScalar && visAuto;
	const bool allOk = okA && (okB == 0) && okXtu;
	std::printf("udecimal_test_odr: %s (tuA=%d tuB=%d xtu=%d)\n", allOk ? "PASS" : "FAIL", okA ? 1 : 0, okB == 0 ? 1 : 0, okXtu ? 1 : 0);
	return allOk ? 0 : 1;
}
