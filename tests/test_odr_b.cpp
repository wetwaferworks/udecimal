// test_odr_b.cpp
// Multi-TU ODR & header macro-hygiene test (translation unit B).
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
#include "UMatrix.h"

#if defined(UDEC_HD) || defined(UDEC_CONV_AVX512_TARGET) || defined(UDEC_CONV_AVX2_TARGET) || defined(UDEC_CONV_HD) || defined(UDEC_CC_HD) || defined(UDEC_CUDA_HD)
#  error "Internal macro leaked into consumer TU B!"
#endif

int udec_odr_tu_b_check()
{
	const UDecimal<2, 2> x = UDecimal<2, 2>::fromDouble(3.25);
	const UDecimal<2, 2> y = UDecimal<2, 2>::fromFloat(1.75f);
	const UDecimal<2, 2> z = (x + y).roundTo(1);
	const UDecimal<1, 2> narrow = x.castTo<1, 2>();
	const uint16_t bfDirect = udec_conv_cuda::fp64_bits_to_bf16_bits_direct(
		udec_conv::udec2_to_fp64_bits_scalar(UDecimal<2, 2>("-6864.0002")));
	UMatrix<2, 2> m(2, 2);
	m(0, 0) = x; m(0, 1) = y;
	m(1, 0) = z; m(1, 1) = UDecimal<2, 2>("0.50");
	const UMatrix<2, 2> doubled = 2 * m;
	const bool ok = (z == UDecimal<2, 2>("5.0000")) &&
		(narrow == UDecimal<1, 2>("3.2500")) &&
		(doubled(0, 0) == UDecimal<2, 2>("6.5000")) &&
		(bfDirect == 0xC5D7u) &&
		(udec_effective_backend() != static_cast<UDecBackend>(-1));
	return ok ? 0 : 1;
}

const UDecCpuInfo* udec_odr_tu_b_cpu_info_ptr()
{
	return &udec_cpu_info();
}

UDecBackend udec_odr_tu_b_get_backend()
{
	return udec_get_backend();
}
