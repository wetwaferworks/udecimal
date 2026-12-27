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

// ThreadSanitizer concurrency battery: 8 threads hammering concurrent CPUID init,
// UDecimal ops, UDecimalExact, and disjoint UMatrix row slices.
#include "UDecimal.h"
#include "UDecimalConv.h"
#include "UMatrix.h"

#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

int main()
{
	constexpr size_t kThreads = 8;
	constexpr size_t kWriters = 2;
	constexpr size_t kRows = 128;
	constexpr size_t kCols = 64;

	UMatrix<2, 2> A(kRows, kCols);
	std::vector<UDecimal<2, 2>> x(kCols);
	std::vector<UDecimal<2, 2>> y(kRows);
	for (size_t r = 0; r < kRows; ++r)
		for (size_t c = 0; c < kCols; ++c)
			A(r, c) = UDecimal<2, 2>::fromDouble(static_cast<double>((r + c) % 13) * 0.25 - 1.5);
	for (size_t c = 0; c < kCols; ++c)
		x[c] = UDecimal<2, 2>::fromDouble(static_cast<double>(c % 7) * 0.5 - 1.0);

	// Reference single-threaded result.
	std::vector<UDecimal<2, 2>> yRef(kRows);
	A.matVecInto(x, yRef);

	std::atomic<int> failures{0};
	std::atomic<bool> stopWriters{false};
	std::vector<std::thread> threads;
	threads.reserve(kThreads);
	std::vector<std::thread> writers;
	writers.reserve(kWriters);
	const UDecBackend kModes[4] = {
		UDecBackend::Auto, UDecBackend::Scalar, UDecBackend::Avx2, UDecBackend::Avx512
	};
	for (size_t wid = 0; wid < kWriters; ++wid)
	{
		writers.emplace_back([&, wid]() {
			size_t step = wid;
			while (!stopWriters.load(std::memory_order_relaxed))
			{
				udec_set_backend(kModes[step & 3u]);
				(void)udec_avx512_hook_calls();
				if ((step & 15u) == 0u) udec_reset_avx512_hook_calls();
				++step;
			}
		});
	}

	for (size_t tid = 0; tid < kThreads; ++tid)
	{
		threads.emplace_back([&, tid]() {
			// Concurrent first-call CPUID / backend queries.
			const auto& ci = udec_cpu_info();
			(void)ci.usable;
			(void)ci.usable_avx2;
			(void)udec_effective_backend();

			// Disjoint UMatrix row slices (zero data races).
			const size_t rBegin = (kRows * tid) / kThreads;
			const size_t rEnd = (kRows * (tid + 1)) / kThreads;
			for (size_t r = rBegin; r < rEnd; ++r)
			{
				UDecimal<2, 2> acc{};
				for (size_t c = 0; c < kCols; ++c)
				{
					const UDecimal<2, 2> a = A(r, c);
					if (!a.isZero()) acc += a * x[c];
				}
				y[r] = acc;
			}

			// Thread-local UDecimal, fma, sqrt, roundTo, castTo, and UDecimalExact ops.
			const UDecimal<2, 2> d1("3.50");
			const UDecimal<2, 2> d2("2.00");
			const UDecimal<2, 2> f = UDecimal<2, 2>::fma(d1, d2, UDecimal<2, 2>("2.00"));
			const UDecimal<2, 2> s = f.sqrt();
			const UDecimal<2, 2> rn = UDecimal<2, 2>("1.235").roundTo(2);
			const UDecimal<4, 4> w = s.castTo<4, 4>();
			const UDecimalExact ex = UDecimalExact::fromDecimal("1.25") + UDecimalExact::fromDecimal("0.75");
			if (f != UDecimal<2, 2>("9.00") || s != UDecimal<2, 2>("3.00") ||
				rn != UDecimal<2, 2>("1.24") || w != UDecimal<4, 4>("3.00") ||
				ex != UDecimalExact::fromDecimal("2.00"))
			{
				failures.fetch_add(1, std::memory_order_relaxed);
			}

			// Concurrent batch read-only ops & UDecimal<2,2> arithmetic under concurrent backend toggles.
			UDecimal<2, 2> out[16];
			int8_t q8[16];
			int8_t q4[16];
			for (int iter = 0; iter < 64; ++iter)
			{
				udec2_add_batch(x.data(), x.data(), out, 16);
				udec2_sub_batch(x.data(), x.data(), out, 16);
				udec2_mul_batch(x.data(), x.data(), out, 16);
				if (out[1] != x[1] * x[1])
					failures.fetch_add(1, std::memory_order_relaxed);
				udec2_div_batch(x.data(), x.data(), out, 16);
				if (out[1] != x[1] / x[1])
					failures.fetch_add(1, std::memory_order_relaxed);
				udec_conv::udec2_to_int8_batch(x.data(), q8, 16);
				udec_conv::udec2_to_int4_batch(x.data(), q4, 16);
				if (q8[0] != udec_conv::udec2_to_int8_scalar(x[0]) ||
				    q4[0] != udec_conv::udec2_to_int4_scalar(x[0]))
					failures.fetch_add(1, std::memory_order_relaxed);
			}
		});
	}

	for (auto& th : threads) th.join();
	stopWriters.store(true, std::memory_order_relaxed);
	for (auto& w : writers) w.join();
	udec_set_backend(UDecBackend::Auto);

	for (size_t r = 0; r < kRows; ++r)
	{
		if (y[r] != yRef[r]) failures.fetch_add(1, std::memory_order_relaxed);
	}

	const int nf = failures.load(std::memory_order_relaxed);
	std::printf("udecimal_test_tsan: %s threads=%zu failures=%d\n", nf == 0 ? "PASS" : "FAIL", kThreads, nf);
	return nf == 0 ? 0 : 1;
}
