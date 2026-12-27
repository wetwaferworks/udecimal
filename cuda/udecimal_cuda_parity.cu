// udecimal_cuda_parity.cu
// Live GPU vs CPU bit-exact parity harness for UDecimal<L, R>, UMatrix<L, R>,
// and zero-loss wide CUDA kernels executed natively on GPU via UDEC_HD.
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

#include "UDecimal.h"
#include "UDecimal_cuda.cuh"
#include "UMatrix.h"

#include <cuda_runtime.h>
#include <chrono>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct Sha256
{
	uint32_t h[8] = {
		0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
		0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
	};
	uint64_t len = 0;
	uint8_t buf[64]{};
	size_t bl = 0;
	static uint32_t ro(uint32_t x, int n) noexcept { return (x >> n) | (x << (32 - n)); }
	void block(const uint8_t* p) noexcept
	{
		static const uint32_t k[64] = {
			0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
			0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
			0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
			0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
			0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
			0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
			0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
			0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
		};
		uint32_t w[64];
		for (int i = 0; i < 16; ++i)
			w[i] = (uint32_t(p[4*i])<<24)|(uint32_t(p[4*i+1])<<16)|(uint32_t(p[4*i+2])<<8)|uint32_t(p[4*i+3]);
		for (int i = 16; i < 64; ++i)
		{
			uint32_t s0 = ro(w[i-15],7)^ro(w[i-15],18)^(w[i-15]>>3);
			uint32_t s1 = ro(w[i-2],17)^ro(w[i-2],19)^(w[i-2]>>10);
			w[i] = w[i-16]+s0+w[i-7]+s1;
		}
		uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
		for (int i = 0; i < 64; ++i)
		{
			uint32_t S1=ro(e,6)^ro(e,11)^ro(e,25);
			uint32_t ch=(e&f)^(~e&g);
			uint32_t t1=hh+S1+ch+k[i]+w[i];
			uint32_t S0=ro(a,2)^ro(a,13)^ro(a,22);
			uint32_t mj=(a&b)^(a&c)^(b&c);
			uint32_t t2=S0+mj;
			hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
		}
		h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
	}
	void update(const void* data, size_t n) noexcept
	{
		const uint8_t* p = static_cast<const uint8_t*>(data);
		for (size_t i = 0; i < n; ++i) { buf[bl++] = p[i]; ++len; if (bl == 64) { block(buf); bl = 0; } }
	}
	std::string hex()
	{
		uint64_t bits = len * 8ULL;
		buf[bl++] = 0x80u;
		if (bl > 56) { while (bl < 64) buf[bl++] = 0; block(buf); bl = 0; }
		while (bl < 56) buf[bl++] = 0;
		for (int i = 7; i >= 0; --i) buf[bl++] = static_cast<uint8_t>(bits >> (8 * i));
		block(buf);
		char out[65]; for (int i = 0; i < 8; ++i) std::snprintf(out + 8 * i, 9, "%08x", h[i]);
		return std::string(out, 64);
	}
};

#define CUDA_CHECK(expr) do { \
	cudaError_t err_ = (expr); \
	if (err_ != cudaSuccess) { \
		std::fprintf(stderr, "CUDA ERROR at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
		return 2; \
	} \
} while (0)

template <typename T>
struct CudaBuf
{
	T* ptr{nullptr};
	CudaBuf() = default;
	CudaBuf(const CudaBuf&) = delete;
	CudaBuf& operator=(const CudaBuf&) = delete;
	~CudaBuf() { if (ptr != nullptr) cudaFree(ptr); }
	cudaError_t alloc(size_t count) { return cudaMalloc(&ptr, count * sizeof(T)); }
};

struct CudaEvent
{
	cudaEvent_t ev{nullptr};
	CudaEvent() = default;
	CudaEvent(const CudaEvent&) = delete;
	CudaEvent& operator=(const CudaEvent&) = delete;
	~CudaEvent() { if (ev != nullptr) cudaEventDestroy(ev); }
	cudaError_t create() { return cudaEventCreate(&ev); }
};

static const char* fmtHostBuf(const UDecimal<2>& v, char (&buf)[32]) noexcept
{
	uint32_t hi = static_cast<uint32_t>(v.leftPair(0)) * 100u + static_cast<uint32_t>(v.leftPair(1));
	bool neg = v.getSign() && !v.isZero();
	std::snprintf(buf, sizeof(buf), "%s%u.%02u%02u", neg ? "-" : "", hi,
		static_cast<unsigned>(v.rightPair(0)), static_cast<unsigned>(v.rightPair(1)));
	return buf;
}

static UDecimal<2> fromTickHost(int32_t t)
{
	if (t > 99999999) t = 99999999;
	if (t < -99999999) t = -99999999;
	bool neg = (t < 0);
	uint32_t m = static_cast<uint32_t>(neg ? -t : t);
	uint8_t r1 = static_cast<uint8_t>(m % 100u); m /= 100u;
	uint8_t r0 = static_cast<uint8_t>(m % 100u); m /= 100u;
	uint8_t l1 = static_cast<uint8_t>(m % 100u); m /= 100u;
	uint8_t l0 = static_cast<uint8_t>(m);
	UDecimal<2> v;
	v.setLeftPair(0, l0); v.setLeftPair(1, l1);
	v.setRightPair(0, r0); v.setRightPair(1, r1);
	v.setSignRaw(neg);
	return v;
}


template <size_t L, size_t R>
static const char* fmtHostLRBuf(const UDecimal<L, R>& v, char (&buf)[64]) noexcept
{
	static_assert(2 * L + 2 * R + 3 <= 64, "fmtHostLRBuf buffer too small for UDecimal<L, R>");
	size_t pos = 0;
	if (v.getSign() && !v.isZero()) buf[pos++] = '-';
	bool started = false;
	for (size_t i = 0; i < L; ++i)
	{
		uint8_t p = v.leftPair(i);
		if (!started)
		{
			if (p == 0 && i + 1 < L) continue;
			if (p >= 10u) buf[pos++] = static_cast<char>('0' + p / 10u);
			buf[pos++] = static_cast<char>('0' + p % 10u);
			started = true;
		}
		else
		{
			buf[pos++] = static_cast<char>('0' + p / 10u);
			buf[pos++] = static_cast<char>('0' + p % 10u);
		}
	}
	buf[pos++] = '.';
	for (size_t i = 0; i < R; ++i)
	{
		uint8_t p = v.rightPair(i);
		buf[pos++] = static_cast<char>('0' + p / 10u);
		buf[pos++] = static_cast<char>('0' + p % 10u);
	}
	buf[pos] = '\0';
	return buf;
}

template <size_t L, size_t R>
static int runUMatrixCudaParity(long& outChecks, long& outFails)
{
	using D = UDecimal<L, R>;
	using M = UMatrix<L, R>;
	constexpr size_t ROWS = 600;
	constexpr size_t COLS = 1000;
	constexpr size_t RHS_COLS = 4;
	constexpr size_t WEIGHTS = ROWS * COLS;

	// Hoist all host allocations once at function declaration level.
	M w(ROWS, COLS), d(ROWS, COLS), outCpu(ROWS, COLS), outGpu(ROWS, COLS);
	M rhs(COLS, RHS_COLS), prodCpu(ROWS, RHS_COLS), prodGpu(ROWS, RHS_COLS);
	std::vector<D> x(COLS), yCpu(ROWS), yGpu(ROWS);

	uint64_t s = 0x517CC1B727220A95ULL ^ (static_cast<uint64_t>(L) * 131u + static_cast<uint64_t>(R));
	auto nextVal = [&]() noexcept -> D {
		s ^= s << 13; s ^= s >> 7; s ^= s << 17;
		int32_t tk = static_cast<int32_t>(s % 1999ULL) - 999;
		D v;
		bool neg = (tk < 0);
		uint32_t mag = static_cast<uint32_t>(neg ? -tk : tk);
		v.setLeftPair(L - 1, static_cast<uint8_t>(mag / 100u));
		v.setRightPair(0, static_cast<uint8_t>(mag % 100u));
		v.setSignRaw(neg);
		return v;
	};
	for (size_t i = 0; i < WEIGHTS; ++i) { w.data()[i] = nextVal(); d.data()[i] = nextVal(); }
	for (size_t c = 0; c < COLS; ++c) x[c] = nextVal();
	for (size_t i = 0; i < rhs.size(); ++i) rhs.data()[i] = nextVal();

	D scaleVal{};
	scaleVal.setRightPair(0, 50); // 0.50

	// CPU reference (exact sequential order)
	auto c0 = std::chrono::steady_clock::now();
	w.addInto(d, outCpu);
	outCpu.subInto(d, outCpu);
	outCpu.scaleInto(scaleVal, outCpu);
	outCpu.hadamardInto(w, outCpu);
	auto cElem = std::chrono::steady_clock::now();
	w.matVecInto(x, yCpu);
	auto cMv = std::chrono::steady_clock::now();
	w.matMulInto(rhs, prodCpu);
	auto cMm = std::chrono::steady_clock::now();

	// Hoist all GPU device allocations once using RAII wrappers.
	CudaBuf<D> d_w, d_d, d_out, d_x, d_y, d_rhs, d_prod;
	CUDA_CHECK(d_w.alloc(WEIGHTS));
	CUDA_CHECK(d_d.alloc(WEIGHTS));
	CUDA_CHECK(d_out.alloc(WEIGHTS));
	CUDA_CHECK(d_x.alloc(COLS));
	CUDA_CHECK(d_y.alloc(ROWS));
	CUDA_CHECK(d_rhs.alloc(rhs.size()));
	CUDA_CHECK(d_prod.alloc(prodGpu.size()));

	CUDA_CHECK(cudaMemcpy(d_w.ptr, w.data(), WEIGHTS * sizeof(D), cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(d_d.ptr, d.data(), WEIGHTS * sizeof(D), cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(d_x.ptr, x.data(), COLS * sizeof(D), cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(d_rhs.ptr, rhs.data(), rhs.size() * sizeof(D), cudaMemcpyHostToDevice));

	CudaEvent ev0, ev1, ev2, ev3;
	CUDA_CHECK(ev0.create());
	CUDA_CHECK(ev1.create());
	CUDA_CHECK(ev2.create());
	CUDA_CHECK(ev3.create());

	const int th = 256;
	const int blkW = static_cast<int>((WEIGHTS + th - 1) / th);
	const int blkR = static_cast<int>((ROWS + th - 1) / th);
	const int blkP = static_cast<int>((prodGpu.size() + th - 1) / th);

	CUDA_CHECK(cudaEventRecord(ev0.ev));
	umatrix_add_kernel<L, R><<<blkW, th>>>(d_w.ptr, d_d.ptr, d_out.ptr, WEIGHTS);
	umatrix_sub_kernel<L, R><<<blkW, th>>>(d_out.ptr, d_d.ptr, d_out.ptr, WEIGHTS);
	umatrix_scale_kernel<L, R><<<blkW, th>>>(d_out.ptr, scaleVal, d_out.ptr, WEIGHTS);
	umatrix_hadamard_kernel<L, R><<<blkW, th>>>(d_out.ptr, d_w.ptr, d_out.ptr, WEIGHTS);
	CUDA_CHECK(cudaGetLastError());
	CUDA_CHECK(cudaEventRecord(ev1.ev));
	umatrix_matvec_kernel<L, R><<<blkR, th>>>(d_w.ptr, d_x.ptr, d_y.ptr, ROWS, COLS);
	CUDA_CHECK(cudaGetLastError());
	CUDA_CHECK(cudaEventRecord(ev2.ev));
	umatrix_matmul_kernel<L, R><<<blkP, th>>>(d_w.ptr, d_rhs.ptr, d_prod.ptr, ROWS, COLS, RHS_COLS);
	CUDA_CHECK(cudaGetLastError());
	CUDA_CHECK(cudaEventRecord(ev3.ev));
	CUDA_CHECK(cudaGetLastError());
	CUDA_CHECK(cudaDeviceSynchronize());

	float gElemMs = 0.0f, gMvMs = 0.0f, gMmMs = 0.0f;
	CUDA_CHECK(cudaEventElapsedTime(&gElemMs, ev0.ev, ev1.ev));
	CUDA_CHECK(cudaEventElapsedTime(&gMvMs, ev1.ev, ev2.ev));
	CUDA_CHECK(cudaEventElapsedTime(&gMmMs, ev2.ev, ev3.ev));

	CUDA_CHECK(cudaMemcpy(outGpu.data(), d_out.ptr, WEIGHTS * sizeof(D), cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(yGpu.data(), d_y.ptr, ROWS * sizeof(D), cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(prodGpu.data(), d_prod.ptr, prodGpu.size() * sizeof(D), cudaMemcpyDeviceToHost));

	long mc = 0, mf = 0;
	for (size_t i = 0; i < WEIGHTS; ++i) { ++mc; if (std::memcmp(&outGpu.data()[i], &outCpu.data()[i], sizeof(D)) != 0) ++mf; }
	for (size_t r = 0; r < ROWS; ++r) { ++mc; if (std::memcmp(&yGpu[r], &yCpu[r], sizeof(D)) != 0) ++mf; }
	for (size_t i = 0; i < prodGpu.size(); ++i) { ++mc; if (std::memcmp(&prodGpu.data()[i], &prodCpu.data()[i], sizeof(D)) != 0) ++mf; }
	outChecks += mc;
	outFails += mf;

	char b1[64], b2[64], b3[64], b4[64];
	const double mib = static_cast<double>(w.byteSize()) / (1024.0 * 1024.0);
	const double cpuElemMs = std::chrono::duration<double, std::milli>(cElem - c0).count();
	const double cpuMvMs = std::chrono::duration<double, std::milli>(cMv - cElem).count();
	const double cpuMmMs = std::chrono::duration<double, std::milli>(cMm - cMv).count();
	std::printf("  UMatrix<%zu,%zu> 600,000-Weight GPU vs CPU (%.2f MiB, sizeof=%zu):\n", L, R, mib, sizeof(D));
	std::printf("    4x elem (600k) : GPU %6.2f ms vs CPU %6.2f ms\n", gElemMs, cpuElemMs);
	std::printf("    matVec (600k)  : GPU %6.2f ms vs CPU %6.2f ms  [%s] y[0]=%s (cpu %s)\n",
		gMvMs, cpuMvMs, (yGpu[0] == yCpu[0] ? "MATCH" : "FAIL "),
		fmtHostLRBuf(yGpu[0], b1), fmtHostLRBuf(yCpu[0], b2));
	std::printf("    matMul (2.4M)  : GPU %6.2f ms vs CPU %6.2f ms  [%s] prod[0,0]=%s (cpu %s)\n",
		gMmMs, cpuMmMs, (prodGpu(0, 0) == prodCpu(0, 0) ? "MATCH" : "FAIL "),
		fmtHostLRBuf(prodGpu(0, 0), b3), fmtHostLRBuf(prodCpu(0, 0), b4));
	std::printf("    checks=%ld fails=%ld\n", mc, mf);

	// Also verify 16x16 __shared__ tiled matMul bit-exact parity against CPU!
	{
		UMatrix<L, R> tiledGpu(ROWS, RHS_COLS);
		dim3 tBlk(16, 16);
		dim3 tGrd(static_cast<unsigned>((RHS_COLS + 15) / 16), static_cast<unsigned>((ROWS + 15) / 16));
		CUDA_CHECK(cudaMemset(d_prod.ptr, 0, prodGpu.size() * sizeof(D)));
		CudaEvent te0, te1;
		CUDA_CHECK(te0.create());
		CUDA_CHECK(te1.create());
		CUDA_CHECK(cudaEventRecord(te0.ev));
		umatrix_matmul_tiled_kernel<L, R, 16><<<tGrd, tBlk>>>(d_w.ptr, d_rhs.ptr, d_prod.ptr, ROWS, COLS, RHS_COLS);
		CUDA_CHECK(cudaGetLastError());
		CUDA_CHECK(cudaEventRecord(te1.ev));
		CUDA_CHECK(cudaDeviceSynchronize());
		float gTiledMs = 0.0f;
		CUDA_CHECK(cudaEventElapsedTime(&gTiledMs, te0.ev, te1.ev));
		CUDA_CHECK(cudaMemcpy(tiledGpu.data(), d_prod.ptr, prodGpu.size() * sizeof(D), cudaMemcpyDeviceToHost));
		long tiledFails = 0;
		for (size_t i = 0; i < tiledGpu.size(); ++i)
		{
			++outChecks;
			if (tiledGpu.data()[i] != prodCpu.data()[i]) { ++outFails; ++tiledFails; }
		}
		std::printf("  [UMatrix<%zu,%zu> tiled-16x16] matMul: GPU %.2f ms vs naive %.2f ms | fails=%ld\n",
			L, R, gTiledMs, gMmMs, tiledFails);
	}
	// Edge tiled parity: K=0 (zero inner dim), 17x19x23 partial tiles, carry/saturation values.
	{
		// K=0: output must be all canonical zero.
		constexpr size_t ER = 17, EK = 19, EC = 23;
		UMatrix<L, R> eZeroOut(ER, EC);
		CudaBuf<D> d_ez;
		CUDA_CHECK(d_ez.alloc(ER * EC));
		D fillOne{};
		fillOne.setLeftPair(L - 1, 7u);
		std::vector<D> initOne(ER * EC, fillOne);
		CUDA_CHECK(cudaMemcpy(d_ez.ptr, initOne.data(), ER * EC * sizeof(D), cudaMemcpyHostToDevice));
		dim3 eBlk(16, 16);
		dim3 eGrd(static_cast<unsigned>((EC + 15) / 16), static_cast<unsigned>((ER + 15) / 16));
		umatrix_matmul_tiled_kernel<L, R, 16><<<eGrd, eBlk>>>(nullptr, nullptr, d_ez.ptr, ER, 0, EC);
		CUDA_CHECK(cudaGetLastError());
		CUDA_CHECK(cudaDeviceSynchronize());
		CUDA_CHECK(cudaMemcpy(eZeroOut.data(), d_ez.ptr, ER * EC * sizeof(D), cudaMemcpyDeviceToHost));
		long k0Fails = 0;
		D zRef{};
		for (size_t i = 0; i < ER * EC; ++i)
		{
			++outChecks;
			if (std::memcmp(&eZeroOut.data()[i], &zRef, sizeof(D)) != 0) { ++outFails; ++k0Fails; }
		}

		// 17x19x23 with carry, negative, and saturation-boundary values.
		UMatrix<L, R> ea(ER, EK), eb(EK, EC), eCpu(ER, EC), eGpu(ER, EC);
		D dmax{};
		for (size_t k = 0; k < L; ++k) dmax.setLeftPair(k, 99u);
		for (size_t k = 0; k < R; ++k) dmax.setRightPair(k, 99u);
		D dmin = dmax; dmin.setSignRaw(true);
		D dtick{}; dtick.setRightPair(R - 1, 1u);
		for (size_t r = 0; r < ER; ++r)
			for (size_t c = 0; c < EK; ++c)
			{
				const size_t idx = (r * EK + c) % 7;
				ea(r, c) = (idx == 0) ? dmax : (idx == 1) ? dmin : (idx == 2) ? dtick : (idx == 3) ? zRef : D::fromDouble(static_cast<double>(static_cast<int>((r + c) % 11) - 5) * 33.33);
			}
		for (size_t r = 0; r < EK; ++r)
			for (size_t c = 0; c < EC; ++c)
			{
				const size_t idx = (r * EC + c) % 7;
				eb(r, c) = (idx == 0) ? dmax : (idx == 1) ? (-dtick) : (idx == 2) ? D::fromDouble(0.5) : (idx == 3) ? zRef : D::fromDouble(static_cast<double>(static_cast<int>((r * 3 + c) % 13) - 6) * 1.25);
			}
		ea.matMulInto(eb, eCpu);
		CudaBuf<D> d_ea, d_eb, d_ec;
		CUDA_CHECK(d_ea.alloc(ea.size()));
		CUDA_CHECK(d_eb.alloc(eb.size()));
		CUDA_CHECK(d_ec.alloc(eGpu.size()));
		CUDA_CHECK(cudaMemcpy(d_ea.ptr, ea.data(), ea.size() * sizeof(D), cudaMemcpyHostToDevice));
		CUDA_CHECK(cudaMemcpy(d_eb.ptr, eb.data(), eb.size() * sizeof(D), cudaMemcpyHostToDevice));
		umatrix_matmul_tiled_kernel<L, R, 16><<<eGrd, eBlk>>>(d_ea.ptr, d_eb.ptr, d_ec.ptr, ER, EK, EC);
		CUDA_CHECK(cudaGetLastError());
		CUDA_CHECK(cudaDeviceSynchronize());
		CUDA_CHECK(cudaMemcpy(eGpu.data(), d_ec.ptr, eGpu.size() * sizeof(D), cudaMemcpyDeviceToHost));
		long edgeFails = 0;
		for (size_t i = 0; i < eGpu.size(); ++i)
		{
			++outChecks;
			if (std::memcmp(&eGpu.data()[i], &eCpu.data()[i], sizeof(D)) != 0) { ++outFails; ++edgeFails; }
		}
		std::printf("  [UMatrix<%zu,%zu> tiled edges] K=0 fails=%ld | 17x19x23 sat/carry fails=%ld\n",
			L, R, k0Fails, edgeFails);
	}
	return 0;
}


template <size_t L, size_t R>
static int runZeroLossScalarCudaParity(long& outChecks, long& outFails)
{
	using D = UDecimal<L, R>;
	using W1 = UDecimal<L + 1, R>;
	using W2 = UDecimal<2 * L, 2 * R>;
	using DR = typename D::DivRemResult;
	const size_t N = 4096;

	// Hoist all host allocations once.
	std::vector<D> ha(N), hb(N);
	std::vector<W1> gAw(N), gSw(N);
	std::vector<W2> gMw(N);
	std::vector<DR> gDr(N);
	std::vector<uint8_t> gIdOk(N, 0);

	uint64_t rng = 0xD1B54A32D192ED03ULL ^ (static_cast<uint64_t>(L) * 97u + static_cast<uint64_t>(R));
	auto nxt = [&]() noexcept -> D {
		D v;
		rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
		bool neg = (rng & 1ULL) != 0;
		for (size_t i = 0; i < L; ++i) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; v.setLeftPair(i, static_cast<uint8_t>(rng % 100ULL)); }
		for (size_t i = 0; i < R; ++i) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; v.setRightPair(i, static_cast<uint8_t>(rng % 100ULL)); }
		v.setSignRaw(neg);
		return v;
	};
	// Directed edge cases in slots 0..7
	D dmax, dmin, done, dthree, dtk, dz;
	for (size_t i = 0; i < L; ++i) { dmax.setLeftPair(i, 99); dmin.setLeftPair(i, 99); }
	for (size_t i = 0; i < R; ++i) { dmax.setRightPair(i, 99); dmin.setRightPair(i, 99); }
	dmin.setSignRaw(true);
	done.setLeftPair(L - 1, 1);
	dthree.setLeftPair(L - 1, 3);
	dtk.setRightPair(R - 1, 1);
	ha[0] = dz;    hb[0] = dz;
	ha[1] = done;  hb[1] = dz;
	ha[2] = -done; hb[2] = dz;
	ha[3] = done;  hb[3] = dthree;
	ha[4] = dmax;  hb[4] = dmax;
	ha[5] = dmin;  hb[5] = dmax;
	ha[6] = dmax;  hb[6] = dtk;
	ha[7] = -done; hb[7] = -dthree;
	for (size_t i = 8; i < N; ++i)
	{
		ha[i] = nxt();
		hb[i] = (i % 19 == 0) ? dz : nxt();
	}

	CudaBuf<D> d_a, d_b;
	CudaBuf<W1> d_aw, d_sw;
	CudaBuf<W2> d_mw;
	CudaBuf<DR> d_dr;
	CudaBuf<uint8_t> d_id;
	CUDA_CHECK(d_a.alloc(N));
	CUDA_CHECK(d_b.alloc(N));
	CUDA_CHECK(d_aw.alloc(N));
	CUDA_CHECK(d_sw.alloc(N));
	CUDA_CHECK(d_mw.alloc(N));
	CUDA_CHECK(d_dr.alloc(N));
	CUDA_CHECK(d_id.alloc(N));

	CUDA_CHECK(cudaMemcpy(d_a.ptr, ha.data(), N * sizeof(D), cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(d_b.ptr, hb.data(), N * sizeof(D), cudaMemcpyHostToDevice));

	const int th = 256;
	const int blk = static_cast<int>((N + th - 1) / th);
	udec_add_wide_kernel<L, R><<<blk, th>>>(d_a.ptr, d_b.ptr, d_aw.ptr, N);
	udec_sub_wide_kernel<L, R><<<blk, th>>>(d_a.ptr, d_b.ptr, d_sw.ptr, N);
	udec_mul_wide_kernel<L, R><<<blk, th>>>(d_a.ptr, d_b.ptr, d_mw.ptr, N);
	udec_div_rem_kernel<L, R><<<blk, th>>>(d_a.ptr, d_b.ptr, d_dr.ptr, d_id.ptr, N);
	CUDA_CHECK(cudaGetLastError());
	CUDA_CHECK(cudaDeviceSynchronize());

	CUDA_CHECK(cudaMemcpy(gAw.data(), d_aw.ptr, N * sizeof(W1), cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(gSw.data(), d_sw.ptr, N * sizeof(W1), cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(gMw.data(), d_mw.ptr, N * sizeof(W2), cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(gDr.data(), d_dr.ptr, N * sizeof(DR), cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(gIdOk.data(), d_id.ptr, N * sizeof(uint8_t), cudaMemcpyDeviceToHost));

	long lc = 0, lf = 0;
	for (size_t i = 0; i < N; ++i)
	{
		W1 cAw = ha[i].addWide(hb[i]);
		W1 cSw = ha[i].subWide(hb[i]);
		W2 cMw = ha[i].mulWide(hb[i]);
		DR cDr = ha[i].divRem(hb[i]);
		++lc; if (std::memcmp(&gAw[i], &cAw, sizeof(W1)) != 0) ++lf;
		++lc; if (std::memcmp(&gSw[i], &cSw, sizeof(W1)) != 0) ++lf;
		++lc; if (std::memcmp(&gMw[i], &cMw, sizeof(W2)) != 0) ++lf;
		++lc; if (std::memcmp(&gDr[i].quotient, &cDr.quotient, sizeof(D)) != 0
			|| std::memcmp(&gDr[i].remainder, &cDr.remainder, sizeof(W2)) != 0
			|| gDr[i].exact != cDr.exact || gDr[i].saturated != cDr.saturated
			|| gDr[i].divByZero != cDr.divByZero || gIdOk[i] != 1u) ++lf;
	}
	outChecks += lc;
	outFails += lf;
	char b1[64], b2[64], b3[64];
	std::printf("  Zero-Loss<%zu,%zu> GPU (addWide/subWide/mulWide/divRem, %zu cases): checks=%ld fails=%ld\n",
		L, R, N, lc, lf);
	std::printf("    [%s] 1/3 -> q=%s r=%s | max*max=%s\n",
		(gIdOk[3] == 1u && gDr[3].quotient == ha[3].divRem(hb[3]).quotient) ? "MATCH" : "FAIL ",
		fmtHostLRBuf(gDr[3].quotient, b1), fmtHostLRBuf(gDr[3].remainder, b2), fmtHostLRBuf(gMw[4], b3));

	return 0;
}

template <size_t L, size_t R>
static int runUMatrixWideCudaParity(long& outChecks, long& outFails)
{
	using D = UDecimal<L, R>;
	using M = UMatrix<L, R>;
	using WS = typename M::WideScalar;
	using WM = typename M::WideMatrix;
	constexpr size_t ROWS = 600, COLS = 1000, RHS_COLS = 4, WEIGHTS = ROWS * COLS;

	M w(ROWS, COLS), x(COLS, 1), rhs(COLS, RHS_COLS);
	WM yCpu(ROWS, 1), yGpu(ROWS, 1), pCpu(ROWS, RHS_COLS), pGpu(ROWS, RHS_COLS);
	uint64_t rng = 0x517CC1B727220A95ULL ^ (static_cast<uint64_t>(L) * 211u + static_cast<uint64_t>(R));
	auto nxt = [&]() noexcept -> D {
		rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
		int32_t tk = static_cast<int32_t>(rng % 1999ULL) - 999;
		D v; bool neg = tk < 0; uint32_t mag = static_cast<uint32_t>(neg ? -tk : tk);
		v.setLeftPair(L - 1, static_cast<uint8_t>(mag / 100u));
		v.setRightPair(0, static_cast<uint8_t>(mag % 100u));
		v.setSignRaw(neg); return v;
	};
	for (size_t i = 0; i < WEIGHTS; ++i) w.data()[i] = nxt();
	for (size_t i = 0; i < COLS; ++i) x.data()[i] = nxt();
	for (size_t i = 0; i < rhs.size(); ++i) rhs.data()[i] = nxt();

	auto c0 = std::chrono::steady_clock::now();
	w.matVecWideInto(x, yCpu);
	auto c1 = std::chrono::steady_clock::now();
	w.matMulWideInto(rhs, pCpu);
	auto c2 = std::chrono::steady_clock::now();

	CudaBuf<D> d_w, d_x, d_rhs;
	CudaBuf<WS> d_y, d_p;
	CUDA_CHECK(d_w.alloc(WEIGHTS));
	CUDA_CHECK(d_x.alloc(COLS));
	CUDA_CHECK(d_rhs.alloc(rhs.size()));
	CUDA_CHECK(d_y.alloc(ROWS));
	CUDA_CHECK(d_p.alloc(pGpu.size()));
	CUDA_CHECK(cudaMemcpy(d_w.ptr, w.data(), WEIGHTS * sizeof(D), cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(d_x.ptr, x.data(), COLS * sizeof(D), cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(d_rhs.ptr, rhs.data(), rhs.size() * sizeof(D), cudaMemcpyHostToDevice));

	CudaEvent ev0, ev1, ev2;
	CUDA_CHECK(ev0.create());
	CUDA_CHECK(ev1.create());
	CUDA_CHECK(ev2.create());
	const int th = 256;
	CUDA_CHECK(cudaEventRecord(ev0.ev));
	umatrix_matvec_wide_kernel<L, R><<<static_cast<int>((ROWS + th - 1) / th), th>>>(d_w.ptr, d_x.ptr, d_y.ptr, ROWS, COLS);
	CUDA_CHECK(cudaGetLastError());
	CUDA_CHECK(cudaEventRecord(ev1.ev));
	umatrix_matmul_wide_kernel<L, R><<<static_cast<int>((pGpu.size() + th - 1) / th), th>>>(d_w.ptr, d_rhs.ptr, d_p.ptr, ROWS, COLS, RHS_COLS);
	CUDA_CHECK(cudaGetLastError());
	CUDA_CHECK(cudaEventRecord(ev2.ev));
	CUDA_CHECK(cudaGetLastError());
	CUDA_CHECK(cudaDeviceSynchronize());

	float gMvMs = 0.0f, gMmMs = 0.0f;
	CUDA_CHECK(cudaEventElapsedTime(&gMvMs, ev0.ev, ev1.ev));
	CUDA_CHECK(cudaEventElapsedTime(&gMmMs, ev1.ev, ev2.ev));
	CUDA_CHECK(cudaMemcpy(yGpu.data(), d_y.ptr, ROWS * sizeof(WS), cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(pGpu.data(), d_p.ptr, pGpu.size() * sizeof(WS), cudaMemcpyDeviceToHost));

	long lc = 0, lf = 0;
	for (size_t i = 0; i < ROWS; ++i) { ++lc; if (std::memcmp(&yGpu.data()[i], &yCpu.data()[i], sizeof(WS)) != 0) ++lf; }
	for (size_t i = 0; i < pGpu.size(); ++i) { ++lc; if (std::memcmp(&pGpu.data()[i], &pCpu.data()[i], sizeof(WS)) != 0) ++lf; }
	outChecks += lc; outFails += lf;
	double cpuMvMs = std::chrono::duration<double, std::milli>(c1 - c0).count();
	double cpuMmMs = std::chrono::duration<double, std::milli>(c2 - c1).count();
	char b1[64], b2[64], b3[64], b4[64];
	std::printf("  UMatrix<%zu,%zu> Wide 600k GPU vs CPU (-> UMatrix<%zu,%zu>, sizeof=%zu):\n",
		L, R, M::WIDE_L, M::WIDE_R, sizeof(WS));
	std::printf("    matVecWide (600k): GPU %6.2f ms vs CPU %6.2f ms  [%s] y[0]=%s (cpu %s)\n",
		gMvMs, cpuMvMs, (yGpu(0, 0) == yCpu(0, 0) ? "MATCH" : "FAIL "),
		fmtHostLRBuf(yGpu(0, 0), b1), fmtHostLRBuf(yCpu(0, 0), b2));
	std::printf("    matMulWide (2.4M): GPU %6.2f ms vs CPU %6.2f ms  [%s] p[0,0]=%s (cpu %s)\n",
		gMmMs, cpuMmMs, (pGpu(0, 0) == pCpu(0, 0) ? "MATCH" : "FAIL "),
		fmtHostLRBuf(pGpu(0, 0), b3), fmtHostLRBuf(pCpu(0, 0), b4));
	std::printf("    checks=%ld fails=%ld\n", lc, lf);

	return 0;
}

int main()
{
	int devCount = 0;
	CUDA_CHECK(cudaGetDeviceCount(&devCount));
	if (devCount <= 0)
	{
		std::printf("No CUDA devices found.\n");
		return 1;
	}
	cudaDeviceProp prop{};
	CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
	std::printf("=================================================================\n");
	std::printf("  UDecimal<2> CUDA GPU Parity Harness\n");
	std::printf("=================================================================\n");
	std::printf("  GPU Device    : %s (sm_%d%d, %zu MiB)\n",
		prop.name, prop.major, prop.minor, prop.totalGlobalMem / (1024 * 1024));

	const size_t N = 16384;
	std::vector<int32_t> ta(N), tb(N);
	const int32_t edgeA[] = { 0, 0, 1, -1, 99999999, -99999999, 99999999, 1, -1, 3, -3, 12345678, -87654321, 5000, -5000, 99999998 };
	const int32_t edgeB[] = { 0, -1, 0, 0, 0, 0, 1, 5000, 5000, 5000, 5000, 10001, 9999, 5000, -5000, 10000 };
	for (size_t i = 0; i < 16; ++i) { ta[i] = edgeA[i]; tb[i] = edgeB[i]; }
	uint64_t rng = 0x517CC1B727220A95ULL;
	auto nxt = [&]() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
	for (size_t i = 16; i < N; ++i)
	{
		int32_t a = static_cast<int32_t>(nxt() % 100000000ULL);
		int32_t b = static_cast<int32_t>(nxt() % 100000000ULL);
		if (nxt() % 5 == 0) a %= 1000;
		if (nxt() % 5 == 0) b %= 1000;
		if (nxt() % 19 == 0) b = 0;
		if (nxt() % 23 == 0) a = 0;
		if (nxt() & 1ULL) a = -a;
		if (nxt() & 1ULL) b = -b;
		ta[i] = a; tb[i] = b;
	}

	std::vector<UDecimal<2>> ha(N), hb(N);
	for (size_t i = 0; i < N; ++i) { ha[i] = fromTickHost(ta[i]); hb[i] = fromTickHost(tb[i]); }

	CudaBuf<int32_t> d_ta, d_tb, d_rt;
	CudaBuf<UDecimal<2>> d_a, d_b, d_add, d_sub, d_mul, d_div;
	CUDA_CHECK(d_ta.alloc(N));
	CUDA_CHECK(d_tb.alloc(N));
	CUDA_CHECK(d_rt.alloc(N));
	CUDA_CHECK(d_a.alloc(N));
	CUDA_CHECK(d_b.alloc(N));
	CUDA_CHECK(d_add.alloc(N));
	CUDA_CHECK(d_sub.alloc(N));
	CUDA_CHECK(d_mul.alloc(N));
	CUDA_CHECK(d_div.alloc(N));

	CUDA_CHECK(cudaMemcpy(d_ta.ptr, ta.data(), N * sizeof(int32_t), cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(d_tb.ptr, tb.data(), N * sizeof(int32_t), cudaMemcpyHostToDevice));

	const int threads = 256;
	const int blocks = static_cast<int>((N + threads - 1) / threads);
	ticks_to_udec2_kernel<<<blocks, threads>>>(d_ta.ptr, d_a.ptr, N);
	ticks_to_udec2_kernel<<<blocks, threads>>>(d_tb.ptr, d_b.ptr, N);
	udec2_to_ticks_kernel<<<blocks, threads>>>(d_a.ptr, d_rt.ptr, N);
	udec2_add_kernel<<<blocks, threads>>>(d_a.ptr, d_b.ptr, d_add.ptr, N);
	udec2_sub_kernel<<<blocks, threads>>>(d_a.ptr, d_b.ptr, d_sub.ptr, N);
	udec2_mul_kernel<<<blocks, threads>>>(d_a.ptr, d_b.ptr, d_mul.ptr, N);
	udec2_div_kernel<<<blocks, threads>>>(d_a.ptr, d_b.ptr, d_div.ptr, N);
	CUDA_CHECK(cudaGetLastError());
	CUDA_CHECK(cudaDeviceSynchronize());

	std::vector<int32_t> h_rt(N);
	std::vector<UDecimal<2>> g_a(N), g_add(N), g_sub(N), g_mul(N), g_div(N);
	CUDA_CHECK(cudaMemcpy(h_rt.data(), d_rt.ptr, N * sizeof(int32_t), cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(g_a.data(), d_a.ptr, N * sizeof(UDecimal<2>), cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(g_add.data(), d_add.ptr, N * sizeof(UDecimal<2>), cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(g_sub.data(), d_sub.ptr, N * sizeof(UDecimal<2>), cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(g_mul.data(), d_mul.ptr, N * sizeof(UDecimal<2>), cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(g_div.data(), d_div.ptr, N * sizeof(UDecimal<2>), cudaMemcpyDeviceToHost));

	long checks = 0, fails = 0;
	Sha256 hash;
	for (size_t i = 0; i < N; ++i)
	{
		UDecimal<2> c_add = ha[i] + hb[i];
		UDecimal<2> c_sub = ha[i] - hb[i];
		UDecimal<2> c_mul = ha[i] * hb[i];
		UDecimal<2> c_div = ha[i] / hb[i];
		++checks; if (std::memcmp(&g_a[i], &ha[i], sizeof(UDecimal<2>)) != 0) ++fails;
		++checks; if (h_rt[i] != ta[i]) ++fails;
		++checks; if (std::memcmp(&g_add[i], &c_add, sizeof(UDecimal<2>)) != 0) ++fails;
		++checks; if (std::memcmp(&g_sub[i], &c_sub, sizeof(UDecimal<2>)) != 0) ++fails;
		++checks; if (std::memcmp(&g_mul[i], &c_mul, sizeof(UDecimal<2>)) != 0) ++fails;
		++checks; if (std::memcmp(&g_div[i], &c_div, sizeof(UDecimal<2>)) != 0) ++fails;
		hash.update(&g_add[i], sizeof(UDecimal<2>));
		hash.update(&g_sub[i], sizeof(UDecimal<2>));
		hash.update(&g_mul[i], sizeof(UDecimal<2>));
		hash.update(&g_div[i], sizeof(UDecimal<2>));
	}

	std::printf("-----------------------------------------------------------------\n");
	std::printf("  Live GPU vs CPU Sample Equations (UDecimal<2> native on GPU):\n");
	const size_t sampleIdxs[] = {0, 1, 2, 17, 127, 1023, 8191, N - 1};
	char ba[32], bb[32], bga[32], bca[32], bgm[32], bgd[32];
	for (size_t idx : sampleIdxs)
	{
		if (idx >= N) continue;
		UDecimal<2> c_add = ha[idx] + hb[idx];
		UDecimal<2> c_sub = ha[idx] - hb[idx];
		UDecimal<2> c_mul = ha[idx] * hb[idx];
		UDecimal<2> c_div = ha[idx] / hb[idx];
		bool ok = (g_add[idx] == c_add) && (g_sub[idx] == c_sub)
			&& (g_mul[idx] == c_mul) && (g_div[idx] == c_div)
			&& (g_a[idx] == ha[idx]) && (h_rt[idx] == ta[idx]);
		std::printf("  [%s] idx=%5zu | %s + %s = %s (cpu %s) | * = %s | / = %s\n",
			ok ? "MATCH" : "FAIL ", idx,
			fmtHostBuf(ha[idx], ba), fmtHostBuf(hb[idx], bb),
			fmtHostBuf(g_add[idx], bga), fmtHostBuf(c_add, bca),
			fmtHostBuf(g_mul[idx], bgm), fmtHostBuf(g_div[idx], bgd));
	}
	std::printf("-----------------------------------------------------------------\n");
	std::printf("  Cases tested  : %zu (6 kernels: conv x2, +, -, *, /)\n", N);
	std::printf("  checks=%ld fails=%ld\n", checks, fails);
	std::printf("  CUDA_SHA256=%s\n", hash.hex().c_str());
	std::printf("-----------------------------------------------------------------\n");

	// RAII buffers free automatically on scope exit.

	long matChecks = 0, matFails = 0;
	std::printf("  Live UMatrix 600,000-Weight GPU vs CPU Parity & Timing:\n");
	if (runUMatrixCudaParity<2, 2>(matChecks, matFails) != 0) return 2;
	if (runUMatrixCudaParity<2, 4>(matChecks, matFails) != 0) return 2;
	std::printf("  UMATRIX_CUDA checks=%ld fails=%ld\n", matChecks, matFails);
	std::printf("-----------------------------------------------------------------\n");
	long zlChecks = 0, zlFails = 0;
	std::printf("  Live Zero-Loss Primitives & Wide UMatrix GPU vs CPU Parity:\n");
	if (runZeroLossScalarCudaParity<2, 2>(zlChecks, zlFails) != 0) return 2;
	if (runZeroLossScalarCudaParity<2, 4>(zlChecks, zlFails) != 0) return 2;
	if (runUMatrixWideCudaParity<2, 2>(zlChecks, zlFails) != 0) return 2;
	std::printf("  ZEROLOSS_CUDA checks=%ld fails=%ld\n", zlChecks, zlFails);
	std::printf("=================================================================\n");
	return (fails + matFails + zlFails) ? 1 : 0;
}
