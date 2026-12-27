// udecimal_cuda_parity.cu
// Live GPU vs CPU bit-exact parity harness for UDecimal<2> CUDA kernels.
// Compiles UDecimal<2> arithmetic natively on GPU via UDEC_HD methods.
//
// Credits:
// David Rittenhouse - Jaydee Wetwork
// ELFIE - Meta Muse Wonder AI
// GIZMO - OpenAI ChatGPT Sol 6.2
// GADGET - OpenAI ChatGPT Astra 6.3
// CORTANA - Grok Bot by SpaceX SI
// HELIUM - Google Gemini

#include "UDecimal.h"
#include "UDecimal_cuda.cuh"

#include <cuda_runtime.h>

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
		std::printf("CUDA ERROR at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
		return 2; \
	} \
} while (0)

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

	int32_t *d_ta = nullptr, *d_tb = nullptr, *d_rt = nullptr;
	UDecimal<2> *d_a = nullptr, *d_b = nullptr, *d_add = nullptr, *d_sub = nullptr, *d_mul = nullptr, *d_div = nullptr;
	CUDA_CHECK(cudaMalloc(&d_ta, N * sizeof(int32_t)));
	CUDA_CHECK(cudaMalloc(&d_tb, N * sizeof(int32_t)));
	CUDA_CHECK(cudaMalloc(&d_rt, N * sizeof(int32_t)));
	CUDA_CHECK(cudaMalloc(&d_a, N * sizeof(UDecimal<2>)));
	CUDA_CHECK(cudaMalloc(&d_b, N * sizeof(UDecimal<2>)));
	CUDA_CHECK(cudaMalloc(&d_add, N * sizeof(UDecimal<2>)));
	CUDA_CHECK(cudaMalloc(&d_sub, N * sizeof(UDecimal<2>)));
	CUDA_CHECK(cudaMalloc(&d_mul, N * sizeof(UDecimal<2>)));
	CUDA_CHECK(cudaMalloc(&d_div, N * sizeof(UDecimal<2>)));

	CUDA_CHECK(cudaMemcpy(d_ta, ta.data(), N * sizeof(int32_t), cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(d_tb, tb.data(), N * sizeof(int32_t), cudaMemcpyHostToDevice));

	const int threads = 256;
	const int blocks = static_cast<int>((N + threads - 1) / threads);
	ticks_to_udec2_kernel<<<blocks, threads>>>(d_ta, d_a, N);
	ticks_to_udec2_kernel<<<blocks, threads>>>(d_tb, d_b, N);
	udec2_to_ticks_kernel<<<blocks, threads>>>(d_a, d_rt, N);
	udec2_add_kernel<<<blocks, threads>>>(d_a, d_b, d_add, N);
	udec2_sub_kernel<<<blocks, threads>>>(d_a, d_b, d_sub, N);
	udec2_mul_kernel<<<blocks, threads>>>(d_a, d_b, d_mul, N);
	udec2_div_kernel<<<blocks, threads>>>(d_a, d_b, d_div, N);
	CUDA_CHECK(cudaGetLastError());
	CUDA_CHECK(cudaDeviceSynchronize());

	std::vector<int32_t> h_rt(N);
	std::vector<UDecimal<2>> g_a(N), g_add(N), g_sub(N), g_mul(N), g_div(N);
	CUDA_CHECK(cudaMemcpy(h_rt.data(), d_rt, N * sizeof(int32_t), cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(g_a.data(), d_a, N * sizeof(UDecimal<2>), cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(g_add.data(), d_add, N * sizeof(UDecimal<2>), cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(g_sub.data(), d_sub, N * sizeof(UDecimal<2>), cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(g_mul.data(), d_mul, N * sizeof(UDecimal<2>), cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(g_div.data(), d_div, N * sizeof(UDecimal<2>), cudaMemcpyDeviceToHost));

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
	std::printf("=================================================================\n");

	cudaFree(d_ta); cudaFree(d_tb); cudaFree(d_rt);
	cudaFree(d_a); cudaFree(d_b);
	cudaFree(d_add); cudaFree(d_sub); cudaFree(d_mul); cudaFree(d_div);
	return fails ? 1 : 0;
}
