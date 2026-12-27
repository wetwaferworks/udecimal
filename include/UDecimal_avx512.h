// UDecimal_avx512.h
// Opt-in AVX-512 inline-assembly backend for UDecimal<2> conversions and
// arithmetic (+, -, *, /) plus 16-wide ZMM batch operations.
//
// Design:
//   - Portable scalar C++ is the default unless UDEC_ENABLE_AVX512 is defined
//     (CMake: -DUDEC_AVX512=ON).
//   - Runtime dispatch checks CPUID leaf 1 OSXSAVE, XGETBV(0) ZMM state (0xE6),
//     and CPUID leaf 7 AVX-512F + AVX-512BW + AVX-512VL + AVX-512DQ so even an
//     AVX-512-enabled binary runs safely on non-AVX-512 CPUs (no SIGILL).
//   - GCC/Clang x86-64 builds execute real AT&T __asm__ volatile ZMM kernels
//     marked __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq"))).
//   - MSVC x64 builds (where Microsoft forbids inline asm) execute the matching
//     _mm512_* intrinsics path under the same runtime CPUID+XGETBV gate.
//   - Every kernel is bit-exact against scalar UDecimal<2> (RNE half-to-even,
//     saturation at +-9999.9999, no -0, div-by-zero saturates, 0/0 == 0).
//
// Credits:
// David Rittenhouse - Jaydee Wetwork
// ELFIE - Meta Muse Wonder AI
// GIZMO - OpenAI ChatGPT Sol 6.2
// GADGET - OpenAI ChatGPT Astra 6.3
// CORTANA - Grok Bot by SpaceX SI
// HELIUM - Google Gemini

#ifndef UDECIMAL_AVX512_H
#define UDECIMAL_AVX512_H

#include "UDecimal.h"
#include <cstdint>
#include <cstddef>
#include <atomic>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_AMD64))
#  include <intrin.h>
#  include <immintrin.h>
#endif

enum class UDecBackend : int
{
	Auto = 0,
	Scalar = 1,
	Avx512 = 2
};

struct UDecCpuInfo
{
	bool is_x86_64;
	bool max_leaf_ok;
	bool osxsave;
	bool xcr0_zmm;
	bool avx512f;
	bool avx512bw;
	bool avx512vl;
	bool avx512dq;
	bool usable;
	uint64_t xcr0;
};

namespace udec_detail {

static constexpr int32_t UDEC2_MAX_TICK = 99999999;
static constexpr int32_t UDEC2_MIN_TICK = -99999999;

inline std::atomic<int>& backend_state() noexcept
{
	static std::atomic<int> st(static_cast<int>(UDecBackend::Auto));
	return st;
}

inline std::atomic<uint64_t>& hook_call_counter() noexcept
{
	static std::atomic<uint64_t> cnt(0);
	return cnt;
}

inline UDecCpuInfo query_cpu_info() noexcept
{
	UDecCpuInfo info{};
#if (defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64))
	info.is_x86_64 = true;
#  if defined(_MSC_VER)
	int regs[4] = {0, 0, 0, 0};
	__cpuidex(regs, 0, 0);
	uint32_t max_leaf = static_cast<uint32_t>(regs[0]);
	info.max_leaf_ok = (max_leaf >= 7u);
	if (max_leaf >= 1u)
	{
		__cpuidex(regs, 1, 0);
		info.osxsave = ((static_cast<uint32_t>(regs[2]) & (1u << 27)) != 0u);
	}
	if (info.osxsave)
	{
		info.xcr0 = _xgetbv(0);
		info.xcr0_zmm = ((info.xcr0 & 0xE6ULL) == 0xE6ULL);
	}
	if (info.max_leaf_ok)
	{
		__cpuidex(regs, 7, 0);
		uint32_t ebx = static_cast<uint32_t>(regs[1]);
		info.avx512f  = ((ebx & (1u << 16)) != 0u);
		info.avx512dq = ((ebx & (1u << 17)) != 0u);
		info.avx512bw = ((ebx & (1u << 30)) != 0u);
		info.avx512vl = ((ebx & (1u << 31)) != 0u);
	}
#  elif defined(__GNUC__) || defined(__clang__)
	uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
	uint32_t max_leaf = 0;
	__asm__ volatile(
		"cpuid"
		: "=a"(max_leaf), "=b"(ebx), "=c"(ecx), "=d"(edx)
		: "a"(0u), "c"(0u)
	);
	info.max_leaf_ok = (max_leaf >= 7u);
	if (max_leaf >= 1u)
	{
		__asm__ volatile(
			"cpuid"
			: "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx)
			: "a"(1u), "c"(0u)
		);
		info.osxsave = ((ecx & (1u << 27)) != 0u);
	}
	if (info.osxsave)
	{
		uint32_t xlo = 0, xhi = 0;
		__asm__ volatile(
			"xgetbv"
			: "=a"(xlo), "=d"(xhi)
			: "c"(0u)
		);
		info.xcr0 = (static_cast<uint64_t>(xhi) << 32) | xlo;
		info.xcr0_zmm = ((info.xcr0 & 0xE6ULL) == 0xE6ULL);
	}
	if (info.max_leaf_ok)
	{
		__asm__ volatile(
			"cpuid"
			: "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx)
			: "a"(7u), "c"(0u)
		);
		info.avx512f  = ((ebx & (1u << 16)) != 0u);
		info.avx512dq = ((ebx & (1u << 17)) != 0u);
		info.avx512bw = ((ebx & (1u << 30)) != 0u);
		info.avx512vl = ((ebx & (1u << 31)) != 0u);
	}
#  endif
	info.usable = info.max_leaf_ok && info.osxsave && info.xcr0_zmm &&
		info.avx512f && info.avx512bw && info.avx512vl && info.avx512dq;
#endif
	return info;
}

inline const UDecCpuInfo& cached_cpu_info() noexcept
{
	static const UDecCpuInfo info = query_cpu_info();
	return info;
}

// ---------- Scalar reference kernels (always bit-exact) ----------

inline int32_t udec2_bytes_to_tick_scalar(
	uint8_t l0, uint8_t l1, uint8_t r0, uint8_t r1, uint8_t sg) noexcept
{
	int32_t mag = ((static_cast<int32_t>(l0) * 100 + static_cast<int32_t>(l1)) * 100
		+ static_cast<int32_t>(r0)) * 100 + static_cast<int32_t>(r1);
	return (sg != 0 && mag != 0) ? -mag : mag;
}

inline void tick_to_udec2_bytes_scalar(
	int32_t t, uint8_t& l0, uint8_t& l1, uint8_t& r0, uint8_t& r1, uint8_t& sg) noexcept
{
	if (t > UDEC2_MAX_TICK) t = UDEC2_MAX_TICK;
	if (t < UDEC2_MIN_TICK) t = UDEC2_MIN_TICK;
	sg = (t < 0) ? 1u : 0u;
	uint32_t m = static_cast<uint32_t>(t < 0 ? -t : t);
	r1 = static_cast<uint8_t>(m % 100u); m /= 100u;
	r0 = static_cast<uint8_t>(m % 100u); m /= 100u;
	l1 = static_cast<uint8_t>(m % 100u); m /= 100u;
	l0 = static_cast<uint8_t>(m);
}

inline int32_t udec2_add_tick_scalar(int32_t a, int32_t b) noexcept
{
	int32_t s = a + b;
	if (s > UDEC2_MAX_TICK) s = UDEC2_MAX_TICK;
	if (s < UDEC2_MIN_TICK) s = UDEC2_MIN_TICK;
	return s;
}

inline int32_t udec2_sub_tick_scalar(int32_t a, int32_t b) noexcept
{
	int32_t s = a - b;
	if (s > UDEC2_MAX_TICK) s = UDEC2_MAX_TICK;
	if (s < UDEC2_MIN_TICK) s = UDEC2_MIN_TICK;
	return s;
}

inline int32_t udec2_mul_tick_scalar(int32_t a, int32_t b) noexcept
{
	if (a == 0 || b == 0) return 0;
	const bool neg = (a < 0) != (b < 0);
	const uint64_t aa = static_cast<uint64_t>(a < 0 ? -static_cast<int64_t>(a) : static_cast<int64_t>(a));
	const uint64_t bb = static_cast<uint64_t>(b < 0 ? -static_cast<int64_t>(b) : static_cast<int64_t>(b));
	const uint64_t p = aa * bb;
	uint64_t q = p / 10000ULL;
	const uint64_t rem = p % 10000ULL;
	if (rem > 5000ULL || (rem == 5000ULL && (q & 1ULL))) ++q;
	if (q > static_cast<uint64_t>(UDEC2_MAX_TICK)) q = static_cast<uint64_t>(UDEC2_MAX_TICK);
	int32_t out = static_cast<int32_t>(q);
	return (neg && out != 0) ? -out : out;
}

inline int32_t udec2_div_tick_scalar(int32_t a, int32_t b) noexcept
{
	if (b == 0)
	{
		if (a == 0) return 0;
		return (a < 0) ? UDEC2_MIN_TICK : UDEC2_MAX_TICK;
	}
	if (a == 0) return 0;
	const bool neg = (a < 0) != (b < 0);
	const uint64_t aa = static_cast<uint64_t>(a < 0 ? -static_cast<int64_t>(a) : static_cast<int64_t>(a));
	const uint64_t bb = static_cast<uint64_t>(b < 0 ? -static_cast<int64_t>(b) : static_cast<int64_t>(b));
	const uint64_t num = aa * 10000ULL;
	uint64_t q = num / bb;
	const uint64_t rem = num % bb;
	const uint64_t twice = rem * 2ULL;
	if (twice > bb || (twice == bb && (q & 1ULL))) ++q;
	if (q > static_cast<uint64_t>(UDEC2_MAX_TICK)) q = static_cast<uint64_t>(UDEC2_MAX_TICK);
	int32_t out = static_cast<int32_t>(q);
	return (neg && out != 0) ? -out : out;
}

// ---------- Hardware AVX-512 kernels ----------

#if defined(UDEC_ENABLE_AVX512) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))

#  define UDEC_HAS_AVX512_IMPL 1
#  define UDEC_AVX512_IMPL_NAME "x86-64 inline assembly (AT&T ZMM)"
#  define UDEC_AVX512_TARGET __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq")))

// Convert 16 unpacked UDecimal<2> lanes -> 16 signed int32_t ticks.
UDEC_AVX512_TARGET
inline void udec2_to_ticks_16_hw(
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

// Convert 16 signed int32_t ticks -> 16 unpacked UDecimal<2> lanes (clamped, no -0).
UDEC_AVX512_TARGET
inline void ticks_to_udec2_16_hw(
	const int32_t in[16],
	uint8_t l0[16], uint8_t l1[16],
	uint8_t r0[16], uint8_t r1[16],
	uint8_t sg[16]) noexcept
{
	const int32_t cmax = UDEC2_MAX_TICK;
	const int32_t cmin = UDEC2_MIN_TICK;
	const int32_t c100 = 100;
	const uint64_t m100 = 1374389535ULL;
	const uint32_t odd_mask = 0xAAAAu;
	__asm__ volatile(
		"vmovdqu32    (%[in]), %%zmm0\n\t"
		"vpbroadcastd %[cmax], %%zmm1\n\t"
		"vpbroadcastd %[cmin], %%zmm2\n\t"
		"vpminsd      %%zmm1, %%zmm0, %%zmm0\n\t"
		"vpmaxsd      %%zmm2, %%zmm0, %%zmm0\n\t"
		"vpxord       %%zmm3, %%zmm3, %%zmm3\n\t"
		"vpcmpd       $1, %%zmm3, %%zmm0, %%k1\n\t"
		"vpmovm2b     %%k1, %%xmm4\n\t"
		"vpabsb       %%xmm4, %%xmm4\n\t"
		"vmovdqu8     %%xmm4, (%[sg])\n\t"
		"vpabsd       %%zmm0, %%zmm0\n\t"
		"vpbroadcastq %[m100], %%zmm1\n\t"
		"vpbroadcastd %[c100], %%zmm2\n\t"
		"kmovw        %[om], %%k2\n\t"
		// Step 1: r1 = x % 100, q1 = x / 100
		"vpmuludq     %%zmm1, %%zmm0, %%zmm4\n\t"
		"vpsrlq       $37, %%zmm4, %%zmm4\n\t"
		"vpsrlq       $32, %%zmm0, %%zmm5\n\t"
		"vpmuludq     %%zmm1, %%zmm5, %%zmm5\n\t"
		"vpsrlq       $5, %%zmm5, %%zmm5\n\t"
		"vpblendmd    %%zmm5, %%zmm4, %%zmm4 %{%%k2%}\n\t"
		"vpmulld      %%zmm2, %%zmm4, %%zmm6\n\t"
		"vpsubd       %%zmm6, %%zmm0, %%zmm6\n\t"
		"vpmovdb      %%zmm6, (%[r1])\n\t"
		// Step 2: r0 = q1 % 100, q2 = q1 / 100
		"vmovdqa32    %%zmm4, %%zmm0\n\t"
		"vpmuludq     %%zmm1, %%zmm0, %%zmm4\n\t"
		"vpsrlq       $37, %%zmm4, %%zmm4\n\t"
		"vpsrlq       $32, %%zmm0, %%zmm5\n\t"
		"vpmuludq     %%zmm1, %%zmm5, %%zmm5\n\t"
		"vpsrlq       $5, %%zmm5, %%zmm5\n\t"
		"vpblendmd    %%zmm5, %%zmm4, %%zmm4 %{%%k2%}\n\t"
		"vpmulld      %%zmm2, %%zmm4, %%zmm6\n\t"
		"vpsubd       %%zmm6, %%zmm0, %%zmm6\n\t"
		"vpmovdb      %%zmm6, (%[r0])\n\t"
		// Step 3: l1 = q2 % 100, l0 = q2 / 100
		"vmovdqa32    %%zmm4, %%zmm0\n\t"
		"vpmuludq     %%zmm1, %%zmm0, %%zmm4\n\t"
		"vpsrlq       $37, %%zmm4, %%zmm4\n\t"
		"vpsrlq       $32, %%zmm0, %%zmm5\n\t"
		"vpmuludq     %%zmm1, %%zmm5, %%zmm5\n\t"
		"vpsrlq       $5, %%zmm5, %%zmm5\n\t"
		"vpblendmd    %%zmm5, %%zmm4, %%zmm4 %{%%k2%}\n\t"
		"vpmulld      %%zmm2, %%zmm4, %%zmm6\n\t"
		"vpsubd       %%zmm6, %%zmm0, %%zmm6\n\t"
		"vpmovdb      %%zmm6, (%[l1])\n\t"
		"vpmovdb      %%zmm4, (%[l0])\n\t"
		:
		: [in]"r"(in), [l0]"r"(l0), [l1]"r"(l1), [r0]"r"(r0), [r1]"r"(r1), [sg]"r"(sg),
		  [cmax]"m"(cmax), [cmin]"m"(cmin), [c100]"m"(c100), [m100]"m"(m100), [om]"r"(odd_mask)
		: "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "k1", "k2", "memory"
	);
}

// 16-wide saturating add in ZMM.
UDEC_AVX512_TARGET
inline void udec2_add_16_hw(const int32_t a[16], const int32_t b[16], int32_t out[16]) noexcept
{
	const int32_t cmax = UDEC2_MAX_TICK;
	const int32_t cmin = UDEC2_MIN_TICK;
	__asm__ volatile(
		"vmovdqu32    (%[a]), %%zmm0\n\t"
		"vpaddd       (%[b]), %%zmm0, %%zmm0\n\t"
		"vpbroadcastd %[cmax], %%zmm1\n\t"
		"vpbroadcastd %[cmin], %%zmm2\n\t"
		"vpminsd      %%zmm1, %%zmm0, %%zmm0\n\t"
		"vpmaxsd      %%zmm2, %%zmm0, %%zmm0\n\t"
		"vmovdqu32    %%zmm0, (%[out])\n\t"
		:
		: [a]"r"(a), [b]"r"(b), [out]"r"(out), [cmax]"m"(cmax), [cmin]"m"(cmin)
		: "zmm0", "zmm1", "zmm2", "memory"
	);
}

// 16-wide saturating subtract in ZMM.
UDEC_AVX512_TARGET
inline void udec2_sub_16_hw(const int32_t a[16], const int32_t b[16], int32_t out[16]) noexcept
{
	const int32_t cmax = UDEC2_MAX_TICK;
	const int32_t cmin = UDEC2_MIN_TICK;
	__asm__ volatile(
		"vmovdqu32    (%[a]), %%zmm0\n\t"
		"vpsubd       (%[b]), %%zmm0, %%zmm0\n\t"
		"vpbroadcastd %[cmax], %%zmm1\n\t"
		"vpbroadcastd %[cmin], %%zmm2\n\t"
		"vpminsd      %%zmm1, %%zmm0, %%zmm0\n\t"
		"vpmaxsd      %%zmm2, %%zmm0, %%zmm0\n\t"
		"vmovdqu32    %%zmm0, (%[out])\n\t"
		:
		: [a]"r"(a), [b]"r"(b), [out]"r"(out), [cmax]"m"(cmax), [cmin]"m"(cmin)
		: "zmm0", "zmm1", "zmm2", "memory"
	);
}

// 8-wide exact RNE multiply in ZMM (called twice for 16 lanes).
UDEC_AVX512_TARGET
inline void udec2_mul_8_hw(const int32_t a[8], const int32_t b[8], int32_t out[8]) noexcept
{
	const int64_t c_zero  = 0LL;
	const int64_t c_one   = 1LL;
	const int64_t c_max   = UDEC2_MAX_TICK;
	const int64_t c_scale = 10000LL;
	const int64_t c_half  = 5000LL;
	const uint64_t c_satp = 999999995000ULL;
	const double c_scaled = 10000.0;
	__asm__ volatile(
		"vpmovsxdq    (%[a]), %%zmm0\n\t"
		"vpmovsxdq    (%[b]), %%zmm1\n\t"
		"vpbroadcastq %[cz], %%zmm9\n\t"
		"vpxorq       %%zmm1, %%zmm0, %%zmm2\n\t"
		"vpcmpq       $1, %%zmm9, %%zmm2, %%k3\n\t"
		"vpabsq       %%zmm0, %%zmm0\n\t"
		"vpabsq       %%zmm1, %%zmm1\n\t"
		"vpmuludq     %%zmm1, %%zmm0, %%zmm3\n\t"
		"vpbroadcastq %[csatp], %%zmm10\n\t"
		"vpcmpuq      $5, %%zmm10, %%zmm3, %%k4\n\t"
		"vmovdqa64    %%zmm9, %%zmm3 %{%%k4%}\n\t"
		"vcvtqq2pd    %%zmm3, %%zmm4\n\t"
		"vbroadcastsd %[csd], %%zmm11\n\t"
		"vdivpd       %%zmm11, %%zmm4, %%zmm4\n\t"
		"vcvttpd2uqq  %%zmm4, %%zmm5\n\t"
		"vpbroadcastq %[csc], %%zmm12\n\t"
		"vpmuludq     %%zmm12, %%zmm5, %%zmm6\n\t"
		"vpsubq       %%zmm6, %%zmm3, %%zmm6\n\t"
		"vpbroadcastq %[c1], %%zmm13\n\t"
		"vpcmpq       $1, %%zmm9, %%zmm6, %%k1\n\t"
		"vpsubq       %%zmm13, %%zmm5, %%zmm5 %{%%k1%}\n\t"
		"vpaddq       %%zmm12, %%zmm6, %%zmm6 %{%%k1%}\n\t"
		"vpcmpq       $5, %%zmm12, %%zmm6, %%k1\n\t"
		"vpaddq       %%zmm13, %%zmm5, %%zmm5 %{%%k1%}\n\t"
		"vpsubq       %%zmm12, %%zmm6, %%zmm6 %{%%k1%}\n\t"
		"vpbroadcastq %[chf], %%zmm14\n\t"
		"vpcmpq       $6, %%zmm14, %%zmm6, %%k1\n\t"
		"vpcmpq       $0, %%zmm14, %%zmm6, %%k2\n\t"
		"vptestmq     %%zmm13, %%zmm5, %%k2 %{%%k2%}\n\t"
		"korb         %%k2, %%k1, %%k1\n\t"
		"vpaddq       %%zmm13, %%zmm5, %%zmm5 %{%%k1%}\n\t"
		"vpbroadcastq %[cmax], %%zmm15\n\t"
		"vpminuq      %%zmm15, %%zmm5, %%zmm5\n\t"
		"vmovdqa64    %%zmm15, %%zmm5 %{%%k4%}\n\t"
		"vpsubq       %%zmm5, %%zmm9, %%zmm5 %{%%k3%}\n\t"
		"vpmovqd      %%zmm5, (%[out])\n\t"
		:
		: [a]"r"(a), [b]"r"(b), [out]"r"(out),
		  [cz]"m"(c_zero), [c1]"m"(c_one), [cmax]"m"(c_max),
		  [csc]"m"(c_scale), [chf]"m"(c_half), [csatp]"m"(c_satp), [csd]"m"(c_scaled)
		: "zmm0","zmm1","zmm2","zmm3","zmm4","zmm5","zmm6",
		  "zmm9","zmm10","zmm11","zmm12","zmm13","zmm14","zmm15",
		  "k1","k2","k3","k4","memory"
	);
}

// 8-wide exact RNE divide in ZMM (called twice for 16 lanes).
UDEC_AVX512_TARGET
inline void udec2_div_8_hw(const int32_t a[8], const int32_t b[8], int32_t out[8]) noexcept
{
	const int64_t c_zero  = 0LL;
	const int64_t c_one   = 1LL;
	const int64_t c_max   = UDEC2_MAX_TICK;
	const int64_t c_min   = UDEC2_MIN_TICK;
	const int64_t c_scale = 10000LL;
	__asm__ volatile(
		"vpmovsxdq    (%[a]), %%zmm0\n\t"
		"vpmovsxdq    (%[b]), %%zmm1\n\t"
		"vpbroadcastq %[cz], %%zmm9\n\t"
		"vpbroadcastq %[c1], %%zmm10\n\t"
		"vpbroadcastq %[cmax], %%zmm11\n\t"
		"vpbroadcastq %[cmin], %%zmm12\n\t"
		"vpbroadcastq %[csc], %%zmm13\n\t"
		"vpcmpq       $0, %%zmm9, %%zmm1, %%k5\n\t"
		"vpcmpq       $0, %%zmm9, %%zmm0, %%k6\n\t"
		"vpcmpq       $1, %%zmm9, %%zmm0, %%k7\n\t"
		"vpxorq       %%zmm1, %%zmm0, %%zmm2\n\t"
		"vpcmpq       $1, %%zmm9, %%zmm2, %%k3\n\t"
		"vpabsq       %%zmm0, %%zmm0\n\t"
		"vpabsq       %%zmm1, %%zmm1\n\t"
		"vmovdqa64    %%zmm10, %%zmm1 %{%%k5%}\n\t"
		"vpmuludq     %%zmm13, %%zmm1, %%zmm2\n\t"
		"vpcmpuq      $5, %%zmm2, %%zmm0, %%k4\n\t"
		"vpmuludq     %%zmm13, %%zmm0, %%zmm3\n\t"
		"vmovdqa64    %%zmm9, %%zmm3 %{%%k4%}\n\t"
		"vcvtqq2pd    %%zmm3, %%zmm4\n\t"
		"vcvtqq2pd    %%zmm1, %%zmm5\n\t"
		"vdivpd       %%zmm5, %%zmm4, %%zmm4\n\t"
		"vcvttpd2uqq  %%zmm4, %%zmm6\n\t"
		"vpmuludq     %%zmm1, %%zmm6, %%zmm7\n\t"
		"vpsubq       %%zmm7, %%zmm3, %%zmm7\n\t"
		"vpcmpq       $1, %%zmm9, %%zmm7, %%k1\n\t"
		"vpsubq       %%zmm10, %%zmm6, %%zmm6 %{%%k1%}\n\t"
		"vpaddq       %%zmm1, %%zmm7, %%zmm7 %{%%k1%}\n\t"
		"vpcmpq       $5, %%zmm1, %%zmm7, %%k1\n\t"
		"vpaddq       %%zmm10, %%zmm6, %%zmm6 %{%%k1%}\n\t"
		"vpsubq       %%zmm1, %%zmm7, %%zmm7 %{%%k1%}\n\t"
		"vpaddq       %%zmm7, %%zmm7, %%zmm7\n\t"
		"vpcmpq       $6, %%zmm1, %%zmm7, %%k1\n\t"
		"vpcmpq       $0, %%zmm1, %%zmm7, %%k2\n\t"
		"vptestmq     %%zmm10, %%zmm6, %%k2 %{%%k2%}\n\t"
		"korb         %%k2, %%k1, %%k1\n\t"
		"vpaddq       %%zmm10, %%zmm6, %%zmm6 %{%%k1%}\n\t"
		"vpminuq      %%zmm11, %%zmm6, %%zmm6\n\t"
		"vmovdqa64    %%zmm11, %%zmm6 %{%%k4%}\n\t"
		"vpsubq       %%zmm6, %%zmm9, %%zmm6 %{%%k3%}\n\t"
		"vmovdqa64    %%zmm11, %%zmm6 %{%%k5%}\n\t"
		"kandb        %%k7, %%k5, %%k1\n\t"
		"vmovdqa64    %%zmm12, %%zmm6 %{%%k1%}\n\t"
		"kandb        %%k6, %%k5, %%k2\n\t"
		"vmovdqa64    %%zmm9, %%zmm6 %{%%k2%}\n\t"
		"vpmovqd      %%zmm6, (%[out])\n\t"
		:
		: [a]"r"(a), [b]"r"(b), [out]"r"(out),
		  [cz]"m"(c_zero), [c1]"m"(c_one), [cmax]"m"(c_max), [cmin]"m"(c_min), [csc]"m"(c_scale)
		: "zmm0","zmm1","zmm2","zmm3","zmm4","zmm5","zmm6","zmm7",
		  "zmm9","zmm10","zmm11","zmm12","zmm13",
		  "k1","k2","k3","k4","k5","k6","k7","memory"
	);
}

UDEC_AVX512_TARGET
inline void udec2_mul_16_hw(const int32_t a[16], const int32_t b[16], int32_t out[16]) noexcept
{
	udec2_mul_8_hw(a, b, out);
	udec2_mul_8_hw(a + 8, b + 8, out + 8);
}

UDEC_AVX512_TARGET
inline void udec2_div_16_hw(const int32_t a[16], const int32_t b[16], int32_t out[16]) noexcept
{
	udec2_div_8_hw(a, b, out);
	udec2_div_8_hw(a + 8, b + 8, out + 8);
}

#elif defined(UDEC_ENABLE_AVX512) && defined(_MSC_VER) && (defined(_M_X64) || defined(_M_AMD64))

#  define UDEC_HAS_AVX512_IMPL 1
#  define UDEC_AVX512_IMPL_NAME "MSVC x64 _mm512 intrinsics (no global /arch:AVX512, runtime CPUID+XGETBV gated)"

__declspec(noinline) inline void udec2_to_ticks_16_hw(
	const uint8_t l0[16], const uint8_t l1[16],
	const uint8_t r0[16], const uint8_t r1[16],
	const uint8_t sg[16], int32_t out[16]) noexcept
{
	const __m512i v100 = _mm512_set1_epi32(100);
	__m512i vl0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(l0)));
	__m512i vl1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(l1)));
	__m512i vr0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r0)));
	__m512i vr1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r1)));
	__m512i t = _mm512_add_epi32(_mm512_mullo_epi32(vl0, v100), vl1);
	t = _mm512_add_epi32(_mm512_mullo_epi32(t, v100), vr0);
	t = _mm512_add_epi32(_mm512_mullo_epi32(t, v100), vr1);
	__m128i vsg = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sg));
	__mmask16 kneg = _mm_test_epi8_mask(vsg, vsg);
	t = _mm512_mask_sub_epi32(t, kneg, _mm512_setzero_si512(), t);
	_mm512_storeu_si512(out, t);
}

__declspec(noinline) inline void ticks_to_udec2_16_hw(
	const int32_t in[16],
	uint8_t l0[16], uint8_t l1[16],
	uint8_t r0[16], uint8_t r1[16],
	uint8_t sg[16]) noexcept
{
	__m512i x = _mm512_loadu_si512(in);
	x = _mm512_min_epi32(x, _mm512_set1_epi32(UDEC2_MAX_TICK));
	x = _mm512_max_epi32(x, _mm512_set1_epi32(UDEC2_MIN_TICK));
	__mmask16 kneg = _mm512_cmplt_epi32_mask(x, _mm512_setzero_si512());
	__m128i s = _mm_abs_epi8(_mm_movm_epi8(kneg));
	_mm_storeu_si128(reinterpret_cast<__m128i*>(sg), s);
	__m512i m = _mm512_abs_epi32(x);
	const __m512i vm = _mm512_set1_epi64(1374389535LL);
	const __m512i v100 = _mm512_set1_epi32(100);
	auto div100 = [&](__m512i v, __m512i& q, __m512i& r) {
		__m512i qe = _mm512_srli_epi64(_mm512_mul_epu32(v, vm), 37);
		__m512i qo = _mm512_srli_epi64(_mm512_mul_epu32(_mm512_srli_epi64(v, 32), vm), 5);
		q = _mm512_mask_blend_epi32(0xAAAAu, qe, qo);
		r = _mm512_sub_epi32(v, _mm512_mullo_epi32(q, v100));
	};
	__m512i q, r;
	div100(m, q, r); _mm512_mask_cvtepi32_storeu_epi8(r1, 0xFFFFu, r);
	div100(q, q, r); _mm512_mask_cvtepi32_storeu_epi8(r0, 0xFFFFu, r);
	div100(q, q, r); _mm512_mask_cvtepi32_storeu_epi8(l1, 0xFFFFu, r);
	_mm512_mask_cvtepi32_storeu_epi8(l0, 0xFFFFu, q);
}

__declspec(noinline) inline void udec2_add_16_hw(const int32_t a[16], const int32_t b[16], int32_t out[16]) noexcept
{
	__m512i s = _mm512_add_epi32(_mm512_loadu_si512(a), _mm512_loadu_si512(b));
	s = _mm512_min_epi32(s, _mm512_set1_epi32(UDEC2_MAX_TICK));
	s = _mm512_max_epi32(s, _mm512_set1_epi32(UDEC2_MIN_TICK));
	_mm512_storeu_si512(out, s);
}

__declspec(noinline) inline void udec2_sub_16_hw(const int32_t a[16], const int32_t b[16], int32_t out[16]) noexcept
{
	__m512i s = _mm512_sub_epi32(_mm512_loadu_si512(a), _mm512_loadu_si512(b));
	s = _mm512_min_epi32(s, _mm512_set1_epi32(UDEC2_MAX_TICK));
	s = _mm512_max_epi32(s, _mm512_set1_epi32(UDEC2_MIN_TICK));
	_mm512_storeu_si512(out, s);
}

__declspec(noinline) inline void udec2_mul_8_hw(const int32_t a[8], const int32_t b[8], int32_t out[8]) noexcept
{
	__m512i va = _mm512_cvtepi32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a)));
	__m512i vb = _mm512_cvtepi32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b)));
	const __m512i vz = _mm512_setzero_si512();
	const __m512i v1 = _mm512_set1_epi64(1);
	const __m512i vmax = _mm512_set1_epi64(UDEC2_MAX_TICK);
	const __m512i vsc = _mm512_set1_epi64(10000);
	const __m512i vhf = _mm512_set1_epi64(5000);
	__mmask8 kneg = _mm512_cmplt_epi64_mask(_mm512_xor_si512(va, vb), vz);
	va = _mm512_abs_epi64(va);
	vb = _mm512_abs_epi64(vb);
	__m512i p = _mm512_mul_epu32(va, vb);
	__mmask8 ksat = _mm512_cmpge_epu64_mask(p, _mm512_set1_epi64(999999995000LL));
	p = _mm512_mask_mov_epi64(p, ksat, vz);
	__m512i q = _mm512_cvttpd_epu64(_mm512_div_pd(_mm512_cvtepi64_pd(p), _mm512_set1_pd(10000.0)));
	__m512i rem = _mm512_sub_epi64(p, _mm512_mul_epu32(q, vsc));
	__mmask8 klo = _mm512_cmplt_epi64_mask(rem, vz);
	q = _mm512_mask_sub_epi64(q, klo, q, v1);
	rem = _mm512_mask_add_epi64(rem, klo, rem, vsc);
	__mmask8 khi = _mm512_cmpge_epi64_mask(rem, vsc);
	q = _mm512_mask_add_epi64(q, khi, q, v1);
	rem = _mm512_mask_sub_epi64(rem, khi, rem, vsc);
	__mmask8 kgt = _mm512_cmpgt_epi64_mask(rem, vhf);
	__mmask8 keq = _mm512_cmpeq_epi64_mask(rem, vhf);
	__mmask8 kup = static_cast<__mmask8>(kgt | _mm512_mask_test_epi64_mask(keq, q, v1));
	q = _mm512_mask_add_epi64(q, kup, q, v1);
	q = _mm512_min_epu64(q, vmax);
	q = _mm512_mask_mov_epi64(q, ksat, vmax);
	q = _mm512_mask_sub_epi64(q, kneg, vz, q);
	_mm256_storeu_si256(reinterpret_cast<__m256i*>(out), _mm512_cvtepi64_epi32(q));
}

__declspec(noinline) inline void udec2_div_8_hw(const int32_t a[8], const int32_t b[8], int32_t out[8]) noexcept
{
	__m512i va = _mm512_cvtepi32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a)));
	__m512i vb = _mm512_cvtepi32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b)));
	const __m512i vz = _mm512_setzero_si512();
	const __m512i v1 = _mm512_set1_epi64(1);
	const __m512i vmax = _mm512_set1_epi64(UDEC2_MAX_TICK);
	const __m512i vmin = _mm512_set1_epi64(UDEC2_MIN_TICK);
	const __m512i vsc = _mm512_set1_epi64(10000);
	__mmask8 kbz = _mm512_cmpeq_epi64_mask(vb, vz);
	__mmask8 kaz = _mm512_cmpeq_epi64_mask(va, vz);
	__mmask8 kan = _mm512_cmplt_epi64_mask(va, vz);
	__mmask8 kneg = _mm512_cmplt_epi64_mask(_mm512_xor_si512(va, vb), vz);
	va = _mm512_abs_epi64(va);
	vb = _mm512_mask_mov_epi64(_mm512_abs_epi64(vb), kbz, v1);
	__mmask8 ksat = _mm512_cmpge_epu64_mask(va, _mm512_mul_epu32(vb, vsc));
	__m512i num = _mm512_mask_mov_epi64(_mm512_mul_epu32(va, vsc), ksat, vz);
	__m512i q = _mm512_cvttpd_epu64(_mm512_div_pd(_mm512_cvtepi64_pd(num), _mm512_cvtepi64_pd(vb)));
	__m512i rem = _mm512_sub_epi64(num, _mm512_mul_epu32(vb, q));
	__mmask8 klo = _mm512_cmplt_epi64_mask(rem, vz);
	q = _mm512_mask_sub_epi64(q, klo, q, v1);
	rem = _mm512_mask_add_epi64(rem, klo, rem, vb);
	__mmask8 khi = _mm512_cmpge_epi64_mask(rem, vb);
	q = _mm512_mask_add_epi64(q, khi, q, v1);
	rem = _mm512_mask_sub_epi64(rem, khi, rem, vb);
	__m512i twice = _mm512_add_epi64(rem, rem);
	__mmask8 kgt = _mm512_cmpgt_epi64_mask(twice, vb);
	__mmask8 keq = _mm512_cmpeq_epi64_mask(twice, vb);
	__mmask8 kup = static_cast<__mmask8>(kgt | _mm512_mask_test_epi64_mask(keq, q, v1));
	q = _mm512_mask_add_epi64(q, kup, q, v1);
	q = _mm512_min_epu64(q, vmax);
	q = _mm512_mask_mov_epi64(q, ksat, vmax);
	q = _mm512_mask_sub_epi64(q, kneg, vz, q);
	q = _mm512_mask_mov_epi64(q, kbz, vmax);
	q = _mm512_mask_mov_epi64(q, static_cast<__mmask8>(kbz & kan), vmin);
	q = _mm512_mask_mov_epi64(q, static_cast<__mmask8>(kbz & kaz), vz);
	_mm256_storeu_si256(reinterpret_cast<__m256i*>(out), _mm512_cvtepi64_epi32(q));
}

inline void udec2_mul_16_hw(const int32_t a[16], const int32_t b[16], int32_t out[16]) noexcept
{
	udec2_mul_8_hw(a, b, out);
	udec2_mul_8_hw(a + 8, b + 8, out + 8);
}

inline void udec2_div_16_hw(const int32_t a[16], const int32_t b[16], int32_t out[16]) noexcept
{
	udec2_div_8_hw(a, b, out);
	udec2_div_8_hw(a + 8, b + 8, out + 8);
}

#else
#  define UDEC_HAS_AVX512_IMPL 0
#  define UDEC_AVX512_IMPL_NAME "scalar-only (non-x86-64 or unsupported compiler)"
#endif

} // namespace udec_detail

// ---------- Public Runtime Backend Selector API ----------

inline const UDecCpuInfo& udec_cpu_info() noexcept { return udec_detail::cached_cpu_info(); }
inline bool udec_cpu_has_avx512() noexcept { return udec_detail::cached_cpu_info().usable; }
inline constexpr bool udec_avx512_compiled_in() noexcept { return (UDEC_HAS_AVX512_IMPL != 0); }
inline const char* udec_avx512_impl_name() noexcept { return UDEC_AVX512_IMPL_NAME; }

inline void udec_set_backend(UDecBackend b) noexcept
{
	udec_detail::backend_state().store(static_cast<int>(b), std::memory_order_relaxed);
}
inline UDecBackend udec_get_backend() noexcept
{
	return static_cast<UDecBackend>(udec_detail::backend_state().load(std::memory_order_relaxed));
}
inline UDecBackend udec_effective_backend() noexcept
{
#if UDEC_HAS_AVX512_IMPL
	UDecBackend req = udec_get_backend();
	if (req == UDecBackend::Scalar) return UDecBackend::Scalar;
	if (udec_cpu_has_avx512()) return UDecBackend::Avx512;
#endif
	return UDecBackend::Scalar;
}
inline const char* udec_backend_name(UDecBackend b) noexcept
{
	switch (b)
	{
		case UDecBackend::Auto:   return "Auto";
		case UDecBackend::Scalar: return "Scalar";
		case UDecBackend::Avx512: return "Avx512";
	}
	return "Unknown";
}
inline uint64_t udec_avx512_hook_calls() noexcept
{
	return udec_detail::hook_call_counter().load(std::memory_order_relaxed);
}
inline void udec_reset_avx512_hook_calls() noexcept
{
	udec_detail::hook_call_counter().store(0, std::memory_order_relaxed);
}

// ---------- Batch Conversion & Arithmetic API (UDecimal<2>) ----------

inline void udec2_to_ticks_scalar(const UDecimal<2>* in, int32_t* out, size_t n) noexcept
{
	for (size_t i = 0; i < n; ++i)
		out[i] = udec_detail::udec2_bytes_to_tick_scalar(
			in[i].leftPair(0), in[i].leftPair(1),
			in[i].rightPair(0), in[i].rightPair(1),
			in[i].getSign() ? 1u : 0u);
}

inline void ticks_to_udec2_scalar(const int32_t* in, UDecimal<2>* out, size_t n) noexcept
{
	for (size_t i = 0; i < n; ++i)
	{
		uint8_t l0, l1, r0, r1, sg;
		udec_detail::tick_to_udec2_bytes_scalar(in[i], l0, l1, r0, r1, sg);
		out[i].setLeftPair(0, l0); out[i].setLeftPair(1, l1);
		out[i].setRightPair(0, r0); out[i].setRightPair(1, r1);
		out[i].setSignRaw(sg != 0);
	}
}

inline void udec2_add_ticks_scalar(const int32_t* a, const int32_t* b, int32_t* out, size_t n) noexcept
{
	for (size_t i = 0; i < n; ++i) out[i] = udec_detail::udec2_add_tick_scalar(a[i], b[i]);
}
inline void udec2_sub_ticks_scalar(const int32_t* a, const int32_t* b, int32_t* out, size_t n) noexcept
{
	for (size_t i = 0; i < n; ++i) out[i] = udec_detail::udec2_sub_tick_scalar(a[i], b[i]);
}
inline void udec2_mul_ticks_scalar(const int32_t* a, const int32_t* b, int32_t* out, size_t n) noexcept
{
	for (size_t i = 0; i < n; ++i) out[i] = udec_detail::udec2_mul_tick_scalar(a[i], b[i]);
}
inline void udec2_div_ticks_scalar(const int32_t* a, const int32_t* b, int32_t* out, size_t n) noexcept
{
	for (size_t i = 0; i < n; ++i) out[i] = udec_detail::udec2_div_tick_scalar(a[i], b[i]);
}

inline void udec2_to_ticks_batch(const UDecimal<2>* in, int32_t* out, size_t n) noexcept
{
#if UDEC_HAS_AVX512_IMPL
	if (udec_effective_backend() == UDecBackend::Avx512)
	{
		alignas(64) uint8_t l0[16], l1[16], r0[16], r1[16], sg[16];
		alignas(64) int32_t tmp[16];
		size_t i = 0;
		for (; i + 16 <= n; i += 16)
		{
			for (size_t k = 0; k < 16; ++k)
			{
				l0[k] = in[i + k].leftPair(0); l1[k] = in[i + k].leftPair(1);
				r0[k] = in[i + k].rightPair(0); r1[k] = in[i + k].rightPair(1);
				sg[k] = in[i + k].getSign() ? 1u : 0u;
			}
			udec_detail::udec2_to_ticks_16_hw(l0, l1, r0, r1, sg, out + i);
		}
		if (i < n)
		{
			size_t rem = n - i;
			for (size_t k = 0; k < 16; ++k)
			{
				if (k < rem)
				{
					l0[k] = in[i + k].leftPair(0); l1[k] = in[i + k].leftPair(1);
					r0[k] = in[i + k].rightPair(0); r1[k] = in[i + k].rightPair(1);
					sg[k] = in[i + k].getSign() ? 1u : 0u;
				}
				else { l0[k] = l1[k] = r0[k] = r1[k] = sg[k] = 0; }
			}
			udec_detail::udec2_to_ticks_16_hw(l0, l1, r0, r1, sg, tmp);
			for (size_t k = 0; k < rem; ++k) out[i + k] = tmp[k];
		}
		return;
	}
#endif
	udec2_to_ticks_scalar(in, out, n);
}

inline void ticks_to_udec2_batch(const int32_t* in, UDecimal<2>* out, size_t n) noexcept
{
#if UDEC_HAS_AVX512_IMPL
	if (udec_effective_backend() == UDecBackend::Avx512)
	{
		alignas(64) uint8_t l0[16], l1[16], r0[16], r1[16], sg[16];
		alignas(64) int32_t tmp[16];
		size_t i = 0;
		for (; i + 16 <= n; i += 16)
		{
			for (size_t k = 0; k < 16; ++k) tmp[k] = in[i + k];
			udec_detail::ticks_to_udec2_16_hw(tmp, l0, l1, r0, r1, sg);
			for (size_t k = 0; k < 16; ++k)
			{
				out[i + k].setLeftPair(0, l0[k]); out[i + k].setLeftPair(1, l1[k]);
				out[i + k].setRightPair(0, r0[k]); out[i + k].setRightPair(1, r1[k]);
				out[i + k].setSignRaw(sg[k] != 0);
			}
		}
		if (i < n)
		{
			size_t rem = n - i;
			for (size_t k = 0; k < 16; ++k) tmp[k] = (k < rem) ? in[i + k] : 0;
			udec_detail::ticks_to_udec2_16_hw(tmp, l0, l1, r0, r1, sg);
			for (size_t k = 0; k < rem; ++k)
			{
				out[i + k].setLeftPair(0, l0[k]); out[i + k].setLeftPair(1, l1[k]);
				out[i + k].setRightPair(0, r0[k]); out[i + k].setRightPair(1, r1[k]);
				out[i + k].setSignRaw(sg[k] != 0);
			}
		}
		return;
	}
#endif
	ticks_to_udec2_scalar(in, out, n);
}

enum class UDecOpKind { Add, Sub, Mul, Div };

inline void udec2_op_batch_impl(
	UDecOpKind op, const UDecimal<2>* a, const UDecimal<2>* b, UDecimal<2>* out, size_t n) noexcept
{
#if UDEC_HAS_AVX512_IMPL
	if (udec_effective_backend() == UDecBackend::Avx512)
	{
		alignas(64) uint8_t l0[16], l1[16], r0[16], r1[16], sg[16];
		alignas(64) int32_t ta[16], tb[16], tr[16];
		size_t i = 0;
		while (i < n)
		{
			size_t chunk = (n - i >= 16) ? 16 : (n - i);
			for (size_t k = 0; k < 16; ++k)
			{
				if (k < chunk)
				{
					l0[k] = a[i + k].leftPair(0); l1[k] = a[i + k].leftPair(1);
					r0[k] = a[i + k].rightPair(0); r1[k] = a[i + k].rightPair(1);
					sg[k] = a[i + k].getSign() ? 1u : 0u;
				}
				else { l0[k] = l1[k] = r0[k] = r1[k] = sg[k] = 0; }
			}
			udec_detail::udec2_to_ticks_16_hw(l0, l1, r0, r1, sg, ta);
			for (size_t k = 0; k < 16; ++k)
			{
				if (k < chunk)
				{
					l0[k] = b[i + k].leftPair(0); l1[k] = b[i + k].leftPair(1);
					r0[k] = b[i + k].rightPair(0); r1[k] = b[i + k].rightPair(1);
					sg[k] = b[i + k].getSign() ? 1u : 0u;
				}
				else { l0[k] = l1[k] = r0[k] = r1[k] = sg[k] = 0; }
			}
			udec_detail::udec2_to_ticks_16_hw(l0, l1, r0, r1, sg, tb);
			switch (op)
			{
				case UDecOpKind::Add: udec_detail::udec2_add_16_hw(ta, tb, tr); break;
				case UDecOpKind::Sub: udec_detail::udec2_sub_16_hw(ta, tb, tr); break;
				case UDecOpKind::Mul: udec_detail::udec2_mul_16_hw(ta, tb, tr); break;
				case UDecOpKind::Div: udec_detail::udec2_div_16_hw(ta, tb, tr); break;
			}
			udec_detail::ticks_to_udec2_16_hw(tr, l0, l1, r0, r1, sg);
			for (size_t k = 0; k < chunk; ++k)
			{
				out[i + k].setLeftPair(0, l0[k]); out[i + k].setLeftPair(1, l1[k]);
				out[i + k].setRightPair(0, r0[k]); out[i + k].setRightPair(1, r1[k]);
				out[i + k].setSignRaw(sg[k] != 0);
			}
			i += chunk;
		}
		return;
	}
#endif
	for (size_t i = 0; i < n; ++i)
	{
		int32_t ta = udec_detail::udec2_bytes_to_tick_scalar(
			a[i].leftPair(0), a[i].leftPair(1), a[i].rightPair(0), a[i].rightPair(1), a[i].getSign() ? 1u : 0u);
		int32_t tb = udec_detail::udec2_bytes_to_tick_scalar(
			b[i].leftPair(0), b[i].leftPair(1), b[i].rightPair(0), b[i].rightPair(1), b[i].getSign() ? 1u : 0u);
		int32_t tr = 0;
		switch (op)
		{
			case UDecOpKind::Add: tr = udec_detail::udec2_add_tick_scalar(ta, tb); break;
			case UDecOpKind::Sub: tr = udec_detail::udec2_sub_tick_scalar(ta, tb); break;
			case UDecOpKind::Mul: tr = udec_detail::udec2_mul_tick_scalar(ta, tb); break;
			case UDecOpKind::Div: tr = udec_detail::udec2_div_tick_scalar(ta, tb); break;
		}
		uint8_t l0, l1, r0, r1, sg;
		udec_detail::tick_to_udec2_bytes_scalar(tr, l0, l1, r0, r1, sg);
		out[i].setLeftPair(0, l0); out[i].setLeftPair(1, l1);
		out[i].setRightPair(0, r0); out[i].setRightPair(1, r1);
		out[i].setSignRaw(sg != 0);
	}
}

inline void udec2_add_batch(const UDecimal<2>* a, const UDecimal<2>* b, UDecimal<2>* out, size_t n) noexcept
{
	udec2_op_batch_impl(UDecOpKind::Add, a, b, out, n);
}
inline void udec2_sub_batch(const UDecimal<2>* a, const UDecimal<2>* b, UDecimal<2>* out, size_t n) noexcept
{
	udec2_op_batch_impl(UDecOpKind::Sub, a, b, out, n);
}
inline void udec2_mul_batch(const UDecimal<2>* a, const UDecimal<2>* b, UDecimal<2>* out, size_t n) noexcept
{
	udec2_op_batch_impl(UDecOpKind::Mul, a, b, out, n);
}
inline void udec2_div_batch(const UDecimal<2>* a, const UDecimal<2>* b, UDecimal<2>* out, size_t n) noexcept
{
	udec2_op_batch_impl(UDecOpKind::Div, a, b, out, n);
}

// ---------- Opt-in operator hook definitions (UDecimal<2> +, -, *, /) ----------

#if defined(UDEC_ENABLE_AVX512) && !defined(__CUDA_ARCH__)
namespace udec_detail {

inline bool avx512_hook_op5(UDecOpKind op, const uint8_t a[5], const uint8_t b[5], uint8_t out[5]) noexcept
{
#  if UDEC_HAS_AVX512_IMPL
	if (udec_effective_backend() != UDecBackend::Avx512) return false;
	alignas(64) uint8_t l0[16]{}, l1[16]{}, r0[16]{}, r1[16]{}, sg[16]{};
	alignas(64) int32_t ta[16]{}, tb[16]{}, tr[16]{};
	l0[0] = a[0]; l1[0] = a[1]; r0[0] = a[2]; r1[0] = a[3]; sg[0] = a[4];
	udec2_to_ticks_16_hw(l0, l1, r0, r1, sg, ta);
	l0[0] = b[0]; l1[0] = b[1]; r0[0] = b[2]; r1[0] = b[3]; sg[0] = b[4];
	udec2_to_ticks_16_hw(l0, l1, r0, r1, sg, tb);
	switch (op)
	{
		case UDecOpKind::Add: udec2_add_16_hw(ta, tb, tr); break;
		case UDecOpKind::Sub: udec2_sub_16_hw(ta, tb, tr); break;
		case UDecOpKind::Mul: udec2_mul_16_hw(ta, tb, tr); break;
		case UDecOpKind::Div: udec2_div_16_hw(ta, tb, tr); break;
	}
	ticks_to_udec2_16_hw(tr, l0, l1, r0, r1, sg);
	out[0] = l0[0]; out[1] = l1[0]; out[2] = r0[0]; out[3] = r1[0]; out[4] = sg[0];
	hook_call_counter().fetch_add(1, std::memory_order_relaxed);
	return true;
#  else
	(void)op; (void)a; (void)b; (void)out;
	return false;
#  endif
}

inline bool avx512_try_add5(const uint8_t a[5], const uint8_t b[5], uint8_t out[5]) noexcept
{
	return avx512_hook_op5(UDecOpKind::Add, a, b, out);
}
inline bool avx512_try_sub5(const uint8_t a[5], const uint8_t b[5], uint8_t out[5]) noexcept
{
	return avx512_hook_op5(UDecOpKind::Sub, a, b, out);
}
inline bool avx512_try_mul5(const uint8_t a[5], const uint8_t b[5], uint8_t out[5]) noexcept
{
	return avx512_hook_op5(UDecOpKind::Mul, a, b, out);
}
inline bool avx512_try_div5(const uint8_t a[5], const uint8_t b[5], uint8_t out[5]) noexcept
{
	return avx512_hook_op5(UDecOpKind::Div, a, b, out);
}

} // namespace udec_detail
#endif

#endif // UDECIMAL_AVX512_H
