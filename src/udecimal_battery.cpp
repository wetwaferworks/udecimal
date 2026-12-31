// udecimal_battery.cpp
// Portable console adversarial & fuzz test battery for UDecimal.h.
// Compiles cleanly under MSVC (/W4), GCC (-Wall -Wextra -Wpedantic), and Clang.
//
// Flags:
//   --backend auto|scalar|avx512|avx2|avx|sse42|neon  Force runtime backend
//   --quiet-hash                  Print compact summary + SHA-256 only
//   --dump <path>                 Write full canonical transcript to <path>
//   --cases <path>                Export arithmetic cases for external verification
//   --test-large-n                Run UDecimal<20000> multiply & divide stack check
//   --avx512-count <N>            Batch parity count for Section [6] (default: 100000)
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
#include "UMatrix.h"

#include <chrono>
#include <climits>
#include <cstdint>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

// ---------- Minimal portable SHA-256 ----------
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
			w[i] = (uint32_t(p[4 * i]) << 24) | (uint32_t(p[4 * i + 1]) << 16)
				| (uint32_t(p[4 * i + 2]) << 8) | uint32_t(p[4 * i + 3]);
		for (int i = 16; i < 64; ++i)
		{
			uint32_t s0 = ro(w[i - 15], 7) ^ ro(w[i - 15], 18) ^ (w[i - 15] >> 3);
			uint32_t s1 = ro(w[i - 2], 17) ^ ro(w[i - 2], 19) ^ (w[i - 2] >> 10);
			w[i] = w[i - 16] + s0 + w[i - 7] + s1;
		}
		uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
		for (int i = 0; i < 64; ++i)
		{
			uint32_t S1 = ro(e, 6) ^ ro(e, 11) ^ ro(e, 25);
			uint32_t ch = (e & f) ^ (~e & g);
			uint32_t t1 = hh + S1 + ch + k[i] + w[i];
			uint32_t S0 = ro(a, 2) ^ ro(a, 13) ^ ro(a, 22);
			uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
			uint32_t t2 = S0 + mj;
			hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
		}
		h[0] += a; h[1] += b; h[2] += c; h[3] += d;
		h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
	}
	void update(const void* data, size_t n) noexcept
	{
		const uint8_t* p = static_cast<const uint8_t*>(data);
		for (size_t i = 0; i < n; ++i)
		{
			buf[bl++] = p[i];
			++len;
			if (bl == 64) { block(buf); bl = 0; }
		}
	}
	void update(const std::string& s) noexcept { update(s.data(), s.size()); }
	std::string hex()
	{
		uint64_t bits = len * 8ULL;
		buf[bl++] = 0x80u;
		if (bl > 56) { while (bl < 64) buf[bl++] = 0; block(buf); bl = 0; }
		while (bl < 56) buf[bl++] = 0;
		for (int i = 7; i >= 0; --i) buf[bl++] = static_cast<uint8_t>(bits >> (8 * i));
		block(buf);
		char out[65];
		for (int i = 0; i < 8; ++i) std::snprintf(out + 8 * i, 9, "%08x", h[i]);
		return std::string(out, 64);
	}
};

// ---------- Portable unsigned/signed 128-bit integer (no __int128 needed) ----------
struct U128
{
	uint64_t lo = 0;
	uint64_t hi = 0;

	U128() = default;
	U128(uint64_t l, uint64_t h = 0) : lo(l), hi(h) {}

	bool isZero() const noexcept { return lo == 0 && hi == 0; }
	bool operator==(const U128& o) const noexcept { return lo == o.lo && hi == o.hi; }
	bool operator!=(const U128& o) const noexcept { return !(*this == o); }
	bool operator<(const U128& o) const noexcept { return hi != o.hi ? hi < o.hi : lo < o.lo; }
	bool operator>(const U128& o) const noexcept { return o < *this; }
	bool operator<=(const U128& o) const noexcept { return !(o < *this); }
	bool operator>=(const U128& o) const noexcept { return !(*this < o); }

	U128 operator+(const U128& o) const noexcept
	{
		uint64_t nl = lo + o.lo;
		uint64_t c = (nl < lo) ? 1ULL : 0ULL;
		return U128(nl, hi + o.hi + c);
	}
	U128 operator-(const U128& o) const noexcept
	{
		uint64_t nl = lo - o.lo;
		uint64_t b = (lo < o.lo) ? 1ULL : 0ULL;
		return U128(nl, hi - o.hi - b);
	}
	U128 operator<<(int s) const noexcept
	{
		if (s == 0) return *this;
		if (s >= 128) return U128(0, 0);
		if (s >= 64) return U128(0, lo << (s - 64));
		return U128(lo << s, (hi << s) | (lo >> (64 - s)));
	}
	U128 operator>>(int s) const noexcept
	{
		if (s == 0) return *this;
		if (s >= 128) return U128(0, 0);
		if (s >= 64) return U128(hi >> (s - 64), 0);
		return U128((lo >> s) | (hi << (64 - s)), hi >> s);
	}
	static U128 mul64(uint64_t a, uint64_t b) noexcept
	{
		uint64_t a0 = a & 0xFFFFFFFFULL, a1 = a >> 32;
		uint64_t b0 = b & 0xFFFFFFFFULL, b1 = b >> 32;
		uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
		uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
		uint64_t lo = (p00 & 0xFFFFFFFFULL) | (mid << 32);
		uint64_t hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
		return U128(lo, hi);
	}
	U128 operator*(const U128& o) const noexcept
	{
		U128 r = mul64(lo, o.lo);
		r.hi += lo * o.hi + hi * o.lo;
		return r;
	}
	static void divmod(U128 a, U128 b, U128& q, U128& r) noexcept
	{
		q = U128(0, 0);
		r = U128(0, 0);
		for (int i = 127; i >= 0; --i)
		{
			r = r << 1;
			uint64_t bit = (i >= 64) ? ((a.hi >> (i - 64)) & 1ULL) : ((a.lo >> i) & 1ULL);
			r.lo |= bit;
			if (r >= b)
			{
				r = r - b;
				if (i >= 64) q.hi |= (1ULL << (i - 64));
				else q.lo |= (1ULL << i);
			}
		}
	}
	U128 operator/(const U128& o) const noexcept { U128 q, r; divmod(*this, o, q, r); return q; }
	U128 operator%(const U128& o) const noexcept { U128 q, r; divmod(*this, o, q, r); return r; }
};

struct I128
{
	U128 mag{};
	bool neg = false;

	I128() = default;
	I128(int64_t v)
	{
		if (v < 0) { neg = true; mag = U128(0ULL - static_cast<uint64_t>(v), 0); }
		else { neg = false; mag = U128(static_cast<uint64_t>(v), 0); }
	}
	I128(int v) : I128(static_cast<int64_t>(v)) {}
	I128(unsigned int v) : mag(static_cast<uint64_t>(v), 0), neg(false) {}
	I128(unsigned long long v) : mag(static_cast<uint64_t>(v), 0), neg(false) {}
	I128(U128 m, bool n) : mag(m), neg(n && !m.isZero()) {}

	bool isZero() const noexcept { return mag.isZero(); }
	I128 operator-() const noexcept { return I128(mag, !neg); }
	bool operator==(const I128& o) const noexcept { return neg == o.neg && mag == o.mag; }
	bool operator!=(const I128& o) const noexcept { return !(*this == o); }
	bool operator<(const I128& o) const noexcept
	{
		if (neg != o.neg) return neg;
		return neg ? (mag > o.mag) : (mag < o.mag);
	}
	bool operator>(const I128& o) const noexcept { return o < *this; }
	bool operator<=(const I128& o) const noexcept { return !(o < *this); }
	bool operator>=(const I128& o) const noexcept { return !(*this < o); }
	I128 operator+(const I128& o) const noexcept
	{
		if (neg == o.neg) return I128(mag + o.mag, neg);
		if (mag >= o.mag) return I128(mag - o.mag, neg);
		return I128(o.mag - mag, o.neg);
	}
	I128 operator-(const I128& o) const noexcept { return *this + (-o); }
	I128 operator*(const I128& o) const noexcept { return I128(mag * o.mag, neg != o.neg); }
	I128 operator/(const I128& o) const noexcept { return I128(mag / o.mag, neg != o.neg); }
	I128 operator%(const I128& o) const noexcept { return I128(mag % o.mag, neg); }
};

static void u128Append(U128 u, std::string& out)
{
	if (u.isZero()) { out.push_back('0'); return; }
	const size_t start = out.size();
	const U128 ten(10, 0);
	U128 q, r;
	while (!u.isZero())
	{
		U128::divmod(u, ten, q, r);
		out.push_back(static_cast<char>('0' + r.lo));
		u = q;
	}
	std::reverse(out.begin() + static_cast<std::ptrdiff_t>(start), out.end());
}

template <size_t N>
static void fmtUdecInto(const UDecimal<N>& v, std::string& s)
{
	s.clear();
	if (v.getSign() && !v.isZero()) s.push_back('-');
	bool started = false;
	for (size_t i = 0; i < N; ++i)
	{
		uint8_t val = v.leftPair(i);
		if (!started)
		{
			if (val == 0 && i + 1 < N) continue;
			if (val >= 10u) s.push_back(static_cast<char>('0' + val / 10u));
			s.push_back(static_cast<char>('0' + val % 10u));
			started = true;
		}
		else
		{
			s.push_back(static_cast<char>('0' + val / 10u));
			s.push_back(static_cast<char>('0' + val % 10u));
		}
	}
	s.push_back('.');
	for (size_t i = 0; i < N; ++i)
	{
		uint8_t val = v.rightPair(i);
		s.push_back(static_cast<char>('0' + val / 10u));
		s.push_back(static_cast<char>('0' + val % 10u));
	}
}

static I128 ipow128(uint64_t b, int e)
{
	U128 r(1, 0), base(b, 0);
	while (e-- > 0) r = r * base;
	return I128(r, false);
}

// ---------- Independent Oracle ----------
template <size_t N>
struct Oracle
{
	static I128 scale() { return ipow128(100, static_cast<int>(N)); }
	static I128 maxT() { return ipow128(100, static_cast<int>(2 * N)) - I128(1); }
	static void fmtInto(I128 t, std::string& out)
	{
		out.clear();
		U128 sc = scale().mag;
		U128 ip, fp;
		U128::divmod(t.mag, sc, ip, fp);
		if (t.neg && !t.mag.isZero()) out.push_back('-');
		u128Append(ip, out);
		out.push_back('.');
		const size_t fracStart = out.size();
		u128Append(fp, out);
		const size_t fracLen = out.size() - fracStart;
		if (fracLen < 2 * N)
			out.insert(fracStart, 2 * N - fracLen, '0');
	}
	static std::string fmt(I128 t)
	{
		std::string out;
		out.reserve(4 * N + 4);
		fmtInto(t, out);
		return out;
	}
	static U128 rneMag(U128 p, U128 q)
	{
		U128 fl, r;
		U128::divmod(p, q, fl, r);
		U128 twice = r << 1;
		if (twice > q || (twice == q && (fl.lo & 1ULL))) fl = fl + U128(1, 0);
		return fl;
	}
	static I128 sat(I128 t)
	{
		I128 m = maxT();
		if (t > m) return m;
		if (t < -m) return -m;
		return t;
	}
	static I128 add(I128 a, I128 b) { return sat(a + b); }
	static I128 mul(I128 a, I128 b)
	{
		U128 m = rneMag(a.mag * b.mag, scale().mag);
		return sat(I128(m, a.neg != b.neg));
	}
	static I128 div(I128 a, I128 b)
	{
		if (b.isZero()) { if (a.isZero()) return I128(0); return a.neg ? -maxT() : maxT(); }
		U128 p = a.mag * scale().mag;
		U128 m = rneMag(p, b.mag);
		return sat(I128(m, a.neg != b.neg));
	}
	static bool parse(const std::string& s, I128& out)
	{
		size_t i = 0; bool neg = false;
		if (!s.empty() && (s[0] == '+' || s[0] == '-')) { neg = (s[0] == '-'); ++i; }
		std::string ip, fp; bool point = false;
		for (; i < s.size(); ++i)
		{
			char c = s[i];
			if (c == '.' && !point) { point = true; continue; }
			if (c < '0' || c > '9') return false;
			(point ? fp : ip).push_back(c);
		}
		if (ip.empty() && fp.empty()) return false;
		U128 v(0, 0), mx = maxT().mag, mx1 = mx + U128(1, 0), ten(10, 0);
		bool big = false;
		for (char c : ip)
		{
			v = v * ten + U128(static_cast<uint64_t>(c - '0'), 0);
			if (v > mx) { big = true; v = mx1; }
		}
		U128 t = big ? (mx1 * scale().mag) : (v * scale().mag);
		std::string f = fp;
		while (f.size() < 2 * N) f.push_back('0');
		U128 fr(0, 0);
		for (size_t k = 0; k < 2 * N; ++k) fr = fr * ten + U128(static_cast<uint64_t>(f[k] - '0'), 0);
		t = t + fr;
		if (f.size() > 2 * N)
		{
			char g = f[2 * N]; bool sticky = false;
			for (size_t k = 2 * N + 1; k < f.size(); ++k) if (f[k] != '0') sticky = true;
			if (g > '5' || (g == '5' && (sticky || (t.lo & 1ULL)))) t = t + U128(1, 0);
		}
		if (t > mx) t = mx;
		out = I128(t, neg);
		return true;
	}
};

// ---------- Global test counters & transcript ----------
static long checks = 0, fails = 0, fuzzops = 0;
static std::string transcript;
static std::ofstream casesOut;
static bool quietHash = false;
static bool showLiveChecks = false;
static long liveSectionLines = 0;
static long liveSuppressed = 0;
static constexpr long LIVE_SECTION_CAP = 320;

static void beginLiveSection(const char* title)
{
	liveSectionLines = 0;
	liveSuppressed = 0;
	if (!quietHash)
	{
		std::printf("\n>>> %s\n", title);
		std::fflush(stdout);
	}
}
static void endLiveSection()
{
	if (!quietHash && liveSuppressed > 0)
		std::printf("  ... (%ld additional checks passed silently in this section)\n", liveSuppressed);
	liveSuppressed = 0;
}
static void livePass(const std::string& msg)
{
	if (quietHash || !showLiveChecks) return;
	if (liveSectionLines < LIVE_SECTION_CAP)
	{
		std::printf("  [PASS] %s\n", msg.c_str());
		++liveSectionLines;
	}
	else
	{
		++liveSuppressed;
	}
}

static void logline(const std::string& s) { transcript += s; transcript += '\n'; }
static void expect(bool ok, const std::string& what)
{
	++checks;
	if (!ok) { ++fails; if (fails <= 40) std::printf("  [FAIL] %s\n", what.c_str()); }
	else livePass(what);
}
static void eq_s(const std::string& got, const std::string& want, const std::string& what)
{
	++checks;
	if (got != want)
	{
		++fails;
		if (fails <= 40) std::printf("  [FAIL] %s  got=%s  want=%s\n", what.c_str(), got.c_str(), want.c_str());
	}
	else
	{
		livePass(what + "  =>  " + got + "  (expected " + want + ")");
	}
	logline(what + " = " + got);
}

template <size_t N> static I128 ticksOf(const UDecimal<N>& v)
{
	I128 t;
	if (!Oracle<N>::parse(v.toString(), t)) { std::printf("decode fail\n"); std::exit(2); }
	return t;
}
template <size_t N>
static UDecimal<N> fromTicks(I128 t) noexcept
{
	UDecimal<N> out;
	U128 m = t.mag;
	const U128 maxM = Oracle<N>::maxT().mag;
	if (m > maxM) m = maxM;
	const U128 hundred(100, 0);
	U128 q, r;
	for (size_t i = N; i-- > 0;)
	{
		U128::divmod(m, hundred, q, r);
		out.setRightPair(i, static_cast<uint8_t>(r.lo));
		m = q;
	}
	for (size_t i = N; i-- > 0;)
	{
		U128::divmod(m, hundred, q, r);
		out.setLeftPair(i, static_cast<uint8_t>(r.lo));
		m = q;
	}
	out.setSignRaw(t.neg && !t.mag.isZero());
	return out;
}

template <size_t N> static void inv(const UDecimal<N>& v, const std::string& where)
{
	++checks;
	if (v.isZero() && v.getSign()) { ++fails; std::printf("  FAIL negative zero at %s\n", where.c_str()); }
	std::string s = v.toString();
	if (s.size() >= 2 && s[0] == '-' && s[1] == '0' && s.find_first_not_of("0.", 1) == std::string::npos)
	{
		++fails; std::printf("  FAIL printed -0 at %s: %s\n", where.c_str(), s.c_str());
	}
}

// ---------- Compile-time API contracts (Helium review fixes) ----------
template <size_t N>
static void checkStaticContracts()
{
	static_assert(sizeof(UDecimal<N>) == 2 * N + 1, "UDecimal layout must remain 2*N+1 bytes");
	static_assert(std::is_trivially_copyable<UDecimal<N>>::value, "UDecimal must be trivially copyable");
	static_assert(std::is_nothrow_default_constructible<UDecimal<N>>::value, "default ctor must be noexcept");
	static_assert(!std::is_constructible<UDecimal<N>, bool>::value, "bool must be excluded from integral ctor");
	static_assert(!std::is_convertible<const char*, UDecimal<N>>::value, "const char* ctor must be explicit");
	static_assert(!std::is_convertible<std::string, UDecimal<N>>::value, "std::string ctor must be explicit");
	UDecimal<N> a, b;
	static_assert(noexcept(a.isZero()), "isZero noexcept");
	static_assert(noexcept(a.getSign()), "getSign noexcept");
	static_assert(noexcept(a == b), "operator== noexcept");
	static_assert(noexcept(a < b), "operator< noexcept");
	static_assert(noexcept(a + b), "operator+ noexcept");
	static_assert(noexcept(a - b), "operator- noexcept");
	static_assert(noexcept(a * b) == (N <= 1024), "operator* noexcept iff stack-sized");
	static_assert(noexcept(a / b) == (N <= 1024), "operator/ noexcept iff stack-sized");
	static_assert(noexcept(a.tickUp()), "tickUp noexcept");
	static_assert(noexcept(a.tickDown()), "tickDown noexcept");
	static_assert(noexcept(++a), "operator++ noexcept");
	static_assert(noexcept(--a), "operator-- noexcept");
	(void)a; (void)b;
}

// ---------- Section [1]: House rules & edge cases ----------
template <size_t N>
static void directed()
{
	typedef UDecimal<N> D;
	checkStaticContracts<N>();
	const std::string tag = "N=" + std::to_string(N) + " ";
	auto P = [](const std::string& s) { return D(s).toString(); };
	std::string z = Oracle<N>::fmt(0);
	std::string mx = Oracle<N>::fmt(Oracle<N>::maxT());
	std::string nmx = Oracle<N>::fmt(-Oracle<N>::maxT());
	std::string tick = Oracle<N>::fmt(1);
	std::string ntick = Oracle<N>::fmt(-1);
	auto eq = [&](const std::string& got, const std::string& want, const std::string& what) {
		expect(got == want, tag + what + " got " + got + " want " + want);
		logline(tag + what + " = " + got);
	};

	eq(D().toString(), z, "default");
	eq(P("-0"), z, "parse -0");
	eq(P("-0.0000"), z, "parse -0.0000");
	eq(P("+0"), z, "parse +0");
	eq(P(".5"), Oracle<N>::fmt(Oracle<N>::scale() / I128(2)), "parse .5");
	eq(P("5."), Oracle<N>::fmt(I128(5) * Oracle<N>::scale()), "parse 5.");
	eq(P("-.5"), Oracle<N>::fmt(-(Oracle<N>::scale() / I128(2))), "parse -.5");
	eq(P("000000000000000000000.5"), Oracle<N>::fmt(Oracle<N>::scale() / I128(2)), "leading zeros");
	eq(P("000000000000000000099.25"), Oracle<N>::fmt(I128(99) * Oracle<N>::scale() + Oracle<N>::scale() / I128(4)), "leading zeros 99.25");

	// Negative zero traps
	eq((D("0") * D("-1")).toString(), z, "0 * -1");
	eq((D("-1") * D("0")).toString(), z, "-1 * 0");
	eq((D("-0") / D("1")).toString(), z, "-0 / 1");
	eq((D("0") / D("-0")).toString(), z, "0 / -0");
	eq((D("0") - D("0")).toString(), z, "0 - 0");
	eq((D("0") - D("-0")).toString(), z, "0 - -0");
	eq((D("-0") + D("-0")).toString(), z, "-0 + -0");
	eq((-D("0")).toString(), z, "-(0)");
	eq((D(tick) * D("-0.5")).toString(), z, "tick * -0.5 (tie to even zero)");
	eq((D(ntick) + D(tick)).toString(), z, "-tick + tick");
	eq((D(tick) + D(ntick)).toString(), z, "tick + -tick");

	// Saturation
	eq((D(mx) + D(tick)).toString(), mx, "max + tick");
	eq((D(nmx) - D(tick)).toString(), nmx, "-max - tick");
	eq((D(mx) + D(mx)).toString(), mx, "max + max");
	eq((D(nmx) + D(nmx)).toString(), nmx, "-max + -max");
	eq((D(mx) - D(nmx)).toString(), mx, "max - -max");
	eq((D(mx) * D(mx)).toString(), mx, "max * max");
	eq((D(nmx) * D(mx)).toString(), nmx, "-max * max");
	eq((D(mx) / D(tick)).toString(), mx, "max / tick");
	eq((D(nmx) / D(tick)).toString(), nmx, "-max / tick");
	eq((D(mx) / D(ntick)).toString(), nmx, "max / -tick");

	// Division by zero
	eq((D("1.5") / D("0")).toString(), mx, "1.5/0");
	eq((D("-1.5") / D("0")).toString(), nmx, "-1.5/0");
	eq((D("-1.5") / D("-0")).toString(), nmx, "-1.5/-0");
	eq((D("0") / D("0")).toString(), z, "0/0");
	eq((D("1") / D(tick)).toString(), Oracle<N>::fmt(Oracle<N>::sat(Oracle<N>::scale() * Oracle<N>::scale())), "1/tick");

	// Integer conversions (bool deliberately excluded per Helium review)
	eq(D(0).toString(), z, "int 0");
	eq(D(-0).toString(), z, "int -0");
	eq(D(INT_MIN).toString(), Oracle<N>::fmt(Oracle<N>::sat(I128(static_cast<int64_t>(INT_MIN)) * Oracle<N>::scale())), "INT_MIN");
	eq(D(LLONG_MIN).toString(), Oracle<N>::fmt(Oracle<N>::sat(I128(static_cast<int64_t>(LLONG_MIN)) * Oracle<N>::scale())), "LLONG_MIN");
	eq(D(ULLONG_MAX).toString(), Oracle<N>::fmt(Oracle<N>::sat(I128(static_cast<unsigned long long>(ULLONG_MAX)) * Oracle<N>::scale())), "ULLONG_MAX");
	eq(D(UINT_MAX).toString(), Oracle<N>::fmt(Oracle<N>::sat(I128(UINT_MAX) * Oracle<N>::scale())), "UINT_MAX");
	eq(D(static_cast<signed char>(-128)).toString(), Oracle<N>::fmt(Oracle<N>::sat(I128(-128) * Oracle<N>::scale())), "signed char -128");
	eq(D(static_cast<uint8_t>(255)).toString(), Oracle<N>::fmt(Oracle<N>::sat(I128(255u) * Oracle<N>::scale())), "uint8_t 255");
	eq(D(42).toString(), Oracle<N>::fmt(I128(42) * Oracle<N>::scale()), "int 42");
	eq(D(-42).toString(), Oracle<N>::fmt(I128(-42) * Oracle<N>::scale()), "int -42");

	// Layout & memcpy roundtrip
	expect(sizeof(D) == 2 * N + 1, tag + "sizeof == 2N+1");
	expect(std::is_trivially_copyable<D>::value, tag + "trivially copyable");
	{ D a("-12.34"), b; std::memcpy(&b, &a, sizeof(D)); eq(b.toString(), a.toString(), "memcpy copy"); }
	{ D a("-12.34"); (void)ticksOf(a); }
}

// ---------- Section [2]: Odometer & operator crossings ----------
template <size_t N>
static void odometerAndAliasing()
{
	typedef UDecimal<N> D;
	const std::string tag = "N=" + std::to_string(N) + " ";
	auto P = [](const std::string& s) { return D(s).toString(); };
	std::string z = Oracle<N>::fmt(0);
	std::string mx = Oracle<N>::fmt(Oracle<N>::maxT());
	std::string nmx = Oracle<N>::fmt(-Oracle<N>::maxT());
	std::string tick = Oracle<N>::fmt(1);
	std::string ntick = Oracle<N>::fmt(-1);
	auto eq = [&](const std::string& got, const std::string& want, const std::string& what) {
		expect(got == want, tag + what + " got " + got + " want " + want);
		logline(tag + what + " = " + got);
	};

	{ D a(ntick); ++a; eq(a.toString(), Oracle<N>::fmt(Oracle<N>::scale() - I128(1)), "++(-tick)"); }
	{ D a(tick); --a; eq(a.toString(), Oracle<N>::fmt(I128(1) - Oracle<N>::scale()), "--(tick)"); }
	{ D a("-0.5"); ++a; eq(a.toString(), Oracle<N>::fmt(Oracle<N>::scale() / I128(2)), "++(-0.5)"); }
	{ D a("0.5"); --a; eq(a.toString(), Oracle<N>::fmt(-(Oracle<N>::scale() / I128(2))), "--(0.5)"); }
	{ D a; --a; eq(a.toString(), "-1." + z.substr(2), "--(0)"); }
	{ D a(ntick); a.tickUp(); eq(a.toString(), z, "tickUp(-tick)"); }
	{ D a; a.tickDown(); eq(a.toString(), ntick, "tickDown(0)"); }
	{ D a(ntick); D b = a; b.tickUp().tickUp(); eq(b.toString(), tick, "-tick tickUp twice"); }
	{ D a("1.25"); D b = a++; eq(b.toString(), P("1.25"), "postfix++ old"); eq(a.toString(), P("2.25"), "postfix++ new"); }
	{ D a("1.25"); D& b = ++a; eq(b.toString(), P("2.25"), "prefix++ new"); expect(&b == &a, tag + "prefix++ returns self"); }
	{ D a("1.25"); D b = a--; eq(b.toString(), P("1.25"), "postfix-- old"); eq(a.toString(), P("0.25"), "postfix-- new"); }
	{ D a("1.25"); D& b = --a; eq(b.toString(), P("0.25"), "prefix-- new"); expect(&b == &a, tag + "prefix-- returns self"); }
	{ D a(mx); ++a; eq(a.toString(), mx, "++max"); a.tickUp(); eq(a.toString(), mx, "tickUp max"); }
	{ D a(nmx); --a; eq(a.toString(), nmx, "-- -max"); a.tickDown(); eq(a.toString(), nmx, "tickDown -max"); }
	{ D a(mx); D b = a++; eq(b.toString(), mx, "postfix++ max returns max"); eq(a.toString(), mx, "postfix++ max stays"); }

	{ D a("3.5"); a += a; eq(a.toString(), P("7"), "a += a"); }
	{ D a("3.5"); a -= a; eq(a.toString(), z, "a -= a"); }
	{ D a("-3.5"); a -= a; eq(a.toString(), z, "neg a -= a"); }
	{ D a("3.5"); a *= a; eq(a.toString(), P("12.25"), "a *= a"); }
	{ D a("-3.5"); a *= a; eq(a.toString(), P("12.25"), "neg a *= a"); }
	{ D a("3.5"); a /= a; eq(a.toString(), P("1"), "a /= a"); }
	{ D a("-3.5"); a /= a; eq(a.toString(), P("1"), "neg a /= a"); }
	{ D a; a /= a; eq(a.toString(), z, "0 a /= a"); }
	{ D a(mx); a += a; eq(a.toString(), mx, "max a += a"); }
	{ D a(mx); a *= a; eq(a.toString(), mx, "max a *= a"); }
}

// ---------- Section [3]: Strict parser & stream extraction ----------
template <size_t N>
static void parseTests()
{
	typedef UDecimal<N> D;
	const std::string tag = "N=" + std::to_string(N) + " ";
	const char* bad[] = {
		"", "+", "-", ".", "+.", "-.", "1e5", " 1", "1 ", "1_000", "+-1", "-+1",
		"1.2.3", "abc", "1,5", "0x10", "--1", "1-", "5..", "..5", "1. 2", "\t1", "1\n", "nan", "inf"
	};
	std::string bs;
	bs.reserve(16);
	std::istringstream parseIn;
	const std::string ref725 = D("7.25").toString();
	for (const char* b : bad)
	{
		bs.assign(b);
		bool threw = false;
		try { D d(b); (void)d; } catch (const std::invalid_argument&) { threw = true; } catch (...) {}
		expect(threw, tag + "ctor rejects [" + bs + "]");
		D dest("7.25");
		bool ok = D::tryParse(bs, dest);
		expect(!ok && dest.toString() == ref725, tag + "tryParse preserves [" + bs + "]");
		parseIn.clear();
		parseIn.str(bs);
		D sd("7.25");
		parseIn >> sd;
		bool empty = bs.find_first_not_of(" \t\n") == std::string::npos;
		if (!empty)
		{
			logline(tag + "stream [" + bs + "] -> " + sd.toString() + (parseIn.fail() ? " fail" : " ok"));
			if (parseIn.fail()) expect(sd.toString() == ref725, tag + "operator>> preserves [" + bs + "]");
		}
		logline(tag + "reject [" + bs + "] threw=" + (threw ? "1" : "0"));
	}
	{ D d; bool threw = false; try { d = D(static_cast<const char*>(nullptr)); } catch (const std::invalid_argument&) { threw = true; } expect(threw, tag + "nullptr ctor throws"); }
	{ D dest("7.25"); expect(!D::tryParse(static_cast<const char*>(nullptr), dest) && dest.toString() == D("7.25").toString(), tag + "tryParse nullptr"); }

	std::string mx = Oracle<N>::fmt(Oracle<N>::maxT());
	std::string allnines(2 * N, '9');
	std::string half = allnines + "." + allnines + "5";
	I128 t; Oracle<N>::parse(half, t);
	expect(D(half).toString() == Oracle<N>::fmt(t), tag + "parse half saturation");
	expect(D("-" + half).toString() == Oracle<N>::fmt(-t), tag + "parse -half saturation");
	logline(tag + "parse " + half + " = " + D(half).toString() + " / -" + D("-" + half).toString());

	std::string just_below = allnines + "." + allnines + "49999999";
	expect(D(just_below).toString() == mx, tag + "parse just below");
	std::string over = "1" + std::string(2 * N, '0');
	expect(D(over).toString() == mx, tag + "parse overflow integer");
	expect(D("-" + over).toString() == Oracle<N>::fmt(-Oracle<N>::maxT()), tag + "parse negative overflow");

	std::string tiny = "-0." + std::string(2 * N, '0') + "1";
	expect(D(tiny).toString() == Oracle<N>::fmt(0) && !D(tiny).getSign(), tag + "tiny negative -> +0");
	std::string tinyhalf = "-0." + std::string(2 * N - 1, '0') + "5";
	I128 th; Oracle<N>::parse(tinyhalf, th);
	expect(D(tinyhalf).toString() == Oracle<N>::fmt(th), tag + "negative half tick");
	std::string sticky = "0." + std::string(2 * N - 1, '0') + "5000000000000000000001";
	I128 ts; Oracle<N>::parse(sticky, ts);
	expect(D(sticky).toString() == Oracle<N>::fmt(ts), tag + "sticky");
	logline(tag + "sticky = " + D(sticky).toString() + " tinyhalf = " + D(tinyhalf).toString());

	std::string lng = std::string(10000, '0') + "1.25";
	expect(D(lng).toString() == D("1.25").toString(), tag + "10000 leading zeros");
	std::string lng2 = "0." + std::string(10000, '0');
	expect(D(lng2).toString() == Oracle<N>::fmt(0), tag + "10000 fraction zeros");
	std::string lng3 = "0." + std::string(2 * N - 1, '0') + "5" + std::string(10000, '0') + "1";
	I128 t3; Oracle<N>::parse(lng3, t3);
	expect(D(lng3).toString() == Oracle<N>::fmt(t3), tag + "long sticky");
	std::string lng4(10000, '9');
	expect(D(lng4).toString() == mx, tag + "10000 nines saturates");
	std::string lng5 = "1." + std::string(10000, '9');
	I128 t5; Oracle<N>::parse(lng5, t5);
	expect(D(lng5).toString() == Oracle<N>::fmt(t5), tag + "1.9999..");
	logline(tag + "long = " + D(lng3).toString() + " " + D(lng5).toString());

	{ std::istringstream in("   2.5"); D d; in >> d; logline(tag + "stream '   2.5' -> " + d.toString() + (in.fail() ? " fail" : " ok")); }
	{ std::istringstream in("2.5"); D d; in >> d; expect(d.toString() == D("2.5").toString() && !in.fail(), tag + "stream 2.5"); }
}

template <size_t N>
static void rneTests()
{
	typedef UDecimal<N> D;
	const std::string tag = "N=" + std::to_string(N) + " ";
	std::vector<std::string> lines;
	lines.reserve(16);
	for (int k = -6; k <= 6; ++k)
	{
		std::string a = Oracle<N>::fmt(I128(2 * k + 1));
		D x(a), h("0.5");
		D r = x * h;
		I128 want = Oracle<N>::mul(I128(2 * k + 1), Oracle<N>::scale() / I128(2));
		expect(r.toString() == Oracle<N>::fmt(want), tag + "tie mul");
		D rn = (-x) * h;
		expect(rn.toString() == Oracle<N>::fmt(-want), tag + "tie mul neg");
		D q = x / D("2");
		expect(q.toString() == Oracle<N>::fmt(want), tag + "tie div");
		D qn = x / D("-2");
		expect(qn.toString() == Oracle<N>::fmt(-want), tag + "tie div neg");
		lines.push_back(a + "*0.5=" + r.toString() + " /2=" + q.toString() + " neg=" + rn.toString());
	}
	for (int k = -30; k <= 30; ++k)
	{
		for (int d = -7; d <= 7; ++d)
		{
			if (d == 0) continue;
			D a = fromTicks<N>(I128(k)), b = fromTicks<N>(I128(d));
			D q = a / b, m = a * b;
			expect(q.toString() == Oracle<N>::fmt(Oracle<N>::div(I128(k), I128(d))), tag + "div small");
			expect(m.toString() == Oracle<N>::fmt(Oracle<N>::mul(I128(k), I128(d))), tag + "mul small");
		}
	}
	for (const auto& l : lines) logline(tag + "rne " + l);
}

// ---------- Section [4]: UDecimalExact & residual conservation ----------
template <size_t N>
static void exactTests()
{
	typedef UDecimal<N> D;
	const std::string tag = "N=" + std::to_string(N) + " ";
	eq_s(D("0.5").exact().toString(), "1/2", tag + "exact 0.5");
	eq_s(D("-0.25").exact().toString(), "-1/4", tag + "exact -0.25");
	eq_s(D("2").exact().toString(), "2", tag + "exact 2");
	eq_s(D("-0").exact().toString(), "0", tag + "exact -0");
	eq_s(UDecimalExact::fromDecimal("-.50").toString(), "-1/2", tag + "fromDecimal -.50");
	eq_s(UDecimalExact::fromDecimal("5.").toString(), "5", tag + "fromDecimal 5.");
	eq_s(UDecimalExact::fromDecimal("00012.34500").toString(), "2469/200", tag + "fromDecimal odd frac");
	eq_s(UDecimalExact::fromDecimal("-0.000125").toString(), "-1/8000", tag + "fromDecimal -0.000125");
	eq_s(D("1").divideExact(D("3")).toString(), "1/3", tag + "1/3 exact");
	eq_s(D("-1").divideExact(D("3")).toString(), "-1/3", tag + "-1/3 exact");
	eq_s(D("1").divideExact(D("-3")).toString(), "-1/3", tag + "1/-3 exact");
	eq_s(D("0.1").multiplyExact(D("0.1")).toString(), "1/100", tag + "0.1*0.1 exact");
	eq_s((UDecimalExact::fromDecimal("1") / UDecimalExact::fromDecimal("3") * UDecimalExact::fromDecimal("3")).toString(), "1", tag + "(1/3)*3");
	eq_s((UDecimalExact::fromDecimal("2") / UDecimalExact::fromDecimal("4") + UDecimalExact::fromDecimal("-1") / UDecimalExact::fromDecimal("2")).toString(), "0", tag + "1/2 - 1/2");
	eq_s((-UDecimalExact()).toString(), "0", tag + "-exact 0");

	if (N == 2)
	{
		std::string big = std::string(1000, '0') + "12345." + std::string(995, '0') + "5";
		auto ex1 = UDecimalExact::fromDecimal(big);
		auto ex2 = UDecimalExact::fromDecimal("12345") + UDecimalExact::fromDecimal("0." + std::string(995, '0') + "5");
		expect(ex1 == ex2, "linear fromDecimal 2000-digit exact equality");
	}

	{ bool threw = false; try { (void)D("1").divideExact(D("0")); } catch (const std::domain_error&) { threw = true; } expect(threw, tag + "divideExact by zero throws"); }
	{ bool threw = false; try { (void)(UDecimalExact::fromDecimal("1") / UDecimalExact::fromDecimal("-0.0")); } catch (const std::domain_error&) { threw = true; } expect(threw, tag + "Exact / zero throws"); }
	{ bool threw = false; try { (void)UDecimalExact::fromDecimal("1e3"); } catch (const std::invalid_argument&) { threw = true; } expect(threw, tag + "fromDecimal rejects exponent"); }
	{ bool threw = false; try { (void)UDecimalExact::fromDecimal("."); } catch (const std::invalid_argument&) { threw = true; } expect(threw, tag + "fromDecimal rejects '.'"); }

	UDecimalExact a = UDecimalExact::fromDecimal("-0.5"), b = UDecimalExact::fromDecimal("-0.25"), c = UDecimalExact::fromDecimal("0.125");
	expect(a < b && b < c && c > a && a <= a && !(a > b) && a != b && b == UDecimalExact::fromDecimal("-1") / UDecimalExact::fromDecimal("4"), tag + "exact comparisons");

	{
		UDecimalExact s;
		UDecimalExact prod = UDecimalExact::fromDecimal("1");
		for (int k = 1; k <= 60; ++k)
		{
			UDecimalExact f = UDecimalExact::fromDecimal(std::to_string(k));
			s += UDecimalExact::fromDecimal("1") / f;
			prod *= f / (f + UDecimalExact::fromDecimal("1"));
		}
		logline(tag + "harmonic60 = " + s.toString() + " prod = " + prod.toString());
		expect(prod.toString() == "1/61", tag + "telescoping product");
		UDecimalExact back = s;
		for (int k = 60; k >= 1; --k)
			back -= UDecimalExact::fromDecimal("1") / UDecimalExact::fromDecimal(std::to_string(k));
		expect(back.isZero() && !back.getSign(), tag + "harmonic unwinds to +0");
	}

	{ D out("7.25"); bool ok = D::tryAssignExact(D("1").divideExact(D("3")), out); expect(!ok && out.toString() == D("7.25").toString(), tag + "tryAssignExact 1/3 fails"); }
	{ D out; bool ok = D::tryAssignExact(D("1").divideExact(D("4")), out); expect(ok && out.toString() == D("0.25").toString(), tag + "tryAssignExact 1/4 ok"); }
	{ D out("7.25"); UDecimalExact over = D(Oracle<N>::fmt(Oracle<N>::maxT())).exact() + UDecimalExact::fromDecimal("1"); bool ok = D::tryAssignExact(over, out); expect(!ok && out.toString() == D("7.25").toString(), tag + "tryAssignExact overflow fails"); }
	{ bool threw = false; try { (void)D::requireExact(D("1").divideExact(D("3"))); } catch (const std::range_error&) { threw = true; } expect(threw, tag + "requireExact 1/3 throws"); }
	eq_s(D::requireExact(D("-2.5").exact()).toString(), D("-2.5").toString(), tag + "requireExact -2.5");

	std::string halfTickPrefix = "0." + std::string(2 * N - 1, '0');
	std::vector<std::string> qs = {
		halfTickPrefix + "5", "-" + halfTickPrefix + "5", halfTickPrefix + "500001", halfTickPrefix + "499999",
		"0." + std::string(2 * N, '0').replace(2 * N - 1, 1, "1") + "5", "1.5", "-1.5",
		Oracle<N>::fmt(I128(1)) + "5",
		Oracle<N>::fmt(I128(2)) + "5",
		"-" + Oracle<N>::fmt(I128(2)) + "5",
		Oracle<N>::fmt(I128(3)) + "5",
		Oracle<N>::fmt(Oracle<N>::maxT()) + "5",
		Oracle<N>::fmt(Oracle<N>::maxT()) + "49999",
		"-" + Oracle<N>::fmt(Oracle<N>::maxT()) + "5",
		"-" + halfTickPrefix + "1"
	};
	for (const auto& q : qs)
	{
		typename D::QuantizationStatus st{};
		D r = D::quantizeExact(UDecimalExact::fromDecimal(q), st);
		I128 t; bool ok = Oracle<N>::parse(q, t);
		expect(ok && r.toString() == Oracle<N>::fmt(t), tag + "quantizeExact " + q);
		inv(r, "quantizeExact");
		logline(tag + "quantizeExact " + q + " = " + r.toString() + " rounded=" + std::to_string(st.rounded) + " sat=" + std::to_string(st.saturated) + " under=" + std::to_string(st.underflow));
	}
	{ typename D::QuantizationStatus st{}; D r = D::quantizeExact(UDecimalExact::fromDecimal("-0." + std::string(2 * N, '0') + "1"), st); expect(st.underflow && st.rounded && !r.getSign(), tag + "underflow flag on tiny negative"); }
	{ typename D::QuantizationStatus st{}; D r = D::quantizeExact(D("1.25").exact(), st); expect(st.exact() && !st.underflow && r.toString() == D("1.25").toString(), tag + "quantizeExact exact status"); }

	{
		D g; UDecimalExact res;
		UDecimalExact tiny = UDecimalExact::fromDecimal("0." + std::string(2 * N, '0') + "1");
		UDecimalExact sum;
		for (int k = 0; k < 1000; ++k)
		{
			g.applyExactUpdate(tiny, res); sum += tiny;
			expect(g.exact() + res == sum, tag + "residual tiny");
			inv(g, "applyExactUpdate tiny");
		}
		logline(tag + "tiny updates x1000: grid=" + g.toString() + " residual=" + res.toString() + " sum=" + sum.toString());
		for (int k = 0; k < 2000; ++k)
		{
			g.applyExactUpdate(-tiny, res); sum += -tiny;
			expect(g.exact() + res == sum, tag + "residual neg tiny");
			inv(g, "applyExactUpdate neg tiny");
		}
		logline(tag + "neg tiny x2000: grid=" + g.toString() + " residual=" + res.toString() + " sum=" + sum.toString());
	}
	{
		D g(Oracle<N>::fmt(Oracle<N>::maxT())); UDecimalExact res; UDecimalExact sum = g.exact();
		for (int k = 0; k < 5; ++k)
		{
			UDecimalExact d = UDecimalExact::fromDecimal("0.75");
			auto st = g.applyExactUpdate(d, res); sum += d;
			expect(g.exact() + res == sum && st.saturated, tag + "overflow residual");
		}
		logline(tag + "overflow updates: grid=" + g.toString() + " residual=" + res.toString());
		for (int k = 0; k < 5; ++k)
		{
			UDecimalExact d = UDecimalExact::fromDecimal("-0.75");
			g.applyExactUpdate(d, res); sum += d;
			expect(g.exact() + res == sum, tag + "drain residual");
		}
		logline(tag + "after drain: grid=" + g.toString() + " residual=" + res.toString());
		expect(g.toString() == Oracle<N>::fmt(Oracle<N>::maxT()) && res.isZero(), tag + "drain returns max with zero residual");
		UDecimalExact before = res;
		auto st = g.applyExactUpdate(UDecimalExact(), res);
		expect(res == before && !st.rounded && !st.saturated && !st.underflow, tag + "zero delta identity");
		UDecimalExact r2 = UDecimalExact::fromDecimal("0.3");
		D g2("1");
		UDecimalExact target = g2.exact() + r2 + r2;
		g2.applyExactUpdate(r2, r2);
		expect(g2.exact() + r2 == target, tag + "aliased delta==residual");
	}
}

// ---------- Section [5]: Randomized fuzz battery ----------
static uint64_t rng = 0x9E3779B97F4A7C15ULL;
static uint64_t nextRng() noexcept { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

template <size_t N>
static I128 randTicks(bool wide)
{
	I128 m = Oracle<N>::maxT();
	U128 v(0, 0), hundred(100, 0);
	for (size_t i = 0; i < 2 * N; ++i)
		v = v * hundred + U128(nextRng() % 100ULL, 0);
	if (!wide)
	{
		switch (nextRng() % 6)
		{
			case 0: v = v % U128(5, 0); break;
			case 1: v = v % U128(100, 0); break;
			case 2: v = m.mag - (v % U128(3, 0)); break;
			case 3: v = v % (Oracle<N>::scale().mag * U128(2, 0)); break;
			default: break;
		}
	}
	return I128(v, (nextRng() & 1ULL) != 0ULL);
}

template <size_t N>
static void fuzz(int ops)
{
	typedef UDecimal<N> D;
	const std::string tag = "N=" + std::to_string(N) + " ";
	Sha256 h;
	if (!quietHash) std::printf("  -- Fuzz N=%zu (%d randomized ops vs pure-C++ 128-bit oracle) --\n", N, ops);
	const int sampleStep = (ops >= 8) ? (ops / 8) : 1;
	std::string sa, sb, got, exp, qstr, line;
	sa.reserve(4 * N + 4);
	sb.reserve(4 * N + 4);
	got.reserve(4 * N + 4);
	exp.reserve(4 * N + 4);
	qstr.reserve(4 * N + 4);
	line.reserve(16 * N + 32);
	for (int k = 0; k < ops; ++k)
	{
		I128 ta = randTicks<N>((k & 1) != 0), tb = randTicks<N>(false);
		if (k % 17 == 0) tb = I128(0);
		if (k % 23 == 0) ta = I128(0);
		D a = fromTicks<N>(ta), b = fromTicks<N>(tb);
		D r;
		I128 want;
		int op = static_cast<int>(nextRng() % 10);
		const char* name = "";
		switch (op)
		{
			case 0: r = a + b; want = Oracle<N>::add(ta, tb); name = "+"; break;
			case 1: r = a - b; want = Oracle<N>::add(ta, -tb); name = "-"; break;
			case 2: r = a * b; want = Oracle<N>::mul(ta, tb); name = "*"; break;
			case 3: r = a / b; want = Oracle<N>::div(ta, tb); name = "/"; break;
			case 4: r = -a; want = -ta; name = "neg"; break;
			case 5: r = a; ++r; want = Oracle<N>::add(ta, Oracle<N>::scale()); name = "++"; break;
			case 6: r = a; --r; want = Oracle<N>::add(ta, -Oracle<N>::scale()); name = "--"; break;
			case 7: r = a; r.tickUp(); want = Oracle<N>::add(ta, I128(1)); name = "tickUp"; break;
			case 8: r = a; r.tickDown(); want = Oracle<N>::add(ta, I128(-1)); name = "tickDown"; break;
			default:
			{
				int which = static_cast<int>(nextRng() % 4);
				r = a;
				if (which == 0) { r += r; want = Oracle<N>::add(ta, ta); name = "+=self"; }
				else if (which == 1) { r -= r; want = I128(0); name = "-=self"; }
				else if (which == 2) { r *= r; want = Oracle<N>::mul(ta, ta); name = "*=self"; }
				else { r /= r; want = Oracle<N>::div(ta, ta); name = "/=self"; }
				break;
			}
		}
		fmtUdecInto(a, sa);
		fmtUdecInto(b, sb);
		fmtUdecInto(r, got);
		Oracle<N>::fmtInto(want, exp);
		++checks; ++fuzzops;
		if (got != exp) { ++fails; if (fails <= 40) std::printf("  [FAIL] fuzz %s%s got %s want %s\n", tag.c_str(), name, got.c_str(), exp.c_str()); }
		else if (!quietHash && (k < 2 || (k % sampleStep == 0)))
		{
			if (op <= 3)
				std::printf("  [PASS] op %5d/%d | %s %s %s = %s  (oracle %s)\n",
					k + 1, ops, sa.c_str(), name, sb.c_str(), got.c_str(), exp.c_str());
			else
				std::printf("  [PASS] op %5d/%d | %s(%s) = %s  (oracle %s)\n",
					k + 1, ops, name, sa.c_str(), got.c_str(), exp.c_str());
		}
		if (r.isZero() && r.getSign()) { ++fails; std::printf("  FAIL fuzz -0 %s\n", tag.c_str()); }
		++checks; if ((a < b) != (ta < tb)) { ++fails; std::printf("  FAIL cmp %s\n", tag.c_str()); }
		++checks; if ((a == b) != (ta == tb)) { ++fails; std::printf("  FAIL eq %s\n", tag.c_str()); }
		line.clear();
		line.append(sa); line.push_back(' '); line.append(name); line.push_back(' ');
		line.append(sb); line.append(" = "); line.append(got); line.push_back('\n');
		h.update(line);
		if (casesOut.is_open() && k < 500)
		{
			casesOut << N << ' ' << sa << ' ' << sb << ' '
				<< (a + b).toString() << ' ' << (a - b).toString() << ' '
				<< (a * b).toString() << ' ' << (a / b).toString() << '\n';
		}
		if (op == 2 || op == 3)
		{
			if (!(op == 3 && tb.isZero()))
			{
				UDecimalExact e = (op == 2) ? a.multiplyExact(b) : a.divideExact(b);
				typename D::QuantizationStatus st{};
				D q = D::quantizeExact(e, st);
				fmtUdecInto(q, qstr);
				++checks;
				if (qstr != got) { ++fails; if (fails <= 40) std::printf("  FAIL bridge %s\n", tag.c_str()); }
				line.clear();
				line.append("bridge "); line.append(qstr); line.push_back('\n');
				h.update(line);
			}
		}
	}
	for (int k = 0; k < ops / 5; ++k)
	{
		std::string s;
		size_t li = static_cast<size_t>(nextRng() % 8);
		size_t lf = static_cast<size_t>(nextRng() % (2 * N + 5));
		if (nextRng() % 3 == 0) s += (nextRng() & 1ULL) ? "-" : "+";
		for (size_t i = 0; i < li; ++i) s += static_cast<char>('0' + nextRng() % 10ULL);
		if ((nextRng() & 1ULL) || li == 0)
		{
			s += '.';
			for (size_t i = 0; i < lf; ++i) s += static_cast<char>('0' + nextRng() % 10ULL);
		}
		if (s.empty() || s == "." || s == "-." || s == "+.") s = "0";
		I128 t; bool ok = Oracle<N>::parse(s, t);
		D d; bool pok = D::tryParse(s, d);
		++checks; ++fuzzops;
		if (!ok || !pok || d.toString() != Oracle<N>::fmt(t)) { ++fails; }
		h.update("parse " + s + " = " + d.toString() + "\n");
		typename D::QuantizationStatus st{};
		D q = D::quantizeExact(UDecimalExact::fromDecimal(s), st);
		++checks;
		if (q.toString() != d.toString()) { ++fails; }
	}
	logline(tag + "fuzz digest " + h.hex());
}

// ---------- Section [6]: AVX-512 Inline-Asm vs Scalar Batch Parity ----------
static std::string runAvx512Parity(size_t count, long& avxChecks, long& avxFails, bool& usedHwAvx512)
{
	avxChecks = 0;
	avxFails = 0;
	const UDecBackend eff = udec_effective_backend();
	usedHwAvx512 = (eff == UDecBackend::Avx512);

	const int32_t edgeA[] = {
		0, 0, 1, -1, 99999999, -99999999, 99999999, -99999999,
		1, -1, 3, -3, 5, -5, 10000, -10000,
		99999998, 99999999, 100000, -100000, 12345678, -87654321, 5000, -5000,
		1, 2, 3, 4, 99999999, -99999999, 7, -7
	};
	const int32_t edgeB[] = {
		0, -1, 0, 0, 0, 0, 1, -1,
		5000, 5000, 5000, 5000, 20000, -20000, 1, -1,
		10000, 10000, 10, -10, 10001, 9999, 5000, -5000,
		2, 3, 7, 9, 99999999, 99999999, 14, -14
	};
	const size_t nEdge = sizeof(edgeA) / sizeof(edgeA[0]);
	const size_t total = count + nEdge;

	std::vector<int32_t> ta(total), tb(total);
	for (size_t i = 0; i < nEdge; ++i) { ta[i] = edgeA[i]; tb[i] = edgeB[i]; }
	uint64_t s = 0xD1B54A32D192ED03ULL;
	auto nxt = [&]() noexcept { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
	for (size_t i = nEdge; i < total; ++i)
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

	std::vector<UDecimal<2>> da(total), db(total), da_ref(total), db_ref(total);
	std::vector<int32_t> rt_a(total), rt_a_ref(total);

	UDecBackend saved = udec_get_backend();

	udec_set_backend(UDecBackend::Scalar);
	ticks_to_udec2_batch(ta.data(), da_ref.data(), total);
	ticks_to_udec2_batch(tb.data(), db_ref.data(), total);
	udec2_to_ticks_batch(da_ref.data(), rt_a_ref.data(), total);

	std::vector<UDecimal<2>> add_ref(total), sub_ref(total), mul_ref(total), div_ref(total);
	udec2_add_batch(da_ref.data(), db_ref.data(), add_ref.data(), total);
	udec2_sub_batch(da_ref.data(), db_ref.data(), sub_ref.data(), total);
	udec2_mul_batch(da_ref.data(), db_ref.data(), mul_ref.data(), total);
	udec2_div_batch(da_ref.data(), db_ref.data(), div_ref.data(), total);

	udec_set_backend(saved);
	ticks_to_udec2_batch(ta.data(), da.data(), total);
	ticks_to_udec2_batch(tb.data(), db.data(), total);
	udec2_to_ticks_batch(da.data(), rt_a.data(), total);

	std::vector<UDecimal<2>> add_got(total), sub_got(total), mul_got(total), div_got(total);
	udec2_add_batch(da.data(), db.data(), add_got.data(), total);
	udec2_sub_batch(da.data(), db.data(), sub_got.data(), total);
	udec2_mul_batch(da.data(), db.data(), mul_got.data(), total);
	udec2_div_batch(da.data(), db.data(), div_got.data(), total);

	Sha256 h;
	for (size_t i = 0; i < total; ++i)
	{
		++avxChecks; if (std::memcmp(&da[i], &da_ref[i], sizeof(UDecimal<2>)) != 0) ++avxFails;
		++avxChecks; if (rt_a[i] != ta[i] || rt_a[i] != rt_a_ref[i]) ++avxFails;
		++avxChecks; if (std::memcmp(&add_got[i], &add_ref[i], sizeof(UDecimal<2>)) != 0) ++avxFails;
		++avxChecks; if (std::memcmp(&sub_got[i], &sub_ref[i], sizeof(UDecimal<2>)) != 0) ++avxFails;
		++avxChecks; if (std::memcmp(&mul_got[i], &mul_ref[i], sizeof(UDecimal<2>)) != 0) ++avxFails;
		++avxChecks; if (std::memcmp(&div_got[i], &div_ref[i], sizeof(UDecimal<2>)) != 0) ++avxFails;
		h.update(&add_got[i], sizeof(UDecimal<2>));
		h.update(&sub_got[i], sizeof(UDecimal<2>));
		h.update(&mul_got[i], sizeof(UDecimal<2>));
		h.update(&div_got[i], sizeof(UDecimal<2>));
	}

	const size_t opCheckCount = total < 2048 ? total : 2048;
	for (size_t i = 0; i < opCheckCount; ++i)
	{
		UDecimal<2> ea = da_ref[i], eb = db_ref[i];
		++avxChecks; if ((ea + eb) != add_got[i]) ++avxFails;
		++avxChecks; if ((ea - eb) != sub_got[i]) ++avxFails;
		++avxChecks; if ((ea * eb) != mul_got[i]) ++avxFails;
		++avxChecks; if ((ea / eb) != div_got[i]) ++avxFails;
	}

	const size_t tails[] = {1, 7, 15, 16, 17, 31, 32, 33};
	std::vector<UDecimal<2>> tr(33), tm(33);
	for (size_t tn : tails)
	{
		udec2_mul_batch(da_ref.data(), db_ref.data(), tm.data(), tn);
		for (size_t i = 0; i < tn; ++i)
		{
			++avxChecks;
			if (std::memcmp(&tm[i], &mul_ref[i], sizeof(UDecimal<2>)) != 0) ++avxFails;
		}
		udec2_div_batch(da_ref.data(), db_ref.data(), tr.data(), tn);
		for (size_t i = 0; i < tn; ++i)
		{
			++avxChecks;
			if (std::memcmp(&tr[i], &div_ref[i], sizeof(UDecimal<2>)) != 0) ++avxFails;
		}
	}

	if (!quietHash && total > 0)
	{
		const char* bname = usedHwAvx512 ? "HW-ZMM" : "SCALAR";
		std::printf("  -- Batch Parity Samples (%zu elems, Scalar vs %s) --\n", total, bname);
		const size_t nSamp = total < 6 ? total : 6;
		const size_t stride = (total > nSamp) ? (total / nSamp) : 1;
		std::string sa, sb, rAdd, rSub, rMul, rDiv;
		sa.reserve(16); sb.reserve(16); rAdd.reserve(16); rSub.reserve(16); rMul.reserve(16); rDiv.reserve(16);
		for (size_t si = 0; si < nSamp; ++si)
		{
			size_t idx = si * stride;
			if (idx >= total) idx = total - 1;
			fmtUdecInto(da_ref[idx], sa); fmtUdecInto(db_ref[idx], sb);
			fmtUdecInto(add_got[idx], rAdd); fmtUdecInto(mul_got[idx], rMul);
			fmtUdecInto(sub_got[idx], rSub); fmtUdecInto(div_got[idx], rDiv);
			bool m = (add_got[idx] == add_ref[idx]) && (sub_got[idx] == sub_ref[idx])
				&& (mul_got[idx] == mul_ref[idx]) && (div_got[idx] == div_ref[idx]);
			std::printf("  [%s] idx=%5zu | %s + %s = %s | - = %s | * = %s | / = %s\n",
				m ? "MATCH" : "FAIL ", idx, sa.c_str(), sb.c_str(),
				rAdd.c_str(), rSub.c_str(), rMul.c_str(), rDiv.c_str());
		}
		std::printf("  [PASS] Tail-length checks: 1, 7, 15, 16, 17, 31, 32, 33 elements bit-exact\n");
	}

#if defined(UDEC_ENABLE_AVX512)
	if (usedHwAvx512 && saved != UDecBackend::Scalar)
	{
		udec_reset_avx512_hook_calls();
		UDecimal<2> x("12.3456"), y("-7.8901");
		UDecimal<2> r1 = x + y, r2 = x - y, r3 = x * y, r4 = x / y;
		uint64_t calls = udec_avx512_hook_calls();
		++avxChecks;
		if (calls < 4) ++avxFails;
		if (!quietHash)
			std::printf("  [%s] AVX-512 operator hooks (%llu ZMM calls): 12.3456 (+,-,*,/) -7.8901 = %s, %s, %s, %s\n",
				calls >= 4 ? "PASS" : "FAIL",
				static_cast<unsigned long long>(calls),
				r1.toString().c_str(), r2.toString().c_str(), r3.toString().c_str(), r4.toString().c_str());
	}
#endif
	return h.hex();
}


// ---------- Section [7]: Asymmetric UDecimal<L, R> Oracle & Suite ----------
template <size_t L, size_t R>
struct OracleLR
{
	static I128 scale() { return ipow128(100, static_cast<int>(R)); }
	static I128 maxT() { return ipow128(100, static_cast<int>(L + R)) - I128(1); }
	static void fmtInto(I128 t, std::string& out)
	{
		out.clear();
		U128 sc = scale().mag;
		U128 ip, fp;
		U128::divmod(t.mag, sc, ip, fp);
		if (t.neg && !t.mag.isZero()) out.push_back('-');
		u128Append(ip, out);
		out.push_back('.');
		const size_t fracStart = out.size();
		u128Append(fp, out);
		const size_t fracLen = out.size() - fracStart;
		if (fracLen < 2 * R)
			out.insert(fracStart, 2 * R - fracLen, '0');
	}
	static std::string fmt(I128 t)
	{
		std::string out;
		out.reserve(2 * (L + R) + 4);
		fmtInto(t, out);
		return out;
	}
	static U128 rneMag(U128 p, U128 q)
	{
		U128 fl, r;
		U128::divmod(p, q, fl, r);
		U128 twice = r << 1;
		if (twice > q || (twice == q && (fl.lo & 1ULL))) fl = fl + U128(1, 0);
		return fl;
	}
	static I128 clamp(U128 m, bool neg)
	{
		U128 mx = maxT().mag;
		if (m > mx) m = mx;
		if (m.isZero()) return I128(0);
		return I128(m, neg);
	}
	static I128 add(I128 a, I128 b)
	{
		if (a.neg == b.neg) return clamp(a.mag + b.mag, a.neg);
		if (a.mag == b.mag) return I128(0);
		if (a.mag > b.mag) return clamp(a.mag - b.mag, a.neg);
		return clamp(b.mag - a.mag, b.neg);
	}
	static I128 mul(I128 a, I128 b)
	{
		if (a.isZero() || b.isZero()) return I128(0);
		return clamp(rneMag(a.mag * b.mag, scale().mag), a.neg != b.neg);
	}
	static I128 div(I128 a, I128 b)
	{
		if (b.isZero()) return a.isZero() ? I128(0) : I128(maxT().mag, a.neg);
		if (a.isZero()) return I128(0);
		return clamp(rneMag(a.mag * scale().mag, b.mag), a.neg != b.neg);
	}
};

template <size_t L, size_t R>
static void fmtUdecLRInto(const UDecimal<L, R>& v, std::string& s)
{
	s.clear();
	if (v.getSign() && !v.isZero()) s.push_back('-');
	bool started = false;
	for (size_t i = 0; i < L; ++i)
	{
		uint8_t val = v.leftPair(i);
		if (!started)
		{
			if (val == 0 && i + 1 < L) continue;
			if (val >= 10u) s.push_back(static_cast<char>('0' + val / 10u));
			s.push_back(static_cast<char>('0' + val % 10u));
			started = true;
		}
		else
		{
			s.push_back(static_cast<char>('0' + val / 10u));
			s.push_back(static_cast<char>('0' + val % 10u));
		}
	}
	s.push_back('.');
	for (size_t i = 0; i < R; ++i)
	{
		uint8_t val = v.rightPair(i);
		s.push_back(static_cast<char>('0' + val / 10u));
		s.push_back(static_cast<char>('0' + val % 10u));
	}
}

template <size_t L, size_t R>
static UDecimal<L, R> fromTicksLR(I128 t) noexcept
{
	UDecimal<L, R> out;
	U128 m = t.mag;
	const U128 maxM = OracleLR<L, R>::maxT().mag;
	if (m > maxM) m = maxM;
	const U128 hundred(100, 0);
	U128 q, r;
	for (size_t i = R; i-- > 0;)
	{
		U128::divmod(m, hundred, q, r);
		out.setRightPair(i, static_cast<uint8_t>(r.lo));
		m = q;
	}
	for (size_t i = L; i-- > 0;)
	{
		U128::divmod(m, hundred, q, r);
		out.setLeftPair(i, static_cast<uint8_t>(r.lo));
		m = q;
	}
	out.setSignRaw(t.neg && !t.mag.isZero());
	return out;
}

template <size_t L, size_t R>
static I128 randTicksLR(bool wide)
{
	I128 m = OracleLR<L, R>::maxT();
	U128 v(0, 0), hundred(100, 0);
	for (size_t i = 0; i < L + R; ++i)
		v = v * hundred + U128(nextRng() % 100ULL, 0);
	if (!wide)
	{
		switch (nextRng() % 6)
		{
			case 0: v = v % U128(5, 0); break;
			case 1: v = v % U128(100, 0); break;
			case 2: v = m.mag - (v % U128(3, 0)); break;
			case 3: v = v % (OracleLR<L, R>::scale().mag * U128(2, 0)); break;
			default: break;
		}
	}
	return I128(v, (nextRng() & 1ULL) != 0ULL);
}

template <size_t L, size_t R>
static void testAsymmetricFormat(int fuzzOps, long& ac, long& af, Sha256& hash)
{
	using D = UDecimal<L, R>;
	static_assert(sizeof(D) == L + R + 1, "UDecimal<L,R> layout must be L+R+1 bytes");
	static_assert(D::LEFT_LIMBS == L && D::RIGHT_LIMBS == R && D::TOTAL_LIMBS == L + R, "limb constants");
	static_assert(std::is_trivially_copyable<D>::value, "trivially copyable");
	static_assert(!std::is_constructible<D, bool>::value, "bool excluded");
	static_assert(!std::is_convertible<const char*, D>::value, "explicit const char* ctor");
	static_assert(noexcept(D{} * D{}) == (L + R <= 2048), "noexcept iff stack-sized");
	static_assert(noexcept(D{} / D{}) == (L + R <= 2048), "noexcept iff stack-sized");

	const std::string mx = OracleLR<L, R>::fmt(OracleLR<L, R>::maxT());
	const std::string nmx = OracleLR<L, R>::fmt(-OracleLR<L, R>::maxT());
	const std::string z = OracleLR<L, R>::fmt(I128(0));
	const std::string tk = OracleLR<L, R>::fmt(I128(1));
	const std::string ntk = OracleLR<L, R>::fmt(I128(-1));
	const std::string one = OracleLR<L, R>::fmt(OracleLR<L, R>::scale());
	const std::string none = OracleLR<L, R>::fmt(-OracleLR<L, R>::scale());

	auto chk = [&](bool ok, const std::string& msg) {
		++ac;
		if (!ok) { ++af; if (af <= 40) std::printf("  [FAIL] asym<%zu,%zu> %s\n", L, R, msg.c_str()); }
		else if (!quietHash) std::printf("  [PASS] asym<%zu,%zu> %s\n", L, R, msg.c_str());
	};

	if (!quietHash)
		std::printf("  -- UDecimal<%zu, %zu> (sizeof=%zu, range=[%s, %s]) --\n", L, R, sizeof(D), nmx.c_str(), mx.c_str());

	D dmax(mx), dmin(nmx), dtk(tk), dntk(ntk), dz;
	chk((dmax + dtk).toString() == mx, mx + " + " + tk + " = " + (dmax + dtk).toString() + " (sat)");
	chk((dmin + dntk).toString() == nmx, nmx + " + " + ntk + " = " + (dmin + dntk).toString() + " (sat)");
	chk((dntk + dtk).toString() == z && !(dntk + dtk).getSign(), ntk + " + " + tk + " = " + z + " (no -0)");
	chk((dtk / dz).toString() == mx, tk + " / 0 = " + mx);
	chk((dntk / dz).toString() == nmx, ntk + " / 0 = " + nmx);
	chk((dz / dz).toString() == z && !(dz / dz).getSign(), "0 / 0 = " + z);
	{ D a(ntk); a.tickUp(); chk(a.toString() == z && !a.getSign(), "tickUp(" + ntk + ") = " + z); a.tickDown(); chk(a.toString() == ntk, "tickDown(" + z + ") = " + ntk); }
	{ D a(dz); ++a; chk(a.toString() == one, "++(" + z + ") = " + one); --a; --a; chk(a.toString() == none, "--(" + z + ") = " + none); }

	// RNE half-to-even parse tie at 2*R+1 fractional digit
	std::string tie1 = "0." + std::string(2 * R, '0') + "5";
	std::string tie2 = "0." + std::string(2 * R - 1, '0') + "15";
	std::string tie2exp = "0." + std::string(2 * R - 1, '0') + "2";
	std::string tie3 = "0." + std::string(2 * R - 1, '0') + "25";
	std::string tie3exp = "0." + std::string(2 * R - 1, '0') + "2";
	chk(D(tie1).toString() == z, "RNE parse " + tie1 + " -> " + z + " (to even)");
	chk(D(tie2).toString() == tie2exp, "RNE parse " + tie2 + " -> " + tie2exp + " (to even)");
	chk(D(tie3).toString() == tie3exp, "RNE parse " + tie3 + " -> " + tie3exp + " (to even)");

	// UDecimalExact residual conservation check (3 * 1/3 == 1.0 exactly with residual)
	{
		D acc;
		UDecimalExact res;
		UDecimalExact third = UDecimalExact::fromDecimal("1") / UDecimalExact::fromDecimal("3");
		for (int i = 0; i < 3; ++i) acc.applyExactUpdate(third, res);
		chk(acc.toString() == one && res.isZero(), "applyExactUpdate 3 x (1/3) = " + acc.toString() + " (residual=0)");
	}

	// Randomized fuzz vs 128-bit OracleLR<L, R> with hoisted buffers (0 loop heap allocs)
	std::string sa, sb, got, exp, line;
	sa.reserve(2 * (L + R) + 4);
	sb.reserve(2 * (L + R) + 4);
	got.reserve(2 * (L + R) + 4);
	exp.reserve(2 * (L + R) + 4);
	line.reserve(8 * (L + R) + 32);
	const int sampleStep = (fuzzOps >= 2) ? (fuzzOps / 2) : 1;
	for (int k = 0; k < fuzzOps; ++k)
	{
		I128 ta = randTicksLR<L, R>((k & 1) != 0);
		I128 tb = randTicksLR<L, R>(false);
		if (k % 17 == 0) tb = I128(0);
		D a = fromTicksLR<L, R>(ta), b = fromTicksLR<L, R>(tb);
		D r;
		I128 want;
		const char* opName = "+";
		int op = static_cast<int>(nextRng() % 8);
		switch (op)
		{
			case 0: r = a + b; want = OracleLR<L, R>::add(ta, tb); opName = "+"; break;
			case 1: r = a - b; want = OracleLR<L, R>::add(ta, -tb); opName = "-"; break;
			case 2: r = a * b; want = OracleLR<L, R>::mul(ta, tb); opName = "*"; break;
			case 3: r = a / b; want = OracleLR<L, R>::div(ta, tb); opName = "/"; break;
			case 4: r = a; ++r; want = OracleLR<L, R>::add(ta, OracleLR<L, R>::scale()); opName = "++"; break;
			case 5: r = a; --r; want = OracleLR<L, R>::add(ta, -OracleLR<L, R>::scale()); opName = "--"; break;
			case 6: r = a; r.tickUp(); want = OracleLR<L, R>::add(ta, I128(1)); opName = "tickUp"; break;
			default: r = a; r.tickDown(); want = OracleLR<L, R>::add(ta, I128(-1)); opName = "tickDown"; break;
		}
		fmtUdecLRInto(a, sa);
		fmtUdecLRInto(b, sb);
		fmtUdecLRInto(r, got);
		OracleLR<L, R>::fmtInto(want, exp);
		++ac;
		if (got != exp || (r.isZero() && r.getSign()))
		{
			++af;
			if (af <= 40) std::printf("  [FAIL] asym<%zu,%zu> %s %s %s got=%s want=%s\n", L, R, sa.c_str(), opName, sb.c_str(), got.c_str(), exp.c_str());
		}
		else if (!quietHash && (k == 0 || k == sampleStep))
		{
			if (op <= 3)
				std::printf("  [PASS] fuzz %5d/%d | %s %s %s = %s (oracle %s)\n", k + 1, fuzzOps, sa.c_str(), opName, sb.c_str(), got.c_str(), exp.c_str());
			else
				std::printf("  [PASS] fuzz %5d/%d | %s(%s) = %s (oracle %s)\n", k + 1, fuzzOps, opName, sa.c_str(), got.c_str(), exp.c_str());
		}
		line.clear();
		line.append(sa); line.push_back(' '); line.append(opName); line.push_back(' ');
		line.append(sb); line.append(" = "); line.append(got); line.push_back('\n');
		hash.update(line);
	}
}

static std::string runAsymmetricSuite(long& ac, long& af)
{
	static_assert(std::is_same<UDecimal<2>, UDecimal<2, 2>>::value, "UDecimal<N> must alias UDecimal<N,N>");
	Sha256 h;
	testAsymmetricFormat<2, 4>(10000, ac, af, h);
	testAsymmetricFormat<1, 4>(10000, ac, af, h);
	testAsymmetricFormat<4, 1>(10000, ac, af, h);
	testAsymmetricFormat<3, 2>(10000, ac, af, h);
	return h.hex();
}


// ---------- Section [8]: UMatrix Algebraic & 600,000-Weight Battery ----------
template <size_t L, size_t R>
static void runUMatrixAlgebraChecks(long& mc, long& mf)
{
	using D = UDecimal<L, R>;
	using M = UMatrix<L, R>;
	auto chk = [&](bool ok, const std::string& msg) {
		++mc;
		if (!ok) { ++mf; if (mf <= 40) std::printf("  [FAIL] UMatrix<%zu,%zu> %s\n", L, R, msg.c_str()); }
		else if (!quietHash) std::printf("  [PASS] UMatrix<%zu,%zu> %s\n", L, R, msg.c_str());
	};

	// 2x2 identity, transpose involution, add/sub inverse, hadamard, scale
	M a(2, 2), id(2, 2), b(2, 2), tmp(2, 2), tmp2(2, 2);
	a(0, 0) = D("1.25"); a(0, 1) = D("-2.50");
	a(1, 0) = D("3.00"); a(1, 1) = D("0.50");
	id(0, 0) = D("1"); id(1, 1) = D("1");
	b(0, 0) = D("2.00"); b(0, 1) = D("4.00");
	b(1, 0) = D("-1.00"); b(1, 1) = D("3.00");

	a.matMulInto(id, tmp);
	chk(tmp(0, 0) == a(0, 0) && tmp(0, 1) == a(0, 1) && tmp(1, 0) == a(1, 0) && tmp(1, 1) == a(1, 1),
		"A * I == A");

	M at(2, 2), att(2, 2);
	a.transposeInto(at);
	at.transposeInto(att);
	chk(att(0, 1) == a(0, 1) && att(1, 0) == a(1, 0), "(A^T)^T == A");

	a.addInto(b, tmp);
	tmp.subInto(b, tmp2);
	chk(tmp2(0, 0) == a(0, 0) && tmp2(1, 1) == a(1, 1), "(A + B) - B == A");

	a.hadamardInto(b, tmp);
	chk(tmp(0, 0) == D("2.50") && tmp(0, 1) == D("-10.00") && tmp(1, 0) == D("-3.00") && tmp(1, 1) == D("1.50"),
		"Hadamard(A, B) exact");

	a.scaleInto(D("2"), tmp);
	chk(tmp(0, 0) == D("2.50") && tmp(0, 1) == D("-5.00"), "scale(A, 2) exact");

	// matVec: [1.25 -2.50; 3.00 0.50] * [2; 4] = [-7.50; 8.00]
	std::vector<D> x{D("2"), D("4")}, y(2);
	a.matVecInto(x, y);
	chk(y[0] == D("-7.50") && y[1] == D("8.00"), "matVec exact: [-7.50, 8.00]");

	// matMul: A * B = [5.00 -2.50; 5.50 13.50]
	a.matMulInto(b, tmp);
	chk(tmp(0, 0) == D("5.00") && tmp(0, 1) == D("-2.50") && tmp(1, 0) == D("5.50") && tmp(1, 1) == D("13.50"),
		"matMul exact: [5.00 -2.50; 5.50 13.50]");

	// Operator overloads (+, +=, -, -=, unary -, *, s*m, *=, ==, !=)
	M opSum = a + b;
	M opDiff = opSum - b;
	M opNeg = -a;
	M opScaledL = D("2") * a;
	M opScaledR = a * D("2");
	M opProd = a * b;
	M opInPlace = a;
	opInPlace += b;
	opInPlace -= b;
	opInPlace *= D("2");
	M opMatInPlace = a;
	opMatInPlace *= b;
	chk(opDiff == a && opDiff != b && opNeg(0, 0) == -a(0, 0)
		&& opScaledL == opScaledR && opScaledL == opInPlace
		&& opProd == opMatInPlace,
		"operators (+, +=, -, -=, unary -, *, s*m, *=, ==, !=) exact");

	// Residual-conserving matrix delta update: 3 steps of 1/3 -> 1.0 exactly
	M w(2, 2);
	UDecimalExact third = UDecimalExact::fromDecimal("1") / UDecimalExact::fromDecimal("3");
	std::vector<UDecimalExact> deltas(4, third), residuals(4);
	for (int step = 0; step < 3; ++step) w.applyDeltaInto(deltas, residuals);
	bool resOk = true;
	for (size_t i = 0; i < 4; ++i)
		if (w.data()[i] != D("1") || !residuals[i].isZero()) resOk = false;
	chk(resOk, "applyDeltaInto 3 x (1/3) == 1.0 (residual=0)");
}

template <size_t L, size_t R>
static void runUMatrix600kExperiment(long& mc, long& mf, Sha256& hash)
{
	using D = UDecimal<L, R>;
	using M = UMatrix<L, R>;
	constexpr size_t ROWS = 600;
	constexpr size_t COLS = 1000;
	constexpr size_t RHS_COLS = 4;
	constexpr size_t WEIGHTS = ROWS * COLS;

	M w(ROWS, COLS), delta(ROWS, COLS), out(ROWS, COLS), wT(COLS, ROWS);
	M rhs(COLS, RHS_COLS), prod(ROWS, RHS_COLS);
	std::vector<D> x(COLS), y(ROWS);

	// Deterministic small-range PRNG weights (zero loop allocations)
	uint64_t s = 0x517CC1B727220A95ULL ^ (static_cast<uint64_t>(L) * 131u + static_cast<uint64_t>(R));
	auto nextVal = [&]() noexcept -> D {
		s ^= s << 13; s ^= s >> 7; s ^= s << 17;
		int32_t tk = static_cast<int32_t>(s % 1999ULL) - 999; // [-9.99, +9.99] in ticks of 0.01
		D v;
		bool neg = (tk < 0);
		uint32_t mag = static_cast<uint32_t>(neg ? -tk : tk);
		v.setLeftPair(L - 1, static_cast<uint8_t>(mag / 100u));
		v.setRightPair(0, static_cast<uint8_t>(mag % 100u));
		v.setSignRaw(neg);
		return v;
	};
	for (size_t i = 0; i < WEIGHTS; ++i)
	{
		w.data()[i] = nextVal();
		delta.data()[i] = nextVal();
	}
	for (size_t c = 0; c < COLS; ++c) x[c] = nextVal();
	for (size_t i = 0; i < rhs.size(); ++i) rhs.data()[i] = nextVal();

	auto t0 = std::chrono::steady_clock::now();
	w.addInto(delta, out);
	out.subInto(delta, out);
	out.scaleInto(D("0.50"), out);
	out.hadamardInto(w, out);
	auto tElem = std::chrono::steady_clock::now();

	w.transposeInto(wT);
	auto tTrans = std::chrono::steady_clock::now();

	w.matVecInto(x, y);
	auto tMv = std::chrono::steady_clock::now();

	w.matMulInto(rhs, prod);
	auto tMm = std::chrono::steady_clock::now();

	// Sanity check: transpose corner + verify HW-ZMM vs Scalar bit-exact for UMatrix<2,2>
	++mc;
	if (wT(0, ROWS - 1) != w(ROWS - 1, 0) || wT(COLS - 1, 0) != w(0, COLS - 1)) ++mf;
#if defined(UDEC_ENABLE_AVX512)
	if constexpr (L == 2 && R == 2)
	{
		if (udec_effective_backend() == UDecBackend::Avx512)
		{
			M ref(ROWS, COLS);
			const UDecBackend prev = udec_get_backend();
			udec_set_backend(UDecBackend::Scalar);
			w.addInto(delta, ref);
			ref.subInto(delta, ref);
			ref.scaleInto(D("0.50"), ref);
			ref.hadamardInto(w, ref);
			udec_set_backend(prev);
			for (size_t i = 0; i < WEIGHTS; ++i)
			{
				++mc;
				if (std::memcmp(&out.data()[i], &ref.data()[i], sizeof(D)) != 0) ++mf;
			}
		}
	}
#endif
	++mc;
	hash.update(out.data(), out.byteSize());
	hash.update(y.data(), y.size() * sizeof(D));
	hash.update(prod.data(), prod.byteSize());

	if (!quietHash)
	{
		const double msElem = std::chrono::duration<double, std::milli>(tElem - t0).count();
		const double msTrans = std::chrono::duration<double, std::milli>(tTrans - tElem).count();
		const double msMv = std::chrono::duration<double, std::milli>(tMv - tTrans).count();
		const double msMm = std::chrono::duration<double, std::milli>(tMm - tMv).count();
		const double mib = static_cast<double>(w.byteSize()) / (1024.0 * 1024.0);
		const double mvMacs = static_cast<double>(WEIGHTS);
		const double mmMacs = static_cast<double>(ROWS) * static_cast<double>(COLS) * static_cast<double>(RHS_COLS);
		std::printf("  -- UMatrix<%zu,%zu> 600,000-Weight Battery (%zu x %zu, sizeof=%zu, %.2f MiB) --\n",
			L, R, ROWS, COLS, sizeof(D), mib);
		std::printf("     add/sub/scale/hadamard : %6.1f ms  (4 x 600k ops)\n", msElem);
		std::printf("     transpose (600x1000)   : %6.1f ms\n", msTrans);
		std::printf("     matVec (600k MACs)     : %6.1f ms  (%.2f MMAC/s)  y[0]=%s\n",
			msMv, (msMv > 0.0 ? (mvMacs / (msMv * 1000.0)) : 0.0), y[0].toString().c_str());
		std::printf("     matMul (2.4M MACs)     : %6.1f ms  (%.2f MMAC/s)  prod[0,0]=%s\n",
			msMm, (msMm > 0.0 ? (mmMacs / (msMm * 1000.0)) : 0.0), prod(0, 0).toString().c_str());
	}
}

static std::string runUMatrixSuite(long& mc, long& mf)
{
	Sha256 h;
	runUMatrixAlgebraChecks<2, 2>(mc, mf);
	runUMatrixAlgebraChecks<2, 4>(mc, mf);
	runUMatrix600kExperiment<2, 2>(mc, mf, h);
	runUMatrix600kExperiment<2, 4>(mc, mf, h);
	return h.hex();
}


// ---------- Section [9]: Zero-Loss Primitives & Wide UMatrix Suite ----------
template <size_t L, size_t R>
static void testZeroLossFormat(int fuzzCount, long& lc, long& lf, Sha256& hash)
{
	using D = UDecimal<L, R>;
	using W1 = UDecimal<L + 1, R>;
	using W2 = UDecimal<2 * L, 2 * R>;
	using W3 = UDecimal<2 * L + 1, 2 * R>;
	using DR = typename D::DivRemResult;
	static_assert(sizeof(W1) == L + R + 2, "addWide/subWide width");
	static_assert(sizeof(W2) == 2 * (L + R) + 1, "mulWide width");
	static_assert(noexcept(D{}.template widen<L + 1, R>()), "widen noexcept");
	static_assert(noexcept(D{}.addWide(D{})), "addWide noexcept");
	static_assert(noexcept(D{}.subWide(D{})), "subWide noexcept");
	static_assert(noexcept(D{}.mulWide(D{})), "mulWide noexcept on stack size");
	static_assert(noexcept(D{}.divRem(D{})), "divRem noexcept on stack size");

	auto chk = [&](bool ok, const std::string& msg) {
		++lc;
		if (!ok) { ++lf; if (lf <= 40) std::printf("  [FAIL] loss<%zu,%zu> %s\n", L, R, msg.c_str()); }
		else if (!quietHash) std::printf("  [PASS] loss<%zu,%zu> %s\n", L, R, msg.c_str());
	};

	const std::string mx = OracleLR<L, R>::fmt(OracleLR<L, R>::maxT());
	const std::string nmx = OracleLR<L, R>::fmt(-OracleLR<L, R>::maxT());
	const std::string tk = OracleLR<L, R>::fmt(I128(1));
	const std::string one = OracleLR<L, R>::fmt(OracleLR<L, R>::scale());
	const std::string three = OracleLR<L, R>::fmt(OracleLR<L, R>::scale() * I128(3));
	D dmax(mx), dmin(nmx), dtk(tk), done(one), dthree(three), dz;

	W1 aw = dmax.addWide(dmax);
	W1 sw = dmin.subWide(dmax);
	W2 mw = dmax.mulWide(dmax);
	UDecimalExact exAw = dmax.exact() + dmax.exact();
	UDecimalExact exSw = dmin.exact() - dmax.exact();
	UDecimalExact exMw = dmax.exact() * dmax.exact();
	chk(aw.exact() == exAw, mx + " + " + mx + " = " + aw.toString() + " (addWide)");
	chk(sw.exact() == exSw, nmx + " - " + mx + " = " + sw.toString() + " (subWide)");
	chk(mw.exact() == exMw, mx + " * " + mx + " = " + mw.toString() + " (mulWide)");
	chk(dmax.addWide(dmin).isZero() && !dmax.addWide(dmin).getSign(), "max + (-max) = 0 (no -0)");

	// Exact divRem on 1/3, -1/3, 1/-3, -1/-3, 0/0, 1/0, -1/0, 0/3, sat
	DR r13 = done.divRem(dthree);
	bool id13 = !r13.divByZero && !r13.saturated && !r13.exact
		&& (r13.quotient.mulWide(dthree) + r13.remainder == done.template widen<2 * L, 2 * R>())
		&& (r13.quotient.mulWide(dthree).addWide(r13.remainder) == done.template widen<2 * L + 1, 2 * R>());
	chk(id13, "1 / 3 -> q=" + r13.quotient.toString() + " r=" + r13.remainder.toString()
		+ " q*3+r==" + (r13.quotient.mulWide(dthree) + r13.remainder).toString());

	const D signsA[] = {done, -done, done, -done};
	const D signsB[] = {dthree, dthree, -dthree, -dthree};
	bool signIdOk = true;
	for (int k = 0; k < 4; ++k)
	{
		DR dr = signsA[k].divRem(signsB[k]);
		W2 recon = dr.quotient.mulWide(signsB[k]) + dr.remainder;
		if (dr.divByZero || dr.saturated || dr.exact || recon != signsA[k].template widen<2 * L, 2 * R>())
			signIdOk = false;
	}
	chk(signIdOk, "signed divRem identity across (+,+),(-,+),(+,-),(-,-)");

	DR r00 = dz.divRem(dz);
	DR r10 = done.divRem(dz);
	DR rm10 = (-done).divRem(dz);
	DR r03 = dz.divRem(dthree);
	DR rsat = dmax.divRem(dtk);
	DR rnsat = dmin.divRem(dtk);
	chk(r00.divByZero && !r00.saturated && !r00.exact && r00.quotient.isZero() && r00.remainder.isZero(),
		"0 / 0 -> dbz=1 sat=0 q=0 r=0");
	chk(r10.divByZero && r10.saturated && !r10.exact && r10.quotient == dmax && r10.remainder == done.template widen<2 * L, 2 * R>(),
		"1 / 0 -> dbz=1 sat=1 q=max r=1");
	chk(rm10.divByZero && rm10.saturated && !rm10.exact && rm10.quotient == dmin && rm10.remainder == (-done).template widen<2 * L, 2 * R>(),
		"-1 / 0 -> dbz=1 sat=1 q=-max r=-1");
	chk(!r03.divByZero && !r03.saturated && r03.exact && r03.quotient.isZero() && r03.remainder.isZero(),
		"0 / 3 -> exact=1 q=0 r=0");
	chk(!rsat.divByZero && rsat.saturated && !rsat.exact && rsat.quotient == dmax && rsat.remainder.isZero(),
		"max / tick -> sat=1 exact=0 q=max r=0");
	chk(!rnsat.divByZero && rnsat.saturated && !rnsat.exact && rnsat.quotient == dmin && rnsat.remainder.isZero(),
		"-max / tick -> sat=1 exact=0 q=-max r=0");

	// Randomized zero-loss fuzz verifying exact algebraic identities
	std::string line;
	line.reserve(128);
	for (int k = 0; k < fuzzCount; ++k)
	{
		I128 ta = randTicksLR<L, R>((k % 3) == 0);
		I128 tb = randTicksLR<L, R>((k % 2) == 0);
		if (k % 17 == 0) tb = I128(0);
		D a = fromTicksLR<L, R>(ta);
		D b = fromTicksLR<L, R>(tb);
		W1 saw = a.addWide(b);
		W1 ssw = a.subWide(b);
		W2 smw = a.mulWide(b);
		DR sdr = a.divRem(b);
		// Check exact integer arithmetic via W2 identity + divRem contract.
		bool ok = (saw.template widen<2 * L, 2 * R>() == a.template widen<2 * L, 2 * R>() + b.template widen<2 * L, 2 * R>())
			&& (ssw.template widen<2 * L, 2 * R>() == a.template widen<2 * L, 2 * R>() - b.template widen<2 * L, 2 * R>());
		if (k < 250)
		{
			ok = ok && (smw.exact() == a.exact() * b.exact())
				&& (saw.exact() == a.exact() + b.exact())
				&& (ssw.exact() == a.exact() - b.exact());
		}
		if (!sdr.divByZero && !sdr.saturated)
		{
			W2 recon = sdr.quotient.mulWide(b) + sdr.remainder;
			W3 reconW = sdr.quotient.mulWide(b).addWide(sdr.remainder);
			ok = ok && (recon == a.template widen<2 * L, 2 * R>())
				&& (reconW == a.template widen<2 * L + 1, 2 * R>())
				&& (sdr.exact == sdr.remainder.isZero());
		}
		else if (sdr.divByZero)
		{
			ok = ok && (sdr.remainder == a.template widen<2 * L, 2 * R>());
		}
		else
		{
			ok = ok && sdr.remainder.isZero() && !sdr.exact;
		}
		++lc;
		if (!ok)
		{
			++lf;
			if (lf <= 40)
				std::printf("  [FAIL] loss<%zu,%zu> fuzz k=%d a=%s b=%s\n", L, R, k, a.toString().c_str(), b.toString().c_str());
		}
		hash.update(&saw, sizeof(saw));
		hash.update(&ssw, sizeof(ssw));
		hash.update(&smw, sizeof(smw));
		hash.update(&sdr.quotient, sizeof(sdr.quotient));
		hash.update(&sdr.remainder, sizeof(sdr.remainder));
	}
}

static std::string runLosslessSuite(long& lc, long& lf)
{
	Sha256 h;
	testZeroLossFormat<2, 2>(4000, lc, lf, h);
	testZeroLossFormat<2, 4>(2000, lc, lf, h);

	auto chk = [&](bool ok, const std::string& msg) {
		++lc;
		if (!ok) { ++lf; if (lf <= 40) std::printf("  [FAIL] lossless %s\n", msg.c_str()); }
		else if (!quietHash) std::printf("  [PASS] lossless %s\n", msg.c_str());
	};

	// AVX-512 wide batch vs Scalar parity across 16,384 pairs + tail lengths.
	{
		const size_t N = 16384;
		std::vector<UDecimal<2, 2>> a(N), b(N), qRef(N), qGot(N);
		std::vector<UDecimal<3, 2>> awRef(N), awGot(N), swRef(N), swGot(N);
		std::vector<UDecimal<4, 4>> mwRef(N), mwGot(N), rRef(N), rGot(N);
		std::vector<uint8_t> exRef(N), exGot(N), satRef(N), satGot(N), dbzRef(N), dbzGot(N);
		const int32_t eA[] = {0, 0, 1, -1, 99999999, -99999999, 99999999, 10000, -10000, 99999999, -99999999, 67108865, -90071992, 5000, -5000, 12345678};
		const int32_t eB[] = {0, 1, 0, 0, 99999999, 99999999, -99999999, 30000, 30000, 1, 1, 99999999, 99999999, -30000, -30000, 87654321};
		for (size_t i = 0; i < 16; ++i) { a[i] = fromTicks<2>(I128(eA[i])); b[i] = fromTicks<2>(I128(eB[i])); }
		for (size_t i = 16; i < N; ++i)
		{
			a[i] = fromTicks<2>(randTicks<2>(true));
			b[i] = (i % 13 == 0) ? UDecimal<2, 2>{} : fromTicks<2>(randTicks<2>(true));
		}
		const UDecBackend saved = udec_get_backend();
		udec_set_backend(UDecBackend::Scalar);
		for (size_t i = 0; i < N; ++i)
		{
			awRef[i] = a[i].addWide(b[i]);
			swRef[i] = a[i].subWide(b[i]);
			mwRef[i] = a[i].mulWide(b[i]);
			auto dr = a[i].divRem(b[i]);
			qRef[i] = dr.quotient; rRef[i] = dr.remainder;
			exRef[i] = dr.exact ? 1u : 0u;
			satRef[i] = dr.saturated ? 1u : 0u;
			dbzRef[i] = dr.divByZero ? 1u : 0u;
		}
		udec_set_backend(saved);
		std::unique_ptr<bool[]> exB(new bool[N]()), satB(new bool[N]()), dbzB(new bool[N]());
		const bool hwAvx = (udec_effective_backend() == UDecBackend::Avx512 && udec_avx512_compiled_in());
		udec2_add_wide_batch(a.data(), b.data(), awGot.data(), N);
		udec2_sub_wide_batch(a.data(), b.data(), swGot.data(), N);
		udec2_mul_wide_batch(a.data(), b.data(), mwGot.data(), N);
		udec2_div_rem_batch(a.data(), b.data(), qGot.data(), rGot.data(), exB.get(), satB.get(), dbzB.get(), N);
		long mm = 0;
		for (size_t i = 0; i < N; ++i)
		{
			exGot[i] = exB[i] ? 1u : 0u; satGot[i] = satB[i] ? 1u : 0u; dbzGot[i] = dbzB[i] ? 1u : 0u;
			if (std::memcmp(&awGot[i], &awRef[i], sizeof(UDecimal<3, 2>)) != 0) ++mm;
			if (std::memcmp(&swGot[i], &swRef[i], sizeof(UDecimal<3, 2>)) != 0) ++mm;
			if (std::memcmp(&mwGot[i], &mwRef[i], sizeof(UDecimal<4, 4>)) != 0) ++mm;
			if (std::memcmp(&qGot[i], &qRef[i], sizeof(UDecimal<2, 2>)) != 0) ++mm;
			if (std::memcmp(&rGot[i], &rRef[i], sizeof(UDecimal<4, 4>)) != 0) ++mm;
			if (exGot[i] != exRef[i] || satGot[i] != satRef[i] || dbzGot[i] != dbzRef[i]) ++mm;
			h.update(&awGot[i], sizeof(UDecimal<3, 2>));
			h.update(&swGot[i], sizeof(UDecimal<3, 2>));
			h.update(&mwGot[i], sizeof(UDecimal<4, 4>));
			h.update(&qGot[i], sizeof(UDecimal<2, 2>));
			h.update(&rGot[i], sizeof(UDecimal<4, 4>));
		}
		const size_t tails[] = {1, 7, 15, 16, 17, 31, 32, 33};
		for (size_t tn : tails)
		{
			udec2_mul_wide_batch(a.data(), b.data(), mwGot.data(), tn);
			udec2_div_rem_batch(a.data(), b.data(), qGot.data(), rGot.data(), exB.get(), satB.get(), dbzB.get(), tn);
			for (size_t i = 0; i < tn; ++i)
			{
				if (std::memcmp(&mwGot[i], &mwRef[i], sizeof(UDecimal<4, 4>)) != 0) ++mm;
				if (std::memcmp(&qGot[i], &qRef[i], sizeof(UDecimal<2, 2>)) != 0) ++mm;
				if (std::memcmp(&rGot[i], &rRef[i], sizeof(UDecimal<4, 4>)) != 0) ++mm;
			}
		}
		chk(mm == 0, std::string("wide batch parity (16,384 elems + tails, ")
			+ (hwAvx ? "HW-ZMM vs Scalar)" : "SCALAR vs Scalar)"));
	}

	// UMatrix wide matVecWide / matMulWide vs exact UDecimalExact oracle + quantizeInto.
	{
		using M2 = UMatrix<2, 2>;
		using W2 = M2::WideMatrix;
		static_assert(M2::WIDE_L == 6 && M2::WIDE_R == 4, "WIDE_L/WIDE_R");
		M2 w(4, 5), x(5, 1), rhs(5, 3);
		w(0, 0) = UDecimal<2, 2>("9999.9999"); w(0, 1) = UDecimal<2, 2>("9999.9999");
		w(0, 2) = UDecimal<2, 2>("-0.0001"); w(0, 3) = UDecimal<2, 2>("1.2345"); w(0, 4) = UDecimal<2, 2>("0.5000");
		for (size_t r = 1; r < 4; ++r)
			for (size_t c = 0; c < 5; ++c)
				w(r, c) = fromTicks<2>(I128(static_cast<int64_t>((r * 37 + c * 91) * 1111) - 50000));
		x(0, 0) = UDecimal<2, 2>("9999.9999"); x(1, 0) = UDecimal<2, 2>("9999.9999");
		x(2, 0) = UDecimal<2, 2>("0.0001"); x(3, 0) = UDecimal<2, 2>("-2.3456"); x(4, 0) = UDecimal<2, 2>("3.1415");
		for (size_t i = 0; i < rhs.size(); ++i)
			rhs.data()[i] = fromTicks<2>(I128(static_cast<int64_t>(i * 7777) - 40000));

		W2 yw = w.matVecWide(x);
		W2 pw = w.matMulWide(rhs);
		bool mvOk = true, mmOk = true, qOk = true;
		for (size_t r = 0; r < 4; ++r)
		{
			UDecimalExact ex{};
			for (size_t c = 0; c < 5; ++c) ex = ex + w(r, c).exact() * x(c, 0).exact();
			if (yw(r, 0).exact() != ex) mvOk = false;
		}
		for (size_t i = 0; i < 4; ++i)
		{
			for (size_t j = 0; j < 3; ++j)
			{
				UDecimalExact ex{};
				for (size_t k = 0; k < 5; ++k) ex = ex + w(i, k).exact() * rhs(k, j).exact();
				if (pw(i, j).exact() != ex) mmOk = false;
			}
		}
		M2 qMat(4, 3);
		pw.quantizeInto(qMat);
		for (size_t i = 0; i < pw.size(); ++i)
		{
			UDecimalQuantizationStatus st;
			UDecimal<2, 2> ref = UDecimal<2, 2>::quantizeExact(pw.data()[i].exact(), st);
			if (qMat.data()[i] != ref) qOk = false;
		}
		chk(mvOk, "UMatrix<2,2>::matVecWide == UDecimalExact oracle (row0=" + yw(0, 0).toString() + ")");
		chk(mmOk, "UMatrix<2,2>::matMulWide == UDecimalExact oracle");
		chk(qOk, "UMatrix<6,4>::quantizeInto<2,2> == quantizeExact (single-step RNE)");
		h.update(yw.data(), yw.byteSize());
		h.update(pw.data(), pw.byteSize());
	}

	// 600,000-weight UMatrix<2,2>::matVecWide + 32x64x8 matMulWide (HW-ZMM == Scalar + timing)
	{
		using M2 = UMatrix<2, 2>;
		using W2 = M2::WideMatrix;
		constexpr size_t ROWS = 600, COLS = 1000;
		M2 w(ROWS, COLS), x(COLS, 1), a32(32, 64), b64(64, 8);
		W2 yGot(ROWS, 1), yRef(ROWS, 1), pGot(32, 8), pRef(32, 8);
		uint64_t lrng = 0x9E3779B97F4A7C15ULL;
		auto nxt = [&]() noexcept -> UDecimal<2, 2> {
			lrng ^= lrng << 13; lrng ^= lrng >> 7; lrng ^= lrng << 17;
			return fromTicks<2>(I128(static_cast<int64_t>(lrng % 1999ULL) - 999));
		};
		for (size_t i = 0; i < w.size(); ++i) w.data()[i] = nxt();
		for (size_t i = 0; i < x.size(); ++i) x.data()[i] = nxt();
		for (size_t i = 0; i < a32.size(); ++i) a32.data()[i] = nxt();
		for (size_t i = 0; i < b64.size(); ++i) b64.data()[i] = nxt();

		const UDecBackend saved = udec_get_backend();
		udec_set_backend(UDecBackend::Scalar);
		w.matVecWideInto(x, yRef);
		a32.matMulWideInto(b64, pRef);
		udec_set_backend(saved);

		auto t0 = std::chrono::steady_clock::now();
		w.matVecWideInto(x, yGot);
		auto t1 = std::chrono::steady_clock::now();
		a32.matMulWideInto(b64, pGot);
		double mvMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
		long mm = 0;
		for (size_t i = 0; i < yGot.size(); ++i)
			if (std::memcmp(&yGot.data()[i], &yRef.data()[i], sizeof(M2::WideScalar)) != 0) ++mm;
		for (size_t i = 0; i < pGot.size(); ++i)
			if (std::memcmp(&pGot.data()[i], &pRef.data()[i], sizeof(M2::WideScalar)) != 0) ++mm;
		const bool hwAvx = (udec_effective_backend() == UDecBackend::Avx512 && udec_avx512_compiled_in());
		chk(mm == 0, std::string("UMatrix<2,2> 600k matVecWide + 32x64x8 matMulWide (")
			+ (hwAvx ? "HW-ZMM" : "SCALAR") + ") y[0]=" + yGot(0, 0).toString());
		if (!quietHash)
			std::printf("    matVecWide (600k, %-6s): %6.1f ms  y[0]=%s\n",
				hwAvx ? "HW-ZMM" : "SCALAR", mvMs, yGot(0, 0).toString().c_str());
		h.update(yGot.data(), yGot.byteSize());
		h.update(pGot.data(), pGot.byteSize());
	}
	return h.hex();
}

static bool runLargeNProbe()
{
	const size_t BIG = 20000;
	auto a = std::make_unique<UDecimal<BIG>>("12.5");
	auto b = std::make_unique<UDecimal<BIG>>("2.5");
	auto prod = std::make_unique<UDecimal<BIG>>((*a) * (*b));
	auto quot = std::make_unique<UDecimal<BIG>>((*a) / (*b));
	bool ok = (prod->leftPair(BIG - 1) == 31 && prod->rightPair(0) == 25 && !prod->getSign())
		&& (quot->leftPair(BIG - 1) == 5 && quot->rightPair(0) == 0 && !quot->getSign());
	for (size_t i = 0; i + 1 < BIG; ++i)
		if (prod->leftPair(i) != 0 || quot->leftPair(i) != 0) ok = false;
	for (size_t i = 1; i < BIG; ++i)
		if (prod->rightPair(i) != 0 || quot->rightPair(i) != 0) ok = false;
	const size_t AL = 1000, AR = 5000;
	auto aa = std::make_unique<UDecimal<AL, AR>>("12.5");
	auto ab = std::make_unique<UDecimal<AL, AR>>("2.5");
	auto ap = std::make_unique<UDecimal<AL, AR>>((*aa) * (*ab));
	auto aq = std::make_unique<UDecimal<AL, AR>>((*aa) / (*ab));
	bool aok = (ap->leftPair(AL - 1) == 31 && ap->rightPair(0) == 25 && !ap->getSign())
		&& (aq->leftPair(AL - 1) == 5 && aq->rightPair(0) == 0 && !aq->getSign());
	for (size_t i = 0; i + 1 < AL; ++i)
		if (ap->leftPair(i) != 0 || aq->leftPair(i) != 0) aok = false;
	for (size_t i = 1; i < AR; ++i)
		if (ap->rightPair(i) != 0 || aq->rightPair(i) != 0) aok = false;
	ok = ok && aok;
	if (!quietHash)
	{
		std::printf("  [%s] UDecimal<20000>(\"12.5\") * UDecimal<20000>(\"2.5\") = %u.%02u...00 (heap scratch)\n",
			ok ? "PASS" : "FAIL", static_cast<unsigned>(prod->leftPair(BIG - 1)), static_cast<unsigned>(prod->rightPair(0)));
		std::printf("  [%s] UDecimal<20000>(\"12.5\") / UDecimal<20000>(\"2.5\") = %u.%02u...00 (heap scratch)\n",
			ok ? "PASS" : "FAIL", static_cast<unsigned>(quot->leftPair(BIG - 1)), static_cast<unsigned>(quot->rightPair(0)));
		std::printf("  [%s] UDecimal<1000,5000>(\"12.5\") * / UDecimal<1000,5000>(\"2.5\") = %u.%02u / %u.%02u (heap scratch)\n",
			aok ? "PASS" : "FAIL",
			static_cast<unsigned>(ap->leftPair(AL - 1)), static_cast<unsigned>(ap->rightPair(0)),
			static_cast<unsigned>(aq->leftPair(AL - 1)), static_cast<unsigned>(aq->rightPair(0)));
	}
	return ok;
}

// Unique checkpoint file for each battery process and backend; removed on scope exit.
struct BatteryCheckpoint
{
	std::string path;

	explicit BatteryCheckpoint(const char* prefix)
	{
		static unsigned sequence = 0;
#ifdef _WIN32
		const unsigned long pid = static_cast<unsigned long>(::_getpid());
#else
		const unsigned long pid = static_cast<unsigned long>(::getpid());
#endif
		path = std::string(prefix) + "_" + udec_backend_name(udec_get_backend()) + "_" +
		       std::to_string(pid) + "_" + std::to_string(sequence++) + ".umat";
	}
	BatteryCheckpoint(const BatteryCheckpoint&) = delete;
	BatteryCheckpoint& operator=(const BatteryCheckpoint&) = delete;
	~BatteryCheckpoint() { std::remove(path.c_str()); }
};

int main(int argc, char** argv)
{
	std::string dumpPath, casesPath;
	bool doLargeN = false;
	size_t avxCount = 100000;
	std::string reqBackend = "auto";

	for (int i = 1; i < argc; ++i)
	{
		std::string arg = argv[i];
		if (arg == "--help" || arg == "-h")
		{
			std::printf("Usage: udecimal_battery [--quiet-hash] [--test-large-n] [--backend auto|scalar|avx512|avx2|avx|sse42|neon] [--avx512-count N] [--dump FILE] [--cases FILE]\n");
			return 0;
		}
		else if (arg == "--quiet-hash") quietHash = true;
		else if (arg == "--test-large-n") doLargeN = true;
		else if (arg == "--dump" && i + 1 < argc) dumpPath = argv[++i];
		else if (arg == "--cases" && i + 1 < argc) casesPath = argv[++i];
		else if (arg == "--backend" && i + 1 < argc) reqBackend = argv[++i];
		else if (arg == "--avx512-count" && i + 1 < argc) avxCount = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
		else
		{
			std::fprintf(stderr, "Unknown or incomplete argument: %s\n", arg.c_str());
			return 2;
		}
	}

	if (reqBackend == "scalar") udec_set_backend(UDecBackend::Scalar);
	else if (reqBackend == "avx512") udec_set_backend(UDecBackend::Avx512);
	else if (reqBackend == "avx2") udec_set_backend(UDecBackend::Avx2);
	else if (reqBackend == "avx") udec_set_backend(UDecBackend::Avx);
	else if (reqBackend == "sse42") udec_set_backend(UDecBackend::Sse42);
	else if (reqBackend == "neon") udec_set_backend(UDecBackend::Neon);
	else udec_set_backend(UDecBackend::Auto);

	if (!casesPath.empty()) casesOut.open(casesPath);

	auto t0 = std::chrono::steady_clock::now();
	const auto& ci = udec_cpu_info();
	const UDecBackend eff = udec_effective_backend();

	if (!quietHash)
	{
		std::printf("=================================================================\n");
		std::printf("  UDecimal Adversarial & Parity Battery\n");
		std::printf("=================================================================\n");
#if defined(UDEC_ENABLE_AVX512)
		std::printf("  Build AVX-512 : ENABLED (%s)\n", udec_avx512_impl_name());
#else
		std::printf("  Build AVX-512 : OFF (portable scalar C++ default)\n");
#endif
#if defined(UDEC_ENABLE_CUDA) || defined(__CUDACC__)
		std::printf("  Build CUDA    : ENABLED\n");
#else
		std::printf("  Build CUDA    : OFF (opt-in via -DUDEC_CUDA=ON)\n");
#endif
		std::printf("  CPU AVX-512   : usable=%s (F=%d DQ=%d BW=%d VL=%d OSXSAVE=%d XCR0=0x%llx)\n",
			ci.usable ? "YES" : "NO",
			ci.avx512f ? 1 : 0, ci.avx512dq ? 1 : 0, ci.avx512bw ? 1 : 0, ci.avx512vl ? 1 : 0,
			ci.osxsave ? 1 : 0, static_cast<unsigned long long>(ci.xcr0));
		std::printf("  Backend       : requested=%s effective=%s\n",
			udec_backend_name(udec_get_backend()), udec_backend_name(eff));
		std::printf("-----------------------------------------------------------------\n");
	}

	auto secStart = std::chrono::steady_clock::now();
	long c0 = checks, f0 = fails;

	showLiveChecks = !quietHash;
	beginLiveSection("[1] House Rules & Edge Cases (N=1..4, 8..10): saturation, no -0, div-by-zero, int64 limits");
	directed<1>(); directed<2>(); directed<3>(); directed<4>();
	{
		UDecimal<8> a(LLONG_MIN); logline("N=8 LLONG_MIN = " + a.toString());
		UDecimal<10> b(LLONG_MIN); logline("N=10 LLONG_MIN = " + b.toString());
		UDecimal<9> c(LLONG_MIN); logline("N=9 LLONG_MIN = " + c.toString());
		expect(b.toString() == "-9223372036854775808.00000000000000000000", "N=10 LLONG_MIN exact => " + b.toString());
		UDecimal<10> u(ULLONG_MAX); logline("N=10 ULLONG_MAX = " + u.toString());
		expect(u.toString() == "18446744073709551615.00000000000000000000", "N=10 ULLONG_MAX exact => " + u.toString());
	}
	endLiveSection();
	auto secEnd = std::chrono::steady_clock::now();
	if (!quietHash)
		std::printf("[1] House Rules & Edge Cases (N=1..4, 8..10) : %7ld checks, %ld fails (%.1f ms)\n",
			checks - c0, fails - f0, std::chrono::duration<double, std::milli>(secEnd - secStart).count());

	secStart = secEnd; c0 = checks; f0 = fails;
	beginLiveSection("[2] Odometer & Operator Crossings (++/--, tickUp/tickDown, self-aliasing)");
	odometerAndAliasing<1>(); odometerAndAliasing<2>(); odometerAndAliasing<3>(); odometerAndAliasing<4>();
	endLiveSection();
	secEnd = std::chrono::steady_clock::now();
	if (!quietHash)
		std::printf("[2] Odometer & Operator Crossings            : %7ld checks, %ld fails (%.1f ms)\n",
			checks - c0, fails - f0, std::chrono::duration<double, std::milli>(secEnd - secStart).count());

	secStart = secEnd; c0 = checks; f0 = fails;
	beginLiveSection("[3] Strict Parser, Stream Extraction & RNE Half-to-Even Ties");
	parseTests<1>(); parseTests<2>(); parseTests<3>(); parseTests<4>();
	rneTests<1>(); rneTests<2>(); rneTests<3>(); rneTests<4>();
	endLiveSection();
	secEnd = std::chrono::steady_clock::now();
	if (!quietHash)
		std::printf("[3] Strict Parser, Streams & RNE Ties        : %7ld checks, %ld fails (%.1f ms)\n",
			checks - c0, fails - f0, std::chrono::duration<double, std::milli>(secEnd - secStart).count());

	secStart = secEnd; c0 = checks; f0 = fails;
	beginLiveSection("[4] UDecimalExact Rational Arithmetic & Residual Conservation");
	exactTests<1>(); exactTests<2>(); exactTests<3>(); exactTests<4>();
	endLiveSection();
	secEnd = std::chrono::steady_clock::now();
	if (!quietHash)
		std::printf("[4] UDecimalExact & Residual Conservation    : %7ld checks, %ld fails (%.1f ms)\n",
			checks - c0, fails - f0, std::chrono::duration<double, std::milli>(secEnd - secStart).count());

	showLiveChecks = false;
	secStart = secEnd; c0 = checks; f0 = fails;
	beginLiveSection("[5] Randomized Fuzz Battery (240,000+ ops across N=1..4)");
	fuzz<1>(60000); fuzz<2>(60000); fuzz<3>(60000); fuzz<4>(60000);
	secEnd = std::chrono::steady_clock::now();
	if (!quietHash)
		std::printf("[5] Randomized Fuzz Battery (%ld ops)     : %7ld checks, %ld fails (%.1f ms)\n",
			fuzzops, checks - c0, fails - f0, std::chrono::duration<double, std::milli>(secEnd - secStart).count());

	secStart = secEnd;
	beginLiveSection("[6] AVX-512 Inline-Asm / Intrinsics vs Scalar Batch Parity");
	long avxChecks = 0, avxFails = 0;
	bool usedHwAvx512 = false;
	std::string batchHash = runAvx512Parity(avxCount, avxChecks, avxFails, usedHwAvx512);
	checks += avxChecks;
	fails += avxFails;
	secEnd = std::chrono::steady_clock::now();
	if (!quietHash)
		std::printf("[6] AVX-512 Batch Parity (%-6s)           : %7ld checks, %ld fails (%.1f ms)\n",
			usedHwAvx512 ? "HW-ZMM" : "SCALAR",
			avxChecks, avxFails, std::chrono::duration<double, std::milli>(secEnd - secStart).count());

	secStart = secEnd;
	beginLiveSection("[7] Asymmetric Formats UDecimal<2,4>, <1,4>, <4,1>, <3,2>");
	long asymChecks = 0, asymFails = 0;
	std::string asymHash = runAsymmetricSuite(asymChecks, asymFails);
	checks += asymChecks;
	fails += asymFails;
	secEnd = std::chrono::steady_clock::now();
	if (!quietHash)
		std::printf("[7] Asymmetric UDecimal<L,R> Suite           : %7ld checks, %ld fails (%.1f ms)\n",
			asymChecks, asymFails, std::chrono::duration<double, std::milli>(secEnd - secStart).count());

	secStart = secEnd;
	beginLiveSection("[8] UMatrix Algebraic & 600,000-Weight Experimental Battery");
	long matChecks = 0, matFails = 0;
	std::string umatrixHash = runUMatrixSuite(matChecks, matFails);
	checks += matChecks;
	fails += matFails;
	secEnd = std::chrono::steady_clock::now();
	if (!quietHash)
		std::printf("[8] UMatrix 600k-Weight Battery              : %7ld checks, %ld fails (%.1f ms)\n",
			matChecks, matFails, std::chrono::duration<double, std::milli>(secEnd - secStart).count());

	secStart = secEnd;
	beginLiveSection("[9] Zero-Loss Primitives (addWide, subWide, mulWide, divRem, matVecWide, matMulWide)");
	long lossChecks = 0, lossFails = 0;
	std::string losslessHash = runLosslessSuite(lossChecks, lossFails);
	checks += lossChecks;
	fails += lossFails;
	secEnd = std::chrono::steady_clock::now();
	if (!quietHash)
		std::printf("[9] Zero-Loss Primitives Suite               : %7ld checks, %ld fails (%.1f ms)\n",
			lossChecks, lossFails, std::chrono::duration<double, std::milli>(secEnd - secStart).count());

	if (doLargeN)
	{
		secStart = secEnd;
		beginLiveSection("[+] Large-N Stack Safety Probe (UDecimal<20000> & <1000,5000> mul/div)");
		bool largeNOk = runLargeNProbe();
		++checks;
		if (!largeNOk) ++fails;
		secEnd = std::chrono::steady_clock::now();
		if (!quietHash)
			std::printf("[+] Large-N Probe UDecimal<20000> mul/div    : %s (%.1f ms)\n",
				largeNOk ? "PASS" : "FAIL", std::chrono::duration<double, std::milli>(secEnd - secStart).count());
	}

	if (!dumpPath.empty())
	{
		std::ofstream df(dumpPath, std::ios::binary);
		df.write(transcript.data(), static_cast<std::streamsize>(transcript.size()));
	}

	Sha256 all;
	all.update(transcript);
	const std::string transcriptSha = all.hex();
	auto t1 = std::chrono::steady_clock::now();
	const double totalMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

	if (!quietHash)
	{
		std::printf("-----------------------------------------------------------------\n");
		std::printf("Summary\n");
		std::printf("  checks=%ld fuzzops=%ld fails=%ld elapsed_ms=%.1f\n", checks, fuzzops, fails, totalMs);
		std::printf("  BACKEND_EFFECTIVE=%s\n", udec_backend_name(eff));
		std::printf("  TRANSCRIPT_SHA256=%s\n", transcriptSha.c_str());
		std::printf("  BATCH_SHA256=%s\n", batchHash.c_str());
		std::printf("  ASYM_SHA256=%s\n", asymHash.c_str());
		std::printf("  UMATRIX_SHA256=%s\n", umatrixHash.c_str());
		std::printf("  LOSSLESS_SHA256=%s\n", losslessHash.c_str());
		std::printf("=================================================================\n");
	}
	else
	{
		std::printf("checks=%ld fuzzops=%ld fails=%ld backend=%s hw_avx512=%d hw_avx2=%d elapsed_ms=%.1f\n",
			checks, fuzzops, fails, udec_backend_name(eff), usedHwAvx512 ? 1 : 0, ci.usable_avx2 ? 1 : 0, totalMs);
		std::printf("TRANSCRIPT_SHA256=%s\n", transcriptSha.c_str());
		std::printf("BATCH_SHA256=%s\n", batchHash.c_str());
		std::printf("ASYM_SHA256=%s\n", asymHash.c_str());
		std::printf("UMATRIX_SHA256=%s\n", umatrixHash.c_str());
		std::printf("LOSSLESS_SHA256=%s\n", losslessHash.c_str());
	}
		// P0/P1 hardening regression checks (hidden friends, overflow guard, aliasing, bounded >>, 2/5 reduction).
	{
		const UDecimal<2> ha("2.50");
		bool hok = ((1 + ha) == UDecimal<2>("3.50")) && (1 < ha) && (ha > 2) && ((5 - ha) == ha);
		UMatrix<2, 2> hm(2, 2);
		hm(0, 0) = UDecimal<2>("1.00"); hm(0, 1) = UDecimal<2>("2.00");
		hm(1, 0) = UDecimal<2>("3.00"); hm(1, 1) = UDecimal<2>("4.00");
		const UMatrix<2, 2> sm = 2 * hm;
		hok = hok && (sm(1, 1) == UDecimal<2>("8.00"));
		hm.scaleInto(hm(0, 1), hm);
		hok = hok && (hm(0, 0) == UDecimal<2>("2.00")) && (hm(1, 1) == UDecimal<2>("8.00"));
		bool caughtLen = false;
		try {
			UMatrix<2, 2> bad(std::numeric_limits<size_t>::max() / 2 + 1, 2);
			(void)bad;
		} catch (const std::length_error&) { caughtLen = true; }
		hok = hok && caughtLen;
		UDecimal<2> dq[2] = { UDecimal<2>("12.34"), UDecimal<2>("5.00") };
		UDecimal<2> dd[2] = { UDecimal<2>("0.00"), UDecimal<2>("2.00") };
		UDecimal<4, 4> dr[2];
		udec2_div_rem_batch(dq, dd, dq, dr, nullptr, nullptr, nullptr, 2);
		hok = hok && (dr[0] == UDecimal<4, 4>("12.34")) && (dq[1] == UDecimal<2>("2.50"));
		std::string huge(5000, '1');
		std::istringstream iss(huge);
		UDecimal<2> hv;
		iss >> hv;
		hok = hok && iss.fail();
		const UDecimalExact ex = UDecimalExact::fromDecimal("1.25000000000000000000");
		hok = hok && (ex == UDecimalExact::fromDecimal("1.25"));
		UDecimal<2> au("1.00");
		UDecimalExact res = UDecimalExact::fromDecimal("0.0001");
		auto st = au.applyExactUpdate(UDecimalExact::fromDecimal("0.00"), res);
		(void)st;
		hok = hok && (au == UDecimal<2>("1.0001"));
		if (hok) ++checks; else ++fails;
		if (!quietHash) std::printf("  [%s] P0/P1 hardening regression checks\n", hok ? "PASS" : "FAIL");
	}
		// Commit B regression checks: castTo, fma, sqrt, roundTo, double/float bridge,
	// UMatrix C FILE* binary checkpoint I/O (round-trip + corruption rejection), and AVX2/NEON parity.
	{
		bool bok = true;
		UDecimalQuantizationStatus st{};
		const UDecimal<2, 2> x("12.3456");
		const UDecimal<4, 4> xw = x.castTo<4, 4>(st);
		bok = bok && st.exact() && (xw == UDecimal<4, 4>("12.3456"));
		const UDecimal<2, 1> xn = x.castTo<2, 1>(st);
		bok = bok && st.rounded && !st.saturated && (xn == UDecimal<2, 1>("12.35"));
		bok = bok && (UDecimal<2, 2>("1.2250").castTo<2, 1>() == UDecimal<2, 1>("1.22"));
		bok = bok && (UDecimal<2, 2>("1.2350").castTo<2, 1>() == UDecimal<2, 1>("1.24"));
		const UDecimal<1, 1> xsat = UDecimal<2, 2>("1234.56").castTo<1, 1>(st);
		bok = bok && st.saturated && (xsat == UDecimal<1, 1>("99.99"));

		// Exact fused multiply-add: 99.99*99.99 - 9997.0001 = 1.0000 (naive mul saturates!).
		const UDecimal<2, 2> fc = UDecimal<2, 2>::fma(UDecimal<2, 2>("1.0005"), UDecimal<2, 2>("1.0005"), UDecimal<2, 2>("0.0000"));
		const UDecimal<2, 2> fSatAvoid = UDecimal<2, 2>::fma(UDecimal<2, 2>("99.99"), UDecimal<2, 2>("99.99"), UDecimal<2, 2>("-9997.0001"));
		bok = bok && (fSatAvoid == UDecimal<2, 2>("1.0000")) && (fc == UDecimal<2, 2>("1.0010"));

		// Exact RNE sqrt.
		bok = bok && (UDecimal<2, 2>("0.0000").sqrt() == UDecimal<2, 2>("0.0000"));
		bok = bok && (UDecimal<2, 2>("-4.0000").sqrt() == UDecimal<2, 2>("0.0000"));
		bok = bok && (UDecimal<2, 2>("4.0000").sqrt() == UDecimal<2, 2>("2.0000"));
		bok = bok && (UDecimal<2, 2>("0.2500").sqrt() == UDecimal<2, 2>("0.5000"));
		bok = bok && (UDecimal<2, 2>("2.0000").sqrt() == UDecimal<2, 2>("1.4142"));
		bok = bok && (UDecimal<2, 2>("9999.9999").sqrt() == UDecimal<2, 2>("100.0000"));
		bok = bok && (UDecimal<2, 4>("2.00000000").sqrt() == UDecimal<2, 4>("1.41421356"));

		// Exact RNE roundTo (even & odd fractional decimal digit counts).
		bok = bok && (UDecimal<2, 2>("12.3450").roundTo(2) == UDecimal<2, 2>("12.3400"));
		bok = bok && (UDecimal<2, 2>("12.3550").roundTo(2) == UDecimal<2, 2>("12.3600"));
		bok = bok && (UDecimal<2, 2>("12.3450").roundTo(1) == UDecimal<2, 2>("12.3000"));
		bok = bok && (UDecimal<2, 2>("12.3500").roundTo(1) == UDecimal<2, 2>("12.4000"));
		bok = bok && (UDecimal<2, 2>("12.5000").roundTo(0) == UDecimal<2, 2>("12.0000"));
		bok = bok && (UDecimal<2, 2>("13.5000").roundTo(0) == UDecimal<2, 2>("14.0000"));

		// Explicit double / float conversion bridge.
		const UDecimal<2, 2> fd = UDecimal<2, 2>::fromDouble(-42.125, st);
		bok = bok && (fd == UDecimal<2, 2>("-42.1250")) && (fd.toDouble() == -42.125);
		const UDecimal<2, 2> ff = UDecimal<2, 2>::fromFloat(3.5f, st);
		bok = bok && (ff == UDecimal<2, 2>("3.5000")) && (ff.toFloat() == 3.5f);
		const UDecimal<2, 2> finf = UDecimal<2, 2>::fromDouble(std::numeric_limits<double>::infinity(), st);
		bok = bok && st.saturated && (finf == UDecimal<2, 2>("9999.9999"));
		const UDecimal<2, 2> fnan = UDecimal<2, 2>::fromDouble(std::numeric_limits<double>::quiet_NaN(), st);
		bok = bok && (fnan == UDecimal<2, 2>("0.0000"));

		// UMatrix C FILE* binary checkpoint save/load + FNV-1a corruption rejection.
		const BatteryCheckpoint ckFile("udec_test_ckpt");
		const char* ckPath = ckFile.path.c_str();
		UMatrix<2, 2> src(3, 4);
		for (size_t r = 0; r < 3; ++r)
			for (size_t c = 0; c < 4; ++c)
				src(r, c) = UDecimal<2, 2>::fromDouble(static_cast<double>(r * 10 + c) * 0.25 - 1.5);
		UMatrix<2, 2> dst;
		bok = bok && src.saveBinary(ckPath) && dst.loadBinary(ckPath) && (dst == src);
#ifdef _MSC_VER
		FILE* cfp = nullptr;
		if (fopen_s(&cfp, ckPath, "r+b") != 0) cfp = nullptr;
#else
		FILE* cfp = std::fopen(ckPath, "r+b");
#endif
		if (cfp != nullptr)
		{
			std::fseek(cfp, -1, SEEK_END);
			int byte = std::fgetc(cfp);
			std::fseek(cfp, -1, SEEK_END);
			std::fputc(byte ^ 0x55, cfp);
			std::fclose(cfp);
		}
		UMatrix<2, 2> bad;
		bok = bok && !bad.loadBinary(ckPath);

		// AVX2 batch parity against Scalar when available.
		const UDecBackend prevB = udec_get_backend();
		const size_t bn = 37;
		std::vector<UDecimal<2, 2>> ba(bn), bb(bn), oSc(bn), oAlt(bn);
		for (size_t i = 0; i < bn; ++i)
		{
			ba[i] = UDecimal<2, 2>::fromDouble(static_cast<double>(static_cast<int>(i) - 18) * 1.25);
			bb[i] = UDecimal<2, 2>::fromDouble(static_cast<double>(static_cast<int>(i % 9) - 4) * 0.5 + 0.125);
		}
		udec_set_backend(UDecBackend::Scalar);
		udec2_add_batch(ba.data(), bb.data(), oSc.data(), bn);
		if (udec_avx2_compiled_in() && udec_cpu_has_avx2())
		{
			udec_set_backend(UDecBackend::Avx2);
			udec2_add_batch(ba.data(), bb.data(), oAlt.data(), bn);
			for (size_t i = 0; i < bn; ++i) if (oAlt[i] != oSc[i]) bok = false;
			udec_set_backend(UDecBackend::Scalar);
			udec2_mul_batch(ba.data(), bb.data(), oSc.data(), bn);
			udec_set_backend(UDecBackend::Avx2);
			udec2_mul_batch(ba.data(), bb.data(), oAlt.data(), bn);
			for (size_t i = 0; i < bn; ++i) if (oAlt[i] != oSc[i]) bok = false;
			udec_set_backend(UDecBackend::Scalar);
			udec2_sub_batch(ba.data(), bb.data(), oSc.data(), bn);
			udec_set_backend(UDecBackend::Avx2);
			udec2_sub_batch(ba.data(), bb.data(), oAlt.data(), bn);
			for (size_t i = 0; i < bn; ++i) if (oAlt[i] != oSc[i]) bok = false;
			udec_set_backend(UDecBackend::Scalar);
			udec2_div_batch(ba.data(), bb.data(), oSc.data(), bn);
			udec_set_backend(UDecBackend::Avx2);
			udec2_div_batch(ba.data(), bb.data(), oAlt.data(), bn);
			for (size_t i = 0; i < bn; ++i) if (oAlt[i] != oSc[i]) bok = false;
			int64_t tSc[16]{}, tAv[16]{};
			udec_set_backend(UDecBackend::Scalar);
			udec2_mul_ticks64_chunk16(ba.data(), bb.data(), tSc, 16);
			udec_set_backend(UDecBackend::Avx2);
			udec2_mul_ticks64_chunk16(ba.data(), bb.data(), tAv, 16);
			for (size_t i = 0; i < 16; ++i) if (tAv[i] != tSc[i]) bok = false;
		}
		udec_set_backend(prevB);

		if (bok) ++checks; else ++fails;
		if (!quietHash) std::printf("  [%s] Commit B checks (castTo, fma, sqrt, roundTo, double/float, save/loadBinary, AVX2)\n", bok ? "PASS" : "FAIL");
	}

	// Commit C (Round 2) regression checks: exact IEEE-754 fromDouble, saturated contract,
	// roundTo grid clamp, operator>> delimiter & large-<L,R>, batch overlap guards,
	// generic wide-accumulator cancellation, adversarial loadBinary, and asymmetric <1,8>/<8,1>.
	{
		bool r2ok = true;
		auto exactFromDouble = [](double v) -> UDecimalExact {
			if (v == 0.0) return UDecimalExact::fromDecimal("0");
			const bool neg = (v < 0.0);
			const double a = neg ? -v : v;
			int exp2 = 0;
			const double frac = std::frexp(a, &exp2);
			uint64_t mant = static_cast<uint64_t>(std::ldexp(frac, 53));
			int e = exp2 - 53;
			while (mant != 0ULL && (mant & 1ULL) == 0ULL) { mant >>= 1; ++e; }
			UDecimalExact m = UDecimalExact::fromDecimal(std::to_string(mant));
			UDecimalExact two = UDecimalExact::fromDecimal("2");
			UDecimalExact scale = UDecimalExact::fromDecimal("1");
			const int magE = (e < 0) ? -e : e;
			UDecimalExact base = two;
			int k = magE;
			while (k > 0)
			{
				if (k & 1) scale = scale * base;
				k >>= 1;
				if (k > 0) base = base * base;
			}
			UDecimalExact out = (e >= 0) ? (m * scale) : (m / scale);
			return neg ? (-out) : out;
		};

		// 1. Exact binary64 fromDouble: |v| >= 2^53 (no spurious 99 digits), huge doubles, NaN/Inf/-0.
		{
			UDecimalQuantizationStatus st{};
			const double big = 123456789012345677877719597056.0;
			const UDecimal<16, 1> gotBig = UDecimal<16, 1>::fromDouble(big, st);
			const UDecimal<16, 1> refBig = UDecimal<16, 1>::quantizeExact(exactFromDouble(big), st);
			if (gotBig != refBig) r2ok = false;

			const UDecimal<2, 2> hugeSat = UDecimal<2, 2>::fromDouble(1e100, st);
			if (!st.saturated || hugeSat != UDecimal<2, 2>("9999.9999")) r2ok = false;
			const UDecimal<2, 2> hugeNeg = UDecimal<2, 2>::fromDouble(-1e100, st);
			if (!st.saturated || hugeNeg != UDecimal<2, 2>("-9999.9999")) r2ok = false;

			const UDecimal<2, 2> fnan = UDecimal<2, 2>::fromDouble(std::numeric_limits<double>::quiet_NaN(), st);
			if (!st.invalid || st.rounded || st.saturated || st.exact() || fnan != UDecimal<2, 2>("0")) r2ok = false;
			const UDecimal<2, 2> fneg0 = UDecimal<2, 2>::fromDouble(-0.0, st);
			if (!st.exact() || fneg0.getSign() || !fneg0.isZero()) r2ok = false;
			const UDecimal<2, 2> fninf = UDecimal<2, 2>::fromDouble(-std::numeric_limits<double>::infinity(), st);
			if (!st.saturated || fninf != UDecimal<2, 2>("-9999.9999")) r2ok = false;

			// 200 midpoint RNE checks vs quantizeExact across <1,1>, <1,2>, and <2,4>.
			for (int i = 0; i < 200; ++i)
			{
				const double mid11 = (static_cast<double>(i) + 0.5) * 1e-2;
				UDecimalQuantizationStatus s1{}, s2{};
				const auto g1 = UDecimal<1, 1>::fromDouble(mid11, s1);
				const auto q1 = UDecimal<1, 1>::quantizeExact(exactFromDouble(mid11), s2);
				if (g1 != q1 || s1.rounded != s2.rounded || s1.saturated != s2.saturated || s1.underflow != s2.underflow)
					r2ok = false;

				const double mid12 = (static_cast<double>(i) + 0.5) * 1e-4;
				const auto g2 = UDecimal<1, 2>::fromDouble(mid12, s1);
				const auto q2 = UDecimal<1, 2>::quantizeExact(exactFromDouble(mid12), s2);
				if (g2 != q2 || s1.rounded != s2.rounded || s1.saturated != s2.saturated || s1.underflow != s2.underflow)
					r2ok = false;

				const double mid24 = (static_cast<double>(i) + 0.5) * 1e-8;
				const auto g3 = UDecimal<2, 4>::fromDouble(mid24, s1);
				const auto q3 = UDecimal<2, 4>::quantizeExact(exactFromDouble(mid24), s2);
				if (g3 != q3 || s1.rounded != s2.rounded || s1.saturated != s2.saturated || s1.underflow != s2.underflow)
					r2ok = false;
			}
		}

		// 2. Unified saturated contract when maxMag < |exact| < maxMag + 0.5 ulp.
		{
			UDecimalQuantizationStatus sQ{}, sC{}, sF{}, sD{}, sNoSat{};
			(void)UDecimal<1, 1>::quantizeExact(UDecimalExact::fromDecimal("99.9949"), sQ);
			(void)UDecimal<1, 2>("99.9949").castTo<1, 1>(sC);
			(void)UDecimal<1, 1>::fma(UDecimal<1, 1>("0.01"), UDecimal<1, 1>("0.49"), UDecimal<1, 1>("99.99"), &sF);
			(void)UDecimal<1, 1>::fromDouble(99.9949, sD);
			(void)UDecimal<1, 2>("99.9890").castTo<1, 1>(sNoSat);
			if (!sQ.saturated || !sC.saturated || !sF.saturated || !sD.saturated || sNoSat.saturated)
				r2ok = false;
		}

		// 3. roundTo carry-into-saturation clamps onto the fracDigits grid.
		{
			if (UDecimal<1, 1>("99.50").roundTo(0) != UDecimal<1, 1>("99.00")) r2ok = false;
			if (UDecimal<1, 1>("-99.50").roundTo(0) != UDecimal<1, 1>("-99.00")) r2ok = false;
			if (UDecimal<1, 1>("99.95").roundTo(1) != UDecimal<1, 1>("99.90")) r2ok = false;
			if (UDecimal<1, 1>("-99.95").roundTo(1) != UDecimal<1, 1>("-99.90")) r2ok = false;
		}

		// 4. operator>> delimiter preservation & large-<1,2050> stream round-trip.
		{
			std::istringstream iss("12.34,56");
			UDecimal<2, 2> tok("77.77");
			iss >> tok;
			if (!iss.fail() || iss.eof()) r2ok = false;
			iss.clear();
			if (iss.peek() != ',') r2ok = false;
			if (tok != UDecimal<2, 2>("77.77")) r2ok = false;

			const UDecimal<1, 2050> wideOrig(1);
			std::ostringstream oss;
			oss << wideOrig;
			std::istringstream wiss(oss.str());
			UDecimal<1, 2050> wideBack;
			wiss >> wideBack;
			if (!wiss || wideBack != wideOrig) r2ok = false;
		}

		// 5. Bidirectional partial overlap in udec2_*_batch & shifted overlap in udec2_div_rem_batch.
		{
			const UDecBackend prevB = udec_get_backend();
			const UDecBackend modes[3] = { UDecBackend::Scalar, UDecBackend::Avx2, UDecBackend::Avx512 };
			for (UDecBackend mode : modes)
			{
				if (mode == UDecBackend::Avx2 && !(udec_avx2_compiled_in() && udec_cpu_has_avx2())) continue;
				if (mode == UDecBackend::Avx512 && !(udec_avx512_compiled_in() && udec_cpu_has_avx512())) continue;
				udec_set_backend(mode);

				std::vector<UDecimal<2, 2>> buf(10);
				for (size_t i = 0; i < buf.size(); ++i) buf[i] = UDecimal<2, 2>::fromDouble(static_cast<double>(i + 1));
				std::vector<UDecimal<2, 2>> ref(8);
				for (size_t i = 0; i < 8; ++i) ref[i] = buf[i] + buf[i + 2];
				udec2_add_batch(buf.data(), buf.data() + 2, buf.data() + 1, 8);
				for (size_t i = 0; i < 8; ++i) if (buf[i + 1] != ref[i]) r2ok = false;

				std::vector<UDecimal<2, 2>> a(22), b(20);
				for (size_t i = 0; i < 22; ++i) a[i] = UDecimal<2, 2>::fromDouble(static_cast<double>(i + 3) * 1.5);
				for (size_t i = 0; i < 20; ++i) b[i] = UDecimal<2, 2>::fromDouble(static_cast<double>((i % 5) + 1));
				std::vector<UDecimal<2, 2>> qRef(20);
				std::vector<UDecimal<4, 4>> rRef(20), rGot(20);
				for (size_t i = 0; i < 20; ++i)
				{
					auto dr = a[i].divRem(b[i]);
					qRef[i] = dr.quotient;
					rRef[i] = dr.remainder;
				}
				udec2_div_rem_batch(a.data(), b.data(), a.data() + 1, rGot.data(), nullptr, nullptr, nullptr, 20);
				for (size_t i = 0; i < 20; ++i)
					if (a[i + 1] != qRef[i] || rGot[i] != rRef[i]) r2ok = false;
			}
			udec_set_backend(prevB);
		}

		// 6. Generic <1,1> matVecWide & matMulWide cancellation past K = 10,000.
		{
			constexpr size_t K = 21001;
			UMatrix<1, 1> mw(1, K), mx(K, 1);
			for (size_t c = 0; c < 10500; ++c)
			{
				mw(0, c) = UDecimal<1, 1>("99.99");
				mx(c, 0) = UDecimal<1, 1>("99.99");
			}
			for (size_t c = 10500; c < 21000; ++c)
			{
				mw(0, c) = UDecimal<1, 1>("-99.99");
				mx(c, 0) = UDecimal<1, 1>("99.99");
			}
			mw(0, 21000) = UDecimal<1, 1>("0.01");
			mx(21000, 0) = UDecimal<1, 1>("0.01");
			const auto yWide = mw.matVecWide(mx);
			const auto pWide = mw.matMulWide(mx);
			if (yWide(0, 0) != UDecimal<4, 2>("0.0001") || pWide(0, 0) != UDecimal<4, 2>("0.0001"))
				r2ok = false;
		}

		// 7. Adversarial loadBinary suite (header swap, limb>99, bSign=2, -0, (0,huge), oversized).
		{
			const BatteryCheckpoint advFile("udec_adv_ckpt");
			const char* advPath = advFile.path.c_str();
		auto openFile = [](const char* p, const char* m) -> FILE* {
#ifdef _MSC_VER
			FILE* ff = nullptr;
			return (fopen_s(&ff, p, m) == 0) ? ff : nullptr;
#else
			return std::fopen(p, m);
#endif
		};
			auto writeRaw = [&](const std::vector<uint8_t>& bytes) {
				FILE* f = openFile(advPath, "wb");
				if (f != nullptr) { std::fwrite(bytes.data(), 1, bytes.size(), f); std::fclose(f); }
			};
			auto putU32 = [](std::vector<uint8_t>& v, size_t off, uint32_t x) {
				for (size_t i = 0; i < 4; ++i) v[off + i] = static_cast<uint8_t>((x >> (8u * i)) & 0xFFu);
			};
			auto putU64 = [](std::vector<uint8_t>& v, size_t off, uint64_t x) {
				for (size_t i = 0; i < 8; ++i) v[off + i] = static_cast<uint8_t>((x >> (8u * i)) & 0xFFu);
			};
			auto fnv = [](const std::vector<uint8_t>& hdr, const std::vector<uint8_t>& pay) -> uint64_t {
				uint64_t h = UMatrix<2, 2>::fnv1a64Update(14695981039346656037ULL, hdr.data(), 40);
				if (!pay.empty()) h = UMatrix<2, 2>::fnv1a64Update(h, pay.data(), pay.size());
				return h;
			};
			auto makeHdr = [&](uint64_t r, uint64_t c, const std::vector<uint8_t>& pay) {
				std::vector<uint8_t> h(48, 0u);
				h[0] = 'U'; h[1] = 'M'; h[2] = 'A'; h[3] = 'T';
				putU32(h, 4, 1u); putU64(h, 8, 2u); putU64(h, 16, 2u);
				putU64(h, 24, r); putU64(h, 32, c);
				putU64(h, 40, fnv(h, pay));
				return h;
			};

			UMatrix<2, 2> sentinel(1, 1);
			sentinel(0, 0) = UDecimal<2, 2>("42.42");
			UMatrix<2, 2> probe = sentinel;

			// (a) limb > 99 with valid checksum.
			{
				std::vector<uint8_t> pay(5, 0u); pay[0] = 100u;
				auto file = makeHdr(1, 1, pay); file.insert(file.end(), pay.begin(), pay.end());
				writeRaw(file);
				if (probe.loadBinary(advPath) || probe != sentinel) r2ok = false;
			}
			// (b) bSign == 2 with valid checksum.
			{
				std::vector<uint8_t> pay(5, 0u); pay[0] = 1u; pay[4] = 2u;
				auto file = makeHdr(1, 1, pay); file.insert(file.end(), pay.begin(), pay.end());
				writeRaw(file);
				if (probe.loadBinary(advPath) || probe != sentinel) r2ok = false;
			}
			// (c) -0 with valid checksum.
			{
				std::vector<uint8_t> pay(5, 0u); pay[4] = 1u;
				auto file = makeHdr(1, 1, pay); file.insert(file.end(), pay.begin(), pay.end());
				writeRaw(file);
				if (probe.loadBinary(advPath) || probe != sentinel) r2ok = false;
			}
			// (d) 3x4 -> 2x6 shape swap keeping old checksum.
			{
				UMatrix<2, 2> m34(3, 4);
				if (!m34.saveBinary(advPath)) r2ok = false;
				FILE* f = openFile(advPath, "r+b");
				if (f != nullptr)
				{
					std::vector<uint8_t> h(48, 0u);
					if (std::fread(h.data(), 1, 48, f) == 48)
					{
						putU64(h, 24, 2u); putU64(h, 32, 6u);
						std::fseek(f, 0, SEEK_SET);
						std::fwrite(h.data(), 1, 48, f);
					}
					std::fclose(f);
				}
				if (probe.loadBinary(advPath) || probe != sentinel) r2ok = false;
			}
			// (e) asymmetric zero-area (0, UINT64_MAX) is a valid empty shape: the element
			// count is 0, so it loads as a 0 x UINT64_MAX matrix without allocating.
			{
				std::vector<uint8_t> pay;
				auto file = makeHdr(0u, std::numeric_limits<uint64_t>::max(), pay);
				writeRaw(file);
				UMatrix<2, 2> zeroArea = sentinel;
				if (!zeroArea.loadBinary(advPath) || zeroArea.rows() != 0u ||
					zeroArea.cols() != static_cast<size_t>(std::numeric_limits<uint64_t>::max()))
					r2ok = false;
				probe = sentinel;
			}
			// (f) 48-byte oversized header (no OOM).
			{
				std::vector<uint8_t> pay;
				auto file = makeHdr(1000000u, 1000000u, pay);
				writeRaw(file);
				if (probe.loadBinary(advPath) || probe != sentinel) r2ok = false;
			}
		}

		// 8. Asymmetric <1,8> and <8,1> checks for castTo, fma, sqrt, roundTo, fromDouble.
		{
			const UDecimal<1, 8> a18("2.0000000000000000");
			const UDecimal<8, 1> a81 = a18.castTo<8, 1>();
			if (a81 != UDecimal<8, 1>("2.00")) r2ok = false;
			if (a18.sqrt() != UDecimal<1, 8>("1.4142135623730950")) r2ok = false;
			if (UDecimal<8, 1>("1234567890.00").sqrt() != UDecimal<8, 1>("35136.42")) r2ok = false;
			if (UDecimal<1, 8>::fma(UDecimal<1, 8>("1.5"), UDecimal<1, 8>("2.0"), UDecimal<1, 8>("0.25")) != UDecimal<1, 8>("3.25"))
				r2ok = false;
			if (UDecimal<1, 8>("1.2345678950000000").roundTo(8) != UDecimal<1, 8>("1.23456790")) r2ok = false;
			if (UDecimal<8, 1>::fromDouble(12345678901234.25) != UDecimal<8, 1>("12345678901234.25")) r2ok = false;
		}

		if (r2ok) ++checks; else ++fails;
		if (!quietHash) std::printf("  [%s] Commit C (Round 2) checks (exact fromDouble, sat contract, roundTo grid, stream, overlap, wide-K, loadBinary adv, asym)\n", r2ok ? "PASS" : "FAIL");
	}
	return fails ? 1 : 0;


}
