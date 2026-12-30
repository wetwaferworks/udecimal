// UDecimal.h
// Compact base-100 rolling fixed-point decimal with an optional exact rational
// companion (UDecimalExact) for lossless host-side arithmetic.
//
// Each uint8_t limb holds one base-100 digit pair (0..99). N limbs sit left of
// the decimal point and N limbs sit right of it, so UDecimal<2> spans
// -9999.9999..9999.9999 in uniform steps of 0.0001 with every in-range value
// represented exactly. sizeof(UDecimal<N>) == 2 * N + 1 and trivially copyable.
//
// House rules:
//   - Overflow saturates at the format maximum.
//   - Narrowing rounds half to even (RNE): multiply, divide, and parsing.
//   - There is no negative zero. Any result of zero clears the sign.
//   - Division by zero saturates (0 / 0 == 0).
//   - operator++ and operator-- step by exactly 1.000...0 with zero-crossing:
//     ++(-0.5000) == 0.5000, --(0) == -1.0000.
//   - tickUp() and tickDown() step by one smallest unit (0.0001 at N = 2),
//     with the same sign crossing and saturation.
//
// String parsing accepts a complete plain decimal with an optional sign and at
// least one digit. Both ".5" and "5." are valid. Exponents and internal
// whitespace are rejected. Explicit string constructors throw
// std::invalid_argument on invalid text or nullptr. tryParse and operator>>
// preserve the destination on failure.
//
// Opt-in backends (portable scalar C++ is the default):
//   - Single self-contained header: define UDEC_ENABLE_AVX512 (CMake:
//     -DUDEC_AVX512=ON) to enable runtime CPUID+XGETBV-gated AVX-512 inline
//     assembly (GCC/Clang, no -mavx512* needed) or __declspec(noinline)
//     _mm512_* intrinsics (MSVC x64, no global /arch:AVX512 needed), plus
//     16-wide batch ops and UDecimal<2> operator hooks. Safe on non-AVX-512
//     CPUs (automatic scalar fallback).
//   - Compile with nvcc / -DUDEC_CUDA=ON for __host__ __device__ support on
//     UDecimal<N> core arithmetic (host-only UDecimalExact and string I/O are
//     excluded during __CUDA_ARCH__ device passes).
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

#ifndef UDECIMAL_INCLUDE_UDECIMAL_H_
#define UDECIMAL_INCLUDE_UDECIMAL_H_

#include "UAlgorithm.h"
#include "UMath.h"
#include "UMemory.h"
#include "UTraits.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if !defined(__CUDA_ARCH__)
#include "UVector.h"
#include <assert.h>
#include <atomic>
#include <istream>
#include <ostream>
#include <stdexcept>
#include <string>
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_AMD64))
#  include <intrin.h>
#endif
#if (defined(UDEC_ENABLE_AVX512) || defined(UDEC_ENABLE_AVX2)) && (defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64))
#  if !defined(__CUDA_ARCH__)
#    include <immintrin.h>
#  endif
#endif
#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDA_ARCH__)
#  include <arm_neon.h>
#endif
#endif

// CUDA host/device qualifier. Plain C++ builds remain pure portable scalar.
#if defined(__CUDACC__)
#  define UDEC_HD __host__ __device__
#else
#  define UDEC_HD
#endif

// Internal opt-in AVX-512 hook forward declarations (N == 2 only, host only).
#if defined(UDEC_ENABLE_AVX512) && !defined(__CUDA_ARCH__)
namespace udec_detail {
	inline bool avx512_try_add5(const uint8_t a[5], const uint8_t b[5], uint8_t out[5]) noexcept;
	inline bool avx512_try_sub5(const uint8_t a[5], const uint8_t b[5], uint8_t out[5]) noexcept;
	inline bool avx512_try_mul5(const uint8_t a[5], const uint8_t b[5], uint8_t out[5]) noexcept;
	inline bool avx512_try_div5(const uint8_t a[5], const uint8_t b[5], uint8_t out[5]) noexcept;
}
#endif

// Threshold above which host multiply/divide use heap scratch vectors instead
// of stack arrays, preventing stack overflow on wide widths (e.g., N = 20000
// on a 1 MB Windows default thread stack). Widths <= 1024 stay stack-only and
// noexcept with zero heap allocation (and full CUDA device compatibility).
namespace udec_detail {
	inline constexpr size_t UDEC_STACK_LIMIT_TOTAL = 2048;
}

template <size_t L, size_t R = L> class UDecimal;

#ifndef __CUDA_ARCH__
// Exact rational companion. Dynamic storage lives outside the compact
// fixed-point object. Base-100 limbs are little endian.
class UDecimalExact
{
private:
	using Mag = UVector<uint8_t>;
	Mag num;
	Mag den;
	bool neg;

	struct AlreadyReducedTag {};

	template <size_t L, size_t R> friend class UDecimal;

	static void trim(Mag& a) noexcept
	{
		while (a.size() > 1 && a.back() == 0) a.pop_back();
	}
	static bool zero(const Mag& a) noexcept
	{
		return a.size() == 1 && a[0] == 0;
	}
	static int cmp(const Mag& a, const Mag& b) noexcept
	{
		if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
		for (size_t i = a.size(); i-- > 0;)
			if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
		return 0;
	}
	static Mag add(const Mag& a, const Mag& b)
	{
		const size_t n = UAlgorithm::max(a.size(), b.size());
		Mag r;
		r.reserve(n + 1);
		r.resize(n, 0);
		unsigned carry = 0;
		for (size_t i = 0; i < n; ++i)
		{
			unsigned s = carry + (i < a.size() ? a[i] : 0u)
				+ (i < b.size() ? b[i] : 0u);
			r[i] = static_cast<uint8_t>(s % 100u);
			carry = s / 100u;
		}
		if (carry) r.push_back(static_cast<uint8_t>(carry));
		return r;
	}
	// Requires a >= b; subtracts b from a in place with zero heap allocation.
	static void subInPlace(Mag& a, const Mag& b) noexcept
	{
		int borrow = 0;
		for (size_t i = 0; i < a.size(); ++i)
		{
			int d = static_cast<int>(a[i]) - borrow - (i < b.size() ? static_cast<int>(b[i]) : 0);
			borrow = d < 0 ? 1 : 0;
			a[i] = static_cast<uint8_t>(d + 100 * borrow);
		}
		trim(a);
	}
	// Requires a >= b.
	static Mag sub(const Mag& a, const Mag& b)
	{
		Mag r(a);
		subInPlace(r, b);
		return r;
	}
	// Multiplies a by b into caller-owned out buffer (zero allocation when pre-reserved).
	static void mulSmallInto(const Mag& a, unsigned b, Mag& out)
	{
		if (b == 0 || zero(a)) { out.assign(1, 0); return; }
		out.resize(a.size());
		unsigned carry = 0;
		for (size_t i = 0; i < a.size(); ++i)
		{
			unsigned v = static_cast<unsigned>(a[i]) * b + carry;
			out[i] = static_cast<uint8_t>(v % 100u);
			carry = v / 100u;
		}
		while (carry)
		{
			out.push_back(static_cast<uint8_t>(carry % 100u));
			carry /= 100u;
		}
		trim(out);
	}
	static Mag mulSmall(const Mag& a, unsigned b)
	{
		Mag r;
		r.reserve(a.size() + 5);
		mulSmallInto(a, b, r);
		return r;
	}
	static Mag mul(const Mag& a, const Mag& b)
	{
		if (zero(a) || zero(b)) return Mag(1, 0);
		if (a.size() > a.max_size() - b.size())
			throw std::length_error("UDecimalExact: magnitude overflow");
		Mag r(a.size() + b.size(), 0);
		for (size_t i = 0; i < a.size(); ++i)
		{
			unsigned carry = 0;
			for (size_t j = 0; j < b.size(); ++j)
			{
				unsigned v = r[i + j] + static_cast<unsigned>(a[i]) * static_cast<unsigned>(b[j]) + carry;
				r[i + j] = static_cast<uint8_t>(v % 100u);
				carry = v / 100u;
			}
			r[i + b.size()] = static_cast<uint8_t>(carry);
		}
		trim(r);
		return r;
	}
	// Long division reusing caller-owned q, r, and trial buffers (zero heap traffic inside loops).
	static void divmodWithScratch(const Mag& a, const Mag& b, Mag& q, Mag& r, Mag& trial)
	{
		if (zero(b)) throw std::domain_error("UDecimalExact: division by zero");
		q.assign(a.size(), 0);
		r.assign(1, 0);
		for (size_t i = a.size(); i-- > 0;)
		{
			if (!zero(r))
			{
				const size_t oldSz = r.size();
				r.resize(oldSz + 1);
				for (size_t k = oldSz; k > 0; --k) r[k] = r[k - 1];
			}
			r[0] = a[i];
			trim(r);
			if (cmp(r, b) < 0)
			{
				q[i] = 0;
				continue;
			}
			const size_t bn = b.size();
			unsigned est = 0u;
			if (bn == 1u)
			{
				const unsigned rTop = (r.size() > 1u)
				    ? (static_cast<unsigned>(r[1]) * 100u + static_cast<unsigned>(r[0]))
				    : static_cast<unsigned>(r[0]);
				est = rTop / static_cast<unsigned>(b[0]);
			}
			else
			{
				const unsigned bTop2 = static_cast<unsigned>(b[bn - 1]) * 100u
				                     + static_cast<unsigned>(b[bn - 2]);
				const unsigned rHi = (r.size() > bn) ? static_cast<unsigned>(r[bn]) : 0u;
				const unsigned rTop3 = rHi * 10000u
				                     + static_cast<unsigned>(r[bn - 1]) * 100u
				                     + static_cast<unsigned>(r[bn - 2]);
				est = rTop3 / bTop2;
			}
			if (est > 99u) est = 99u;
			mulSmallInto(b, est, trial);
			// trial == b * est here; each correction step subtracts one b instead of re-multiplying.
			while (est > 0u && cmp(trial, r) > 0)
			{
				--est;
				subInPlace(trial, b);
			}
			q[i] = static_cast<uint8_t>(est);
			if (est != 0u) subInPlace(r, trial);
		}
		trim(q);
	}
	static void divmod(const Mag& a, const Mag& b, Mag& q, Mag& r)
	{
		if (zero(b)) throw std::domain_error("UDecimalExact: division by zero");
		Mag trial;
		q.reserve(a.size());
		r.reserve(b.size() + 2);
		trial.reserve(b.size() + 5);
		divmodWithScratch(a, b, q, r, trial);
	}
	static Mag quotient(const Mag& a, const Mag& b)
	{
		Mag q, r;
		divmod(a, b, q, r);
		return q;
	}
	static Mag gcd(Mag a, Mag b)
	{
		trim(a);
		trim(b);
		const size_t maxSz = UAlgorithm::max(a.size(), b.size());
		a.reserve(maxSz + 2);
		b.reserve(maxSz + 2);
		Mag q, r, trial;
		q.reserve(maxSz);
		r.reserve(maxSz + 2);
		trial.reserve(maxSz + 5);
		while (!zero(b))
		{
			divmodWithScratch(a, b, q, r, trial);
			a.swap(b);
			b.swap(r);
		}
		return a;
	}
	static Mag power100(size_t n)
	{
		Mag r(n + 1, 0);
		r[n] = 1;
		return r;
	}
	static void appendMag(std::string& s, const Mag& a)
	{
		const unsigned top = static_cast<unsigned>(a.back());
		if (top >= 10u) s.push_back(static_cast<char>('0' + top / 10u));
		s.push_back(static_cast<char>('0' + top % 10u));
		for (size_t i = a.size() - 1; i-- > 0;)
		{
			unsigned v = a[i];
			s.push_back(static_cast<char>('0' + v / 10u));
			s.push_back(static_cast<char>('0' + v % 10u));
		}
	}
	static std::string magToString(const Mag& a)
	{
		std::string s;
		s.reserve(a.size() * 2 + 1);
		appendMag(s, a);
		return s;
	}
	// Fast path for results already known to be coprime and canonical (e.g. reciprocal).
	UDecimalExact(Mag n, Mag d, bool s, AlreadyReducedTag)
		: num(u_move(n)), den(u_move(d)), neg(s)
	{
		trim(num);
		trim(den);
		if (zero(num)) { den.assign(1, 1); neg = false; }
	}
	UDecimalExact(Mag n, Mag d, bool s)
		: num(u_move(n)), den(u_move(d)), neg(s)
	{
		trim(num);
		trim(den);
		if (zero(den)) throw std::domain_error("UDecimalExact: zero denominator");
		if (zero(num)) { den.assign(1, 1); neg = false; return; }
		Mag g = gcd(num, den);
		if (g.size() > 1 || g[0] != 1)
		{
			num = quotient(num, g);
			den = quotient(den, g);
		}
	}

public:
	UDecimalExact() : num(1, 0), den(1, 1), neg(false) {}

	bool isZero() const noexcept { return zero(num); }
	bool getSign() const noexcept { return neg; }

	// Linear-time plain decimal parser writing directly into base-100 limbs
	// (avoids the O(L^2) per-digit mulSmall allocation loop).
	static UDecimalExact fromDecimal(const std::string& s)
	{
		size_t i = 0;
		bool negative = !s.empty() && s[0] == '-';
		if (negative || (!s.empty() && s[0] == '+')) ++i;

		const size_t intStart = i;
		while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
		const size_t intEnd = i;

		size_t fracStart = i, fracEnd = i;
		if (i < s.size() && s[i] == '.')
		{
			++i;
			fracStart = i;
			while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
			fracEnd = i;
		}
		if (i != s.size() || (intStart == intEnd && fracStart == fracEnd))
			throw std::invalid_argument("UDecimalExact: invalid decimal");

		size_t i0 = intStart;
		while (i0 < intEnd && s[i0] == '0') ++i0;
		size_t f1 = fracEnd;
		while (f1 > fracStart && s[f1 - 1] == '0') --f1;

		const size_t intLen = intEnd - i0;
		const size_t fracLen = f1 - fracStart;
		if (intLen == 0 && fracLen == 0) return UDecimalExact();

		const size_t fracPairs = (fracLen + 1) / 2;
		const bool padFrac = (fracLen & 1) != 0;
		const size_t totalDigits = intLen + fracLen + (padFrac ? 1 : 0);
		const size_t numLimbs = (totalDigits + 1) / 2;
		Mag n;
		n.reserve(numLimbs);

		auto digitAt = [&](size_t idxFromRight) -> unsigned {
			if (padFrac)
			{
				if (idxFromRight == 0) return 0u;
				--idxFromRight;
			}
			if (idxFromRight < fracLen)
				return static_cast<unsigned>(s[f1 - 1 - idxFromRight] - '0');
			size_t ip = idxFromRight - fracLen;
			return static_cast<unsigned>(s[intEnd - 1 - ip] - '0');
		};

		for (size_t pos = 0; pos < totalDigits; pos += 2)
		{
			unsigned lo = digitAt(pos);
			unsigned hi = (pos + 1 < totalDigits) ? digitAt(pos + 1) : 0u;
			n.push_back(static_cast<uint8_t>(hi * 10u + lo));
		}
		trim(n);

		// den = 100^fracPairs = 2^(2*fracPairs) * 5^(2*fracPairs): reduce strictly by 2 and 5.
		size_t k2 = 2 * fracPairs;
		size_t k5 = 2 * fracPairs;
		while (k2 > 0 && !n.empty() && (n[0] & 1u) == 0u)
		{
			uint32_t carry = 0;
			for (size_t idx = n.size(); idx-- > 0;)
			{
				const uint32_t cur = carry * 100u + n[idx];
				n[idx] = static_cast<uint8_t>(cur / 2u);
				carry = cur % 2u;
			}
			trim(n);
			--k2;
		}
		while (k5 > 0 && !n.empty() && (n[0] % 5u) == 0u)
		{
			uint32_t carry = 0;
			for (size_t idx = n.size(); idx-- > 0;)
			{
				const uint32_t cur = carry * 100u + n[idx];
				n[idx] = static_cast<uint8_t>(cur / 5u);
				carry = cur % 5u;
			}
			trim(n);
			--k5;
		}
		const size_t p10 = (k2 < k5) ? k2 : k5;
		const size_t p100 = p10 / 2;
		Mag d = power100(p100);
		if (p10 & 1u) d = mulSmall(d, 10u);
		for (size_t r2 = k2 - p10; r2 > 0; --r2) d = mulSmall(d, 2u);
		for (size_t r5 = k5 - p10; r5 > 0; --r5) d = mulSmall(d, 5u);
		return UDecimalExact(u_move(n), u_move(d), negative, AlreadyReducedTag{});
	}

	std::string toString() const
	{
		const bool hasDen = (den.size() > 1 || den[0] != 1);
		std::string s;
		s.reserve((num.size() + (hasDen ? den.size() : 0)) * 2 + 4);
		if (neg) s.push_back('-');
		appendMag(s, num);
		if (hasDen)
		{
			s.push_back('/');
			appendMag(s, den);
		}
		return s;
	}
	UDecimalExact operator-() const
	{
		UDecimalExact r(*this);
		if (!r.isZero()) r.neg = !r.neg;
		return r;
	}
	UDecimalExact operator+(const UDecimalExact& b) const
	{
		Mag g = gcd(den, b.den);
		Mag x = quotient(den, g), y = quotient(b.den, g);
		Mag a1 = mul(num, y), b1 = mul(b.num, x), d = mul(den, y);
		if (neg == b.neg) return UDecimalExact(add(a1, b1), d, neg);
		if (cmp(a1, b1) >= 0) return UDecimalExact(sub(a1, b1), d, neg);
		return UDecimalExact(sub(b1, a1), d, b.neg);
	}
	UDecimalExact operator-(const UDecimalExact& b) const { return *this + (-b); }
	UDecimalExact operator*(const UDecimalExact& b) const
	{
		if (isZero() || b.isZero()) return UDecimalExact();
		Mag g1 = gcd(num, b.den), g2 = gcd(b.num, den);
		return UDecimalExact(
			mul(quotient(num, g1), quotient(b.num, g2)),
			mul(quotient(den, g2), quotient(b.den, g1)),
			neg != b.neg,
			AlreadyReducedTag{});
	}
	UDecimalExact operator/(const UDecimalExact& b) const
	{
		if (b.isZero()) throw std::domain_error("UDecimalExact: division by zero");
		if (isZero()) return UDecimalExact();
		// b is already reduced, so inverting (b.den / b.num) needs no extra gcd.
		return *this * UDecimalExact(b.den, b.num, b.neg, AlreadyReducedTag{});
	}
	UDecimalExact& operator+=(const UDecimalExact& b) { *this = *this + b; return *this; }
	UDecimalExact& operator-=(const UDecimalExact& b) { *this = *this - b; return *this; }
	UDecimalExact& operator*=(const UDecimalExact& b) { *this = *this * b; return *this; }
	UDecimalExact& operator/=(const UDecimalExact& b) { *this = *this / b; return *this; }
	bool operator==(const UDecimalExact& b) const noexcept { return neg == b.neg && num == b.num && den == b.den; }
	bool operator!=(const UDecimalExact& b) const noexcept { return !(*this == b); }
	bool operator<(const UDecimalExact& b) const
	{
		if (neg != b.neg) return neg;
		int c = cmp(mul(num, b.den), mul(b.num, den));
		return neg ? c > 0 : c < 0;
	}
	bool operator>(const UDecimalExact& b) const { return b < *this; }
	bool operator<=(const UDecimalExact& b) const { return !(b < *this); }
	bool operator>=(const UDecimalExact& b) const { return !(*this < b); }
	friend std::ostream& operator<<(std::ostream& os, const UDecimalExact& v) { return os << v.toString(); }
};
#endif // __CUDA_ARCH__

struct UDecimalQuantizationStatus
{
	bool rounded{false};   // fractional off-grid remainder discarded by RNE (on fromDouble's integer saturation exits the meaning is mode-selected: see UDecRoundedMode)
	bool saturated{false}; // exact magnitude exceeded the fixed-width range
	bool underflow{false}; // nonzero exact result narrowed to zero
	bool invalid{false};   // non-numeric input (e.g., NaN) converted to canonical zero
	[[nodiscard]] constexpr bool exact() const noexcept { return !invalid && !rounded && !saturated && !underflow; }
};

// ---------- Runtime rounded-flag contract for fromDouble integer saturation ----------
// JD ruling, 2026-12-29: the meaning of UDecimalQuantizationStatus::rounded
// on fromDouble's two finite integer-path saturation exits is selectable at
// runtime, so both contracts the two lineages carried are kept.
//
// Precise contract: the mode affects exactly two exits of fromDouble, the
// finite integer-path (e >= 0) saturation exits, reached when an exact
// integer input's magnitude exceeds the format. No other exit consults it.
//   OffGridRemainder (default): rounded means a fractional off-grid
//     remainder was discarded (the quantizeExact definition; origin's
//     contract, pinned by origin's Round 4 regression test). An exact
//     integer that saturates is on-grid, so rounded stays false there.
//   IntegerSaturationSetsRounded: those two integer exits also set
//     rounded (the bench accuracy battery's oracle contract).
// Every other exit behaves identically under both modes. In particular,
// a non-integer input that saturates through the fractional path because
// its integer part alone exceeds the format (100.5 at <1,1> stores 99.99)
// sets rounded only when a fractional off-grid remainder was discarded:
// 100.5 is on-grid at the 0.01 quantum, so rounded stays false under BOTH
// modes even though the stored value differs from the input. The +Inf/-Inf
// exit likewise sets saturated only, under both modes. The mode therefore
// does NOT promise that rounded reports every case where the stored value
// differs from the input; it selects the integer exits' reporting only.
// The mode affects status reporting only: it never changes arithmetic or
// any returned value. Device (__CUDA_ARCH__) passes always use the default
// contract.
//
// GZ-U01 (Gizmo, 2026-12-30): the second mode shipped at 958abcf under the
// name StoredValueDiffers, which promised the universal stored-differs
// contract above and misled callers (100.5 at <1,1> is the counterexample).
// Renamed to state the mechanism; the old enumerator remains below as a
// deprecated alias with the same value.
enum class UDecRoundedMode : int
{
	OffGridRemainder = 0,
	IntegerSaturationSetsRounded = 1,
	// Deprecated alias for IntegerSaturationSetsRounded (its name at
	// 958abcf, renamed under GZ-U01). Same value, same behavior. The
	// deprecation is spelled per compiler because GCC does not accept
	// the standard [[deprecated]] attribute on an enumerator.
#if defined(_MSC_VER) && !defined(__clang__)
	[[deprecated("renamed: use UDecRoundedMode::IntegerSaturationSetsRounded")]]
	StoredValueDiffers = IntegerSaturationSetsRounded
#elif defined(__GNUC__) || defined(__clang__)
	StoredValueDiffers __attribute__((deprecated("renamed: use UDecRoundedMode::IntegerSaturationSetsRounded"))) = IntegerSaturationSetsRounded
#else
	StoredValueDiffers = IntegerSaturationSetsRounded
#endif
};

namespace udec_detail {

// Host-only runtime state for UDecRoundedMode, mirroring the backend
// selection state (packed_backend_state): a function-local static
// std::atomic, relaxed ordering, no allocation, no locks.
#if !defined(__CUDA_ARCH__)
inline std::atomic<int>& rounded_mode_state() noexcept
{
	static std::atomic<int> st(static_cast<int>(UDecRoundedMode::OffGridRemainder));
	return st;
}
#endif

// True when fromDouble's integer saturation exits must also set rounded.
UDEC_HD inline bool rounded_on_integer_saturation() noexcept
{
#if defined(__CUDA_ARCH__)
	return false;
#else
	return rounded_mode_state().load(std::memory_order_relaxed) ==
		static_cast<int>(UDecRoundedMode::IntegerSaturationSetsRounded);
#endif
}

// ---------- Shared Portable Bit Primitives (CUDA PTX / MSVC / GCC / Clang) ----------

UDEC_HD inline int bit_clz32(uint32_t x) noexcept
{
	if (x == 0u) return 32;
#if defined(__CUDA_ARCH__)
	int res = 0;
	asm("clz.b32 %0, %1;" : "=r"(res) : "r"(x));
	return res;
#elif defined(_MSC_VER) && !defined(__clang__)
	unsigned long idx = 0;
	_BitScanReverse(&idx, static_cast<unsigned long>(x));
	return 31 - static_cast<int>(idx);
#elif defined(__GNUC__) || defined(__clang__)
	return __builtin_clz(x);
#else
	int n = 0;
	if ((x & 0xFFFF0000u) == 0u) { n += 16; x <<= 16; }
	if ((x & 0xFF000000u) == 0u) { n += 8;  x <<= 8;  }
	if ((x & 0xF0000000u) == 0u) { n += 4;  x <<= 4;  }
	if ((x & 0xC0000000u) == 0u) { n += 2;  x <<= 2;  }
	if ((x & 0x80000000u) == 0u) { n += 1; }
	return n;
#endif
}

UDEC_HD inline uint64_t bit_extract64(uint64_t x, uint32_t start, uint32_t len) noexcept
{
#if defined(__CUDA_ARCH__)
	uint64_t out = 0;
	asm("bfe.u64 %0, %1, %2, %3;" : "=l"(out) : "l"(x), "r"(start), "r"(len));
	return out;
#else
	if (start >= 64u || len == 0u) return 0u;
	if (len >= 64u) return x >> start;
	return (x >> start) & ((uint64_t{1} << len) - uint64_t{1});
#endif
}

// Stack-only big unsigned integer (zero heap, CUDA-safe, zero __uint128_t).
template <size_t WORDS = 48>
struct BigUInt {
	uint32_t w[WORDS];
	size_t len{0};

	UDEC_HD void zero() noexcept { len = 0; }
	UDEC_HD bool isZero() const noexcept { return len == 0; }

	UDEC_HD void normalize() noexcept
	{
		while (len > 0 && w[len - 1] == 0u) --len;
	}

	UDEC_HD void setU64(uint64_t v) noexcept
	{
		if (v == 0u) { len = 0; return; }
		w[0] = static_cast<uint32_t>(v & 0xFFFFFFFFu);
		const uint32_t hi = static_cast<uint32_t>(v >> 32);
		if (hi != 0u) { w[1] = hi; len = 2; }
		else { len = 1; }
	}

	UDEC_HD int bitLength() const noexcept
	{
		if (len == 0) return 0;
		return static_cast<int>((len - 1u) * 32u) + (32 - bit_clz32(w[len - 1]));
	}

	UDEC_HD bool mulSmall(uint32_t m) noexcept
	{
		if (len == 0 || m == 1u) return true;
		if (m == 0u) { len = 0; return true; }
		uint64_t carry = 0;
		for (size_t i = 0; i < len; ++i)
		{
			const uint64_t prod = static_cast<uint64_t>(w[i]) * m + carry;
			w[i] = static_cast<uint32_t>(prod & 0xFFFFFFFFu);
			carry = prod >> 32;
		}
		if (carry != 0u)
		{
			if (len >= WORDS) return false;
			w[len++] = static_cast<uint32_t>(carry);
		}
		return true;
	}

	UDEC_HD bool addSmall(uint32_t a) noexcept
	{
		if (a == 0u) return true;
		if (len == 0) { w[0] = a; len = 1; return true; }
		uint64_t carry = a;
		for (size_t i = 0; i < len && carry != 0u; ++i)
		{
			const uint64_t s = static_cast<uint64_t>(w[i]) + carry;
			w[i] = static_cast<uint32_t>(s & 0xFFFFFFFFu);
			carry = s >> 32;
		}
		if (carry != 0u)
		{
			if (len >= WORDS) return false;
			w[len++] = static_cast<uint32_t>(carry);
		}
		return true;
	}

	UDEC_HD uint32_t divSmall(uint32_t d) noexcept
	{
		uint64_t rem = 0;
		for (size_t i = len; i-- > 0;)
		{
			const uint64_t cur = (rem << 32) | w[i];
			w[i] = static_cast<uint32_t>(cur / d);
			rem = cur % d;
		}
		normalize();
		return static_cast<uint32_t>(rem);
	}

	UDEC_HD bool mulPow5(size_t exp5) noexcept
	{
		while (exp5 >= 13u)
		{
			if (!mulSmall(1220703125u)) return false;
			exp5 -= 13u;
		}
		static constexpr uint32_t kPow5[13] = {
			1u, 5u, 25u, 125u, 625u, 3125u, 15625u, 78125u,
			390625u, 1953125u, 9765625u, 48828125u, 244140625u
		};
		if (exp5 > 0u) return mulSmall(kPow5[exp5]);
		return true;
	}

	UDEC_HD bool shl(int bits) noexcept
	{
		if (len == 0 || bits <= 0) return true;
		const size_t wordShift = static_cast<size_t>(bits / 32);
		const int bitShift = bits % 32;
		if (wordShift >= WORDS) return false;
		if (bitShift == 0)
		{
			if (len + wordShift > WORDS) return false;
			for (size_t i = len; i-- > 0;) w[i + wordShift] = w[i];
			for (size_t i = 0; i < wordShift; ++i) w[i] = 0u;
			len += wordShift;
			return true;
		}
		const uint32_t topCarry = w[len - 1] >> (32 - bitShift);
		const size_t finalLen = len + wordShift + (topCarry != 0u ? 1u : 0u);
		if (finalLen > WORDS) return false;
		if (topCarry != 0u) w[len + wordShift] = topCarry;
		for (size_t i = len; i-- > 0;)
		{
			const uint32_t lo = (i > 0) ? (w[i - 1] >> (32 - bitShift)) : 0u;
			w[i + wordShift] = (w[i] << bitShift) | lo;
		}
		for (size_t i = 0; i < wordShift; ++i) w[i] = 0u;
		len = finalLen;
		normalize();
		return true;
	}

	UDEC_HD void shrRNE(int bits) noexcept
	{
		if (len == 0 || bits <= 0) return;
		const int bl = bitLength();
		if (bits > bl) { len = 0; return; }

		const int gBit = bits - 1;
		const size_t gWord = static_cast<size_t>(gBit / 32);
		const int gOff = gBit % 32;
		const bool guard = (gWord < len) && (((w[gWord] >> gOff) & 1u) != 0u);
		bool sticky = false;
		if (gWord < len && gOff > 0)
		{
			const uint32_t mask = (uint32_t{1} << gOff) - 1u;
			if ((w[gWord] & mask) != 0u) sticky = true;
		}
		for (size_t i = 0; !sticky && i < gWord && i < len; ++i)
		{
			if (w[i] != 0u) sticky = true;
		}

		const size_t wordShift = static_cast<size_t>(bits / 32);
		const int bitShift = bits % 32;
		if (wordShift >= len)
		{
			len = 0;
		}
		else if (bitShift == 0)
		{
			const size_t newLen = len - wordShift;
			for (size_t i = 0; i < newLen; ++i) w[i] = w[i + wordShift];
			len = newLen;
		}
		else
		{
			const size_t newLen = len - wordShift;
			for (size_t i = 0; i < newLen; ++i)
			{
				const uint32_t hi = (i + wordShift + 1u < len) ? (w[i + wordShift + 1u] << (32 - bitShift)) : 0u;
				w[i] = (w[i + wordShift] >> bitShift) | hi;
			}
			len = newLen;
		}
		normalize();

		const bool lsbOdd = (len > 0) && ((w[0] & 1u) != 0u);
		if (guard && (sticky || lsbOdd))
		{
			// The (void) is safe, not a swallowed failure: addSmall can
			// only fail when a carry runs past the fixed capacity, and
			// after a right shift by at least one bit the top word always
			// has a clear high bit (bit-shift branch) or the length has
			// shrunk (word-shift branch), so the +1 carry chain always
			// terminates inside the array. An emptied value takes
			// addSmall's construct-from-empty path, which cannot fail.
			(void)addSmall(1u);
		}
	}

	UDEC_HD static int cmp(const BigUInt& a, const BigUInt& b) noexcept
	{
		if (a.len != b.len) return (a.len < b.len) ? -1 : 1;
		for (size_t i = a.len; i-- > 0;)
		{
			if (a.w[i] != b.w[i]) return (a.w[i] < b.w[i]) ? -1 : 1;
		}
		return 0;
	}

	UDEC_HD void subInPlace(const BigUInt& o) noexcept
	{
		uint64_t borrow = 0;
		for (size_t i = 0; i < len; ++i)
		{
			const uint64_t av = w[i];
			const uint64_t bv = (i < o.len) ? o.w[i] : 0u;
			const uint64_t sub = bv + borrow;
			if (av >= sub)
			{
				w[i] = static_cast<uint32_t>(av - sub);
				borrow = 0;
			}
			else
			{
				w[i] = static_cast<uint32_t>((uint64_t{1} << 32) + av - sub);
				borrow = 1;
			}
		}
		normalize();
	}
};

// Exact base-100 limbs -> IEEE-754 binary64/binary32 bit pattern (zero float casts,
// 0 ULP, 100% fesetround-independent, CUDA-safe). Supports ALL <L, R>:
//   - L + R <= 64 uses compact BigUInt<48> on stack
//   - L + R > 64 extracts the exact active decimal window + sticky bit into BigUInt<128>
template <int E_MIN, int E_MAX, int FRAC_BITS, int EXP_BIAS, size_t WORDS, size_t L, size_t R>
UDEC_HD inline uint64_t limbs_to_ieee_bits_core(
	bool sign, const uint8_t* left, const uint8_t* right) noexcept
{
	constexpr int EXP_BITS = (FRAC_BITS == 52) ? 11 : 8;
	constexpr uint64_t EXP_ALL_ONES = (uint64_t{1} << EXP_BITS) - 1u;
	const uint64_t signBit = sign ? (uint64_t{1} << (EXP_BITS + FRAC_BITS)) : 0u;

	// Find active non-zero limb bounds.
	size_t firstLeft = L;
	for (size_t i = 0; i < L; ++i)
	{
		if (left[i] != 0u) { firstLeft = i; break; }
	}
	size_t firstRight = R;
	size_t lastRight = 0;
	bool hasRight = false;
	for (size_t i = 0; i < R; ++i)
	{
		if (right[i] != 0u)
		{
			if (!hasRight) firstRight = i;
			lastRight = i;
			hasRight = true;
		}
	}
	if (firstLeft == L && !hasRight) return 0u;

	const size_t activeLeft = L - firstLeft;
	// Fast overflow/underflow bounds (binary64: 10^310 > DBL_MAX, 10^-328 < 0.5*DBL_TRUE_MIN;
	// binary32: 10^40 > FLT_MAX, 10^-48 < 0.5*FLT_TRUE_MIN).
	constexpr size_t kMaxActiveLeft = (FRAC_BITS == 52) ? 156u : 21u;
	constexpr size_t kMaxFirstRight = (FRAC_BITS == 52) ? 164u : 24u;
	if (activeLeft >= kMaxActiveLeft) return signBit | (EXP_ALL_ONES << FRAC_BITS);
	if (activeLeft == 0u && firstRight >= kMaxFirstRight) return signBit;

	// Exact midpoint termination bound:
	//   - When value >= 1 (activeLeft > 0), smallest midpoint is 2^-(FRAC_BITS+1),
	//     which terminates in <= FRAC_BITS+1 decimal digits (<= 27 or 12 base-100 limbs).
	//   - When value < 1 (activeLeft == 0), smallest midpoint is 2^(E_MIN - FRAC_BITS - 1),
	//     which terminates in <= -(E_MIN - FRAC_BITS - 1) decimal digits (<= 538 or 76 limbs).
	// Any non-zero fractional limbs beyond that exact bound cannot cross a midpoint and
	// condense losslessly into a single sticky bit.
	constexpr size_t kMaxRightGe1 = (FRAC_BITS == 52) ? 28u : 13u;
	constexpr size_t kMaxRightLt1 = (FRAC_BITS == 52) ? 539u : 76u;
	const size_t activeRight = hasRight ? (lastRight + 1u) : 0u;
	const size_t capRight = (activeLeft > 0u) ? kMaxRightGe1 : kMaxRightLt1;
	const size_t effR = (activeRight > capRight) ? capRight : activeRight;
	bool sticky = false;
	if (activeRight > effR)
	{
		for (size_t i = effR; i < activeRight; ++i)
		{
			if (right[i] != 0u) { sticky = true; break; }
		}
	}

	// Capacity invariant: activeLeft <= (FRAC_BITS==52 ? 156 : 21) and effR <= capRight
	// (<= 539 for double, <= 76 for float), so num < 100^(activeLeft + effR) < 2^3584
	// and den = 5^(2*effR) < 2^2504, both strictly within BigUInt<WORDS> (WORDS*32 bits).
	static_assert(WORDS * 32u >= ((L + R <= 64u) ? ((L + R) * 7u + 64u) : (FRAC_BITS == 52 ? 3600u : 560u)),
	              "BigUInt<WORDS> capacity too small for exact binary float conversion");
	auto assertOk = [](bool ok) noexcept {
#if !defined(__CUDA_ARCH__)
		assert(ok);
#endif
		(void)ok;
	};
	BigUInt<WORDS> num;
	num.zero();
	{
		// Case 4 qualification candidate: four-limb block accumulation.
		// The concatenated limb sequence (left[firstLeft..L) followed by
		// right[0..effR)) is consumed in blocks of up to four limbs: each
		// block folds its limbs into one exact integer < 100^4 and advances
		// num with a single mulSmall(100^k) + addSmall(block) pair. This is
		// the identical integer the limb-by-limb accumulation computes;
		// only the grouping of the accumulation arithmetic changes. The
		// numerical representation, midpoint handling, and final rounding
		// below are untouched.
		const size_t leftCount = L - firstLeft;
		const size_t total = leftCount + effR;
		auto limbAt = [&](size_t p) noexcept -> uint32_t {
			return (p < leftCount) ? static_cast<uint32_t>(left[firstLeft + p])
			                       : static_cast<uint32_t>(right[p - leftCount]);
		};
		size_t pos = 0;
		while (pos < total)
		{
			const size_t chunk = ((total - pos) >= 4u) ? 4u : (total - pos);
			uint32_t block = 0;
			uint32_t mult = 1u;
			for (size_t k = 0; k < chunk; ++k)
			{
				block = block * 100u + limbAt(pos + k);
				mult *= 100u;
			}
			assertOk(num.mulSmall(mult));
			assertOk(num.addSmall(block));
			pos += chunk;
		}
	}
	if (num.isZero()) return signBit;

	BigUInt<WORDS> den;
	den.setU64(1u);
	assertOk(den.mulPow5(2u * effR));

	BigUInt<WORDS> tmp;
	int e = num.bitLength() - den.bitLength() - 2 * static_cast<int>(effR);
	auto cmpScaled = [&](int candE) noexcept -> int {
		const int s = candE + 2 * static_cast<int>(effR);
		if (s >= 0)
		{
			tmp = den;
			if (!tmp.shl(s)) return -1;
			return BigUInt<WORDS>::cmp(num, tmp);
		}
		tmp = num;
		if (!tmp.shl(-s)) return 1;
		return BigUInt<WORDS>::cmp(tmp, den);
	};

	while (cmpScaled(e) < 0) --e;
	while (cmpScaled(e + 1) >= 0) ++e;

	if (e > E_MAX) return signBit | (EXP_ALL_ONES << FRAC_BITS);
	if (e < E_MIN - FRAC_BITS - 1) return signBit;

	const bool isSub = (e < E_MIN);
	const int pBits = isSub ? (FRAC_BITS + 1 + (e - E_MIN)) : (FRAC_BITS + 1);
	const int baseE = isSub ? E_MIN : e;
	const int shift = FRAC_BITS - baseE - 2 * static_cast<int>(effR);

	// Reuse num/den in place as rem/div to keep stack frames minimal.
	if (shift >= 0)
	{
		if (!num.shl(shift)) return signBit | (EXP_ALL_ONES << FRAC_BITS);
	}
	else
	{
		if (!den.shl(-shift)) return signBit;
	}

	uint64_t q = 0;
	const int topBit = (pBits > 0) ? (pBits - 1) : 0;
	for (int bit = topBit; bit >= 0; --bit)
	{
		tmp = den;
		if (bit > 0)
		{
			if (!tmp.shl(bit)) continue;
		}
		if (BigUInt<WORDS>::cmp(num, tmp) >= 0)
		{
			num.subInPlace(tmp);
			q |= (uint64_t{1} << bit);
		}
	}

	(void)num.shl(1);
	const int rcmp = BigUInt<WORDS>::cmp(num, den);
	if (rcmp > 0 || (rcmp == 0 && (sticky || (q & 1u) != 0u))) ++q;

	if (isSub)
	{
		if (q >= (uint64_t{1} << FRAC_BITS)) return signBit | (uint64_t{1} << FRAC_BITS);
		return signBit | q;
	}
	if (q >= (uint64_t{1} << (FRAC_BITS + 1)))
	{
		q >>= 1;
		++e;
		if (e > E_MAX) return signBit | (EXP_ALL_ONES << FRAC_BITS);
	}
	const uint64_t expField = static_cast<uint64_t>(e + EXP_BIAS);
	const uint64_t fracField = q & ((uint64_t{1} << FRAC_BITS) - 1u);
	return signBit | (expField << FRAC_BITS) | fracField;
}

template <size_t L, size_t R>
UDEC_HD inline uint64_t limbs_to_fp64_bits_exact(
	bool sign, const uint8_t* left, const uint8_t* right) noexcept
{
	if constexpr (L + R <= 64)
		return limbs_to_ieee_bits_core<-1022, 1023, 52, 1023, 48, L, R>(sign, left, right);
	else
		return limbs_to_ieee_bits_core<-1022, 1023, 52, 1023, 128, L, R>(sign, left, right);
}

template <size_t L, size_t R>
UDEC_HD inline uint32_t limbs_to_fp32_bits_exact(
	bool sign, const uint8_t* left, const uint8_t* right) noexcept
{
	if constexpr (L + R <= 64)
		return static_cast<uint32_t>(
		    limbs_to_ieee_bits_core<-126, 127, 23, 127, 48, L, R>(sign, left, right));
	else
		return static_cast<uint32_t>(
		    limbs_to_ieee_bits_core<-126, 127, 23, 127, 64, L, R>(sign, left, right));
}

} // namespace udec_detail

// Runtime control for the rounded-flag contract (see UDecRoundedMode for
// the precise contract: exactly which fromDouble exits the mode affects).
// Mirrors udec_set_backend / udec_get_backend: a relaxed atomic store/load
// on a function-local static; safe to call from any thread, and a change
// takes effect for subsequent fromDouble calls. The default is
// OffGridRemainder, so default behavior is exactly the pre-ruling behavior.
// The mode affects status reporting only; it never changes arithmetic or
// any returned value.
inline void udec_set_rounded_mode(UDecRoundedMode m) noexcept
{
#if !defined(__CUDA_ARCH__)
	udec_detail::rounded_mode_state().store(static_cast<int>(m), std::memory_order_relaxed);
#else
	(void)m;
#endif
}
inline UDecRoundedMode udec_get_rounded_mode() noexcept
{
#if defined(__CUDA_ARCH__)
	return UDecRoundedMode::OffGridRemainder;
#else
	return static_cast<UDecRoundedMode>(
		udec_detail::rounded_mode_state().load(std::memory_order_relaxed));
#endif
}

namespace udec_detail {

	template <size_t L, size_t R>
	struct Avx512OpHook
	{
		static bool tryAdd(const uint8_t*, const uint8_t*, uint8_t*) noexcept { return false; }
		static bool trySub(const uint8_t*, const uint8_t*, uint8_t*) noexcept { return false; }
		static bool tryMul(const uint8_t*, const uint8_t*, uint8_t*) noexcept { return false; }
		static bool tryDiv(const uint8_t*, const uint8_t*, uint8_t*) noexcept { return false; }
	};
#if defined(UDEC_ENABLE_AVX512) && !defined(__CUDA_ARCH__)
	template <>
	struct Avx512OpHook<2, 2>
	{
		static bool tryAdd(const uint8_t* a, const uint8_t* b, uint8_t* r) noexcept { return avx512_try_add5(a, b, r); }
		static bool trySub(const uint8_t* a, const uint8_t* b, uint8_t* r) noexcept { return avx512_try_sub5(a, b, r); }
		static bool tryMul(const uint8_t* a, const uint8_t* b, uint8_t* r) noexcept { return avx512_try_mul5(a, b, r); }
		static bool tryDiv(const uint8_t* a, const uint8_t* b, uint8_t* r) noexcept { return avx512_try_div5(a, b, r); }
	};
#endif
}

template <size_t L, size_t R>
class UDecimal
{
	static_assert(L >= 1 && R >= 1, "UDecimal needs at least one limb on each side");
	// mulCore accumulates up to (L + R) products of base-100 limbs in uint32_t:
	// peak entry <= 200000 * 99 * 99 = 1,960,200,000 < UINT32_MAX (4,294,967,295), >2x headroom.
	static_assert(L <= 200000 && R <= 200000 - L, "UDecimal total width exceeds accumulator bounds");

	template <size_t, size_t>
	friend class UDecimal;

public:
	static constexpr size_t LEFT_LIMBS = L;
	static constexpr size_t RIGHT_LIMBS = R;
	static constexpr size_t TOTAL_LIMBS = L + R;

private:
	uint8_t left[L]{};   // integer pairs, left[0] is most significant
	uint8_t right[R]{};  // fraction pairs, right[0] is first past the point
	bool bSign{false};

	static constexpr int PAIRS = static_cast<int>(TOTAL_LIMBS);
	static constexpr int FRAC = static_cast<int>(R);
	static constexpr bool USE_STACK_SCRATCH = (TOTAL_LIMBS <= udec_detail::UDEC_STACK_LIMIT_TOTAL);

	UDEC_HD constexpr uint8_t pairAt(int pos) const noexcept
	{
		return (pos < FRAC)
			? right[R - 1 - static_cast<size_t>(pos)]
			: left[TOTAL_LIMBS - 1 - static_cast<size_t>(pos)];
	}
	UDEC_HD void setPairAt(int pos, uint8_t v) noexcept
	{
		if (pos < FRAC) right[R - 1 - static_cast<size_t>(pos)] = v;
		else left[TOTAL_LIMBS - 1 - static_cast<size_t>(pos)] = v;
	}

	UDEC_HD void setZero() noexcept
	{
		for (size_t i = 0; i < L; ++i) left[i] = 0;
		for (size_t i = 0; i < R; ++i) right[i] = 0;
		bSign = false;
	}
	UDEC_HD void setMaxMag() noexcept
	{
		for (size_t i = 0; i < L; ++i) left[i] = 99;
		for (size_t i = 0; i < R; ++i) right[i] = 99;
	}
	UDEC_HD bool isZeroMag() const noexcept
	{
		for (int i = 0; i < PAIRS; ++i)
			if (pairAt(i) != 0) return false;
		return true;
	}
	UDEC_HD int cmpMag(const UDecimal& o) const noexcept
	{
		for (int pos = PAIRS - 1; pos >= 0; --pos)
		{
			uint8_t a = pairAt(pos);
			uint8_t b = o.pairAt(pos);
			if (a != b) return a < b ? -1 : 1;
		}
		return 0;
	}
	UDEC_HD bool incrementMag() noexcept
	{
		for (int pos = 0; pos < PAIRS; ++pos)
		{
			int s = static_cast<int>(pairAt(pos)) + 1;
			if (s >= 100) setPairAt(pos, 0);
			else { setPairAt(pos, static_cast<uint8_t>(s)); return false; }
		}
		return true;
	}
	UDEC_HD static bool addMag(const UDecimal& a, const UDecimal& b, UDecimal& out) noexcept
	{
		int carry = 0;
		for (int pos = 0; pos < PAIRS; ++pos)
		{
			int s = static_cast<int>(a.pairAt(pos)) + static_cast<int>(b.pairAt(pos)) + carry;
			if (s >= 100) { s -= 100; carry = 1; }
			else carry = 0;
			out.setPairAt(pos, static_cast<uint8_t>(s));
		}
		return carry != 0;
	}
	UDEC_HD static void subMag(const UDecimal& a, const UDecimal& b, UDecimal& out) noexcept
	{
		int borrow = 0;
		for (int pos = 0; pos < PAIRS; ++pos)
		{
			int d = static_cast<int>(a.pairAt(pos)) - static_cast<int>(b.pairAt(pos)) - borrow;
			if (d < 0) { d += 100; borrow = 1; }
			else borrow = 0;
			out.setPairAt(pos, static_cast<uint8_t>(d));
		}
	}
	UDEC_HD static UDecimal addSigned(const UDecimal& a, const UDecimal& b) noexcept
	{
		UDecimal r;
		if (a.bSign == b.bSign)
		{
			bool ovf = addMag(a, b, r);
			r.bSign = a.bSign;
			if (ovf) r.setMaxMag();
		}
		else
		{
			int c = a.cmpMag(b);
			if (c == 0) { r.setZero(); return r; }
			if (c > 0) { subMag(a, b, r); r.bSign = a.bSign; }
			else { subMag(b, a, r); r.bSign = b.bSign; }
		}
		if (r.isZeroMag()) r.bSign = false;
		return r;
	}
	UDEC_HD static UDecimal unitOne() noexcept
	{
		UDecimal u;
		u.setPairAt(FRAC, 1);
		return u;
	}
	UDEC_HD static UDecimal unitTick() noexcept
	{
		UDecimal u;
		u.setPairAt(0, 1);
		return u;
	}
	UDEC_HD static void mulSmall(const uint32_t* b, uint32_t t, uint32_t* out) noexcept
	{
		uint32_t carry = 0;
		for (size_t i = 0; i < TOTAL_LIMBS; ++i)
		{
			uint32_t v = b[i] * t + carry;
			out[i] = v % 100u;
			carry = v / 100u;
		}
		out[TOTAL_LIMBS] = carry;
	}
	UDEC_HD static int cmpArr(const uint32_t* a, const uint32_t* b) noexcept
	{
		for (size_t i = TOTAL_LIMBS + 1; i-- > 0;)
			if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
		return 0;
	}
	UDEC_HD static void subArr(uint32_t* a, const uint32_t* b) noexcept
	{
		int borrow = 0;
		for (size_t i = 0; i < TOTAL_LIMBS + 1; ++i)
		{
			int d = static_cast<int>(a[i]) - static_cast<int>(b[i]) - borrow;
			if (d < 0) { d += 100; borrow = 1; }
			else borrow = 0;
			a[i] = static_cast<uint32_t>(d);
		}
	}

	UDEC_HD static UDecimal mulCore(const UDecimal& lhs, const UDecimal& rhs, uint32_t* acc) noexcept
	{
		UDecimal r;
		for (int i = 0; i < PAIRS; ++i)
		{
			const uint32_t ai = static_cast<uint32_t>(lhs.pairAt(i));
			if (ai == 0u) continue;
			for (int j = 0; j < PAIRS; ++j)
			{
				const uint32_t bj = static_cast<uint32_t>(rhs.pairAt(j));
				if (bj != 0u) acc[i + j] += ai * bj;
			}
		}
		for (size_t i = 0; i + 1 < 2 * TOTAL_LIMBS; ++i)
		{
			acc[i + 1] += acc[i] / 100u;
			acc[i] %= 100u;
		}
		bool ovf = false;
		for (size_t i = R + TOTAL_LIMBS; i < 2 * TOTAL_LIMBS; ++i)
			if (acc[i] != 0) ovf = true;
		bool up = false;
		uint32_t top = acc[R - 1];
		if (top > 50u) up = true;
		else if (top == 50u)
		{
			bool sticky = false;
			for (size_t i = 0; i + 1 < R; ++i)
				if (acc[i] != 0) sticky = true;
			if (sticky || (acc[R] % 2u == 1u)) up = true;
		}
		for (int k = 0; k < PAIRS; ++k)
			r.setPairAt(k, static_cast<uint8_t>(acc[R + static_cast<size_t>(k)]));
		if (up && r.incrementMag()) ovf = true;
		if (ovf) r.setMaxMag();
		r.bSign = (lhs.bSign != rhs.bSign);
		if (r.isZeroMag()) r.bSign = false;
		return r;
	}

	UDEC_HD static UDecimal<2 * L, 2 * R> mulWideCore(
		const UDecimal& lhs, const UDecimal& rhs, uint32_t* acc) noexcept
	{
		UDecimal<2 * L, 2 * R> out;
		if (lhs.isZeroMag() || rhs.isZeroMag()) return out;
		for (int i = 0; i < PAIRS; ++i)
		{
			const uint32_t li = static_cast<uint32_t>(lhs.pairAt(i));
			if (li == 0u) continue;
			for (int j = 0; j < PAIRS; ++j)
				acc[i + j] += li * static_cast<uint32_t>(rhs.pairAt(j));
		}
		for (size_t i = 0; i + 1 < 2 * TOTAL_LIMBS; ++i)
		{
			acc[i + 1] += acc[i] / 100u;
			acc[i] %= 100u;
		}
		for (size_t k = 0; k < 2 * TOTAL_LIMBS; ++k)
			out.setPairAt(static_cast<int>(k), static_cast<uint8_t>(acc[k]));
		out.bSign = (lhs.bSign != rhs.bSign) && !out.isZeroMag();
		return out;
	}

	UDEC_HD static void divLongCore(
		const UDecimal& lhs, const UDecimal& rhs,
		uint32_t* dd, uint32_t* bb, uint32_t* qq,
		uint32_t* rem, uint32_t* prod) noexcept
	{
		for (int i = 0; i < PAIRS; ++i)
		{
			dd[R + static_cast<size_t>(i)] = lhs.pairAt(i);
			bb[i] = rhs.pairAt(i);
		}
		for (int pos = static_cast<int>(TOTAL_LIMBS + R) - 1; pos >= 0; --pos)
		{
			for (size_t k = TOTAL_LIMBS; k > 0; --k) rem[k] = rem[k - 1];
			rem[0] = dd[pos];
			int lo = 0, hi = 99;
			while (lo < hi)
			{
				int mid = (lo + hi + 1) / 2;
				mulSmall(bb, static_cast<uint32_t>(mid), prod);
				if (cmpArr(prod, rem) <= 0) lo = mid;
				else hi = mid - 1;
			}
			qq[pos] = static_cast<uint32_t>(lo);
			if (lo != 0)
			{
				mulSmall(bb, static_cast<uint32_t>(lo), prod);
				subArr(rem, prod);
			}
		}
	}

	UDEC_HD static UDecimal divCore(
		const UDecimal& lhs, const UDecimal& rhs,
		uint32_t* dd, uint32_t* bb, uint32_t* qq,
		uint32_t* rem, uint32_t* prod, uint32_t* twice) noexcept
	{
		UDecimal r;
		divLongCore(lhs, rhs, dd, bb, qq, rem, prod);
		uint32_t carry = 0;
		for (size_t i = 0; i < TOTAL_LIMBS + 1; ++i)
		{
			uint32_t v = rem[i] * 2u + carry;
			twice[i] = v % 100u;
			carry = v / 100u;
		}
		twice[TOTAL_LIMBS + 1] = carry;
		int c = 0;
		for (size_t i = TOTAL_LIMBS + 2; i-- > 0;)
		{
			uint32_t bv = i < TOTAL_LIMBS ? bb[i] : 0u;
			if (twice[i] != bv) { c = twice[i] < bv ? -1 : 1; break; }
		}
		bool up = c > 0 || (c == 0 && (qq[0] % 2u == 1u));
		if (up)
		{
			size_t i = 0;
			uint32_t cy = 1;
			while (cy != 0 && i < TOTAL_LIMBS + R)
			{
				uint32_t v = qq[i] + cy;
				qq[i] = v % 100u;
				cy = v / 100u;
				++i;
			}
		}
		bool ovf = false;
		for (size_t i = TOTAL_LIMBS; i < TOTAL_LIMBS + R; ++i)
			if (qq[i] != 0) ovf = true;
		if (ovf) r.setMaxMag();
		else
			for (int k = 0; k < PAIRS; ++k)
				r.setPairAt(k, static_cast<uint8_t>(qq[k]));
		r.bSign = (lhs.bSign != rhs.bSign);
		if (r.isZeroMag()) r.bSign = false;
		return r;
	}

	UDEC_HD UDecimal mulImpl(const UDecimal& rhs, u_true_type) const noexcept
	{
		uint32_t acc[2 * TOTAL_LIMBS]{};
		return mulCore(*this, rhs, acc);
	}
#ifndef __CUDA_ARCH__
	UDecimal mulImpl(const UDecimal& rhs, u_false_type) const
	{
		UVector<uint32_t> acc(2 * TOTAL_LIMBS, 0);
		return mulCore(*this, rhs, acc.data());
	}
#endif

	UDEC_HD UDecimal divImpl(const UDecimal& rhs, u_true_type) const noexcept
	{
		uint32_t dd[TOTAL_LIMBS + R]{};
		uint32_t bb[TOTAL_LIMBS]{};
		uint32_t qq[TOTAL_LIMBS + R]{};
		uint32_t rem[TOTAL_LIMBS + 1]{};
		uint32_t prod[TOTAL_LIMBS + 1]{};
		uint32_t twice[TOTAL_LIMBS + 2]{};
		return divCore(*this, rhs, dd, bb, qq, rem, prod, twice);
	}
#ifndef __CUDA_ARCH__
	UDecimal divImpl(const UDecimal& rhs, u_false_type) const
	{
		const size_t t = TOTAL_LIMBS;
		const size_t tr = TOTAL_LIMBS + R;
		UVector<uint32_t> scratch(2 * tr + 4 * t + 4, 0);
		uint32_t* dd    = scratch.data();
		uint32_t* bb    = dd + tr;
		uint32_t* qq    = bb + t;
		uint32_t* rem   = qq + tr;
		uint32_t* prod  = rem + (t + 1);
		uint32_t* twice = prod + (t + 1);
		return divCore(*this, rhs, dd, bb, qq, rem, prod, twice);
	}
#endif

	UDEC_HD UDecimal<2 * L, 2 * R> mulWideImpl(const UDecimal& rhs, u_true_type) const noexcept
	{
		uint32_t acc[2 * TOTAL_LIMBS]{};
		return mulWideCore(*this, rhs, acc);
	}
#ifndef __CUDA_ARCH__
	UDecimal<2 * L, 2 * R> mulWideImpl(const UDecimal& rhs, u_false_type) const
	{
		UVector<uint32_t> acc(2 * TOTAL_LIMBS, 0);
		return mulWideCore(*this, rhs, acc.data());
	}
#endif

	template <typename I>
	UDEC_HD static constexpr bool isNegVal(I v, u_true_type) noexcept { return v < 0; }
	template <typename I>
	UDEC_HD static constexpr bool isNegVal(I, u_false_type) noexcept { return false; }

#if defined(UDEC_ENABLE_AVX512) && !defined(__CUDA_ARCH__)
	void pack5(uint8_t out[5]) const noexcept
	{
		out[0] = left[0];
		out[1] = left[1];
		out[2] = right[0];
		out[3] = right[1];
		out[4] = bSign ? 1u : 0u;
	}
	void unpack5(const uint8_t in[5]) noexcept
	{
		left[0] = in[0];
		left[1] = in[1];
		right[0] = in[2];
		right[1] = in[3];
		bSign = (in[4] != 0) && !isZeroMag();
	}
#endif

#ifndef __CUDA_ARCH__
	bool parseDecimal(const std::string& s)
	{
		std::size_t i = 0;
		const bool neg = !s.empty() && s[0] == '-';
		if (neg || (!s.empty() && s[0] == '+')) ++i;
		const std::size_t start = i;
		while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
		const std::size_t point = i;
		if (i < s.size() && s[i] == '.') ++i;
		const std::size_t fraction = i;
		while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
		if (i != s.size() || (start == point && i == fraction)) return false;
		setZero();

		i = point;
		for (int pos = FRAC; pos < PAIRS && i > start; ++pos)
		{
			int v = s[--i] - '0';
			if (i > start) v += 10 * (s[--i] - '0');
			setPairAt(pos, static_cast<uint8_t>(v));
		}
		while (i > start)
		{
			if (s[--i] != '0')
			{
				setMaxMag();
				bSign = neg;
				return true;
			}
		}

		i = fraction;
		for (int pos = FRAC - 1; pos >= 0 && i < s.size(); --pos)
		{
			int v = 10 * (s[i++] - '0');
			if (i < s.size()) v += s[i++] - '0';
			setPairAt(pos, static_cast<uint8_t>(v));
		}
		if (i < s.size())
		{
			const char guard = s[i++];
			const bool up = guard > '5' || (guard == '5' &&
				(pairAt(0) % 2u != 0u || s.find_first_not_of('0', i) != std::string::npos));
			if (up && incrementMag()) setMaxMag();
		}
		bSign = neg && !isZeroMag();
		return true;
	}
#endif // __CUDA_ARCH__

public:
	using QuantizationStatus = UDecimalQuantizationStatus;
#ifndef __CUDA_ARCH__
	using Exact = UDecimalExact;

	Exact exact() const
	{
		typename Exact::Mag n(TOTAL_LIMBS, 0);
		for (int i = 0; i < PAIRS; ++i) n[static_cast<size_t>(i)] = pairAt(i);
		return Exact(n, Exact::power100(R), bSign);
	}
	Exact addExact(const UDecimal& rhs) const { return exact() + rhs.exact(); }
	Exact subtractExact(const UDecimal& rhs) const { return exact() - rhs.exact(); }
	Exact multiplyExact(const UDecimal& rhs) const { return exact() * rhs.exact(); }
	Exact divideExact(const UDecimal& rhs) const { return exact() / rhs.exact(); }

	static UDecimal quantizeExact(const Exact& value, QuantizationStatus& status)
	{
		status = QuantizationStatus{};
		typename Exact::Mag q, rem;
		Exact::divmod(Exact::mul(value.num, Exact::power100(R)), value.den, q, rem);
		typename Exact::Mag cap(TOTAL_LIMBS, 99);
		int capCmp = Exact::cmp(q, cap);
		status.rounded = !Exact::zero(rem);
		status.saturated = capCmp > 0 || (capCmp == 0 && status.rounded);
		int half = Exact::cmp(Exact::mulSmall(rem, 2), value.den);
		if (half > 0 || (half == 0 && (q[0] % 2u != 0u)))
			q = Exact::add(q, typename Exact::Mag(1, 1));
		UDecimal out;
		if (status.saturated || Exact::cmp(q, cap) > 0) out.setMaxMag();
		else
			for (size_t i = 0; i < q.size(); ++i) out.setPairAt(static_cast<int>(i), q[i]);
		out.bSign = value.neg && !out.isZeroMag();
		status.underflow = !value.isZero() && out.isZeroMag();
		return out;
	}
	static bool tryAssignExact(const Exact& value, UDecimal& out)
	{
		QuantizationStatus status;
		UDecimal candidate = quantizeExact(value, status);
		if (!status.exact()) return false;
		out = candidate;
		return true;
	}
	static UDecimal requireExact(const Exact& value)
	{
		UDecimal out;
		if (!tryAssignExact(value, out))
			throw std::range_error("UDecimal: exact result does not fit the fixed grid");
		return out;
	}
	QuantizationStatus applyExactUpdate(const Exact& delta, Exact& residual)
	{
		if (delta.isZero() && residual.isZero()) return QuantizationStatus{false, false, false};
		Exact target = exact() + residual + delta;
		QuantizationStatus status;
		UDecimal candidate = quantizeExact(target, status);
		Exact next = target - candidate.exact();
		residual = u_move(next);
		*this = candidate;
		return status;
	}
#endif // __CUDA_ARCH__

	[[nodiscard]] UDEC_HD constexpr uint8_t leftPair(size_t i) const noexcept { return (i < L) ? left[i] : uint8_t{0}; }
	[[nodiscard]] UDEC_HD constexpr uint8_t rightPair(size_t i) const noexcept { return (i < R) ? right[i] : uint8_t{0}; }
	UDEC_HD void setLeftPair(size_t i, uint8_t v) noexcept
	{
		if (i >= L) return;
		left[i] = (v > 99u) ? uint8_t{99} : v;
		if (isZeroMag()) bSign = false;
	}
	UDEC_HD void setRightPair(size_t i, uint8_t v) noexcept
	{
		if (i >= R) return;
		right[i] = (v > 99u) ? uint8_t{99} : v;
		if (isZeroMag()) bSign = false;
	}
	UDEC_HD void setSignRaw(bool s) noexcept { bSign = s && !isZeroMag(); }

	// Defaulted special member is implicitly __host__ __device__ in CUDA.
	constexpr UDecimal() noexcept = default;

	// Integral constructor excludes bool and text character types (keeps int8_t/uint8_t numeric).
	template <typename I>
	struct is_allowed_integral : u_integral_constant<bool,
		u_is_integral<I>::value &&
		!u_is_same<I, bool>::value &&
		!u_is_same<I, char>::value &&
		!u_is_same<I, wchar_t>::value &&
		!u_is_same<I, char16_t>::value &&
		!u_is_same<I, char32_t>::value
#if defined(__cpp_char8_t)
		&& !u_is_same<I, char8_t>::value
#endif
	> {};

	template <typename I,
		typename u_enable_if<is_allowed_integral<I>::value, int>::type = 0>
	UDEC_HD UDecimal(I v) noexcept
	{
		static_assert(sizeof(I) <= sizeof(unsigned long long), "UDecimal integer width exceeds unsigned long long");
		setZero();
		const bool neg = isNegVal(v, u_is_signed<I>());
		unsigned long long u = neg
			? 0ULL - static_cast<unsigned long long>(v)
			: static_cast<unsigned long long>(v);
		int pos = FRAC;
		while (u > 0 && pos < PAIRS)
		{
			setPairAt(pos, static_cast<uint8_t>(u % 100ULL));
			u /= 100ULL;
			++pos;
		}
		if (u > 0) setMaxMag();
		bSign = neg && !isZeroMag();
	}

#ifndef __CUDA_ARCH__
	// Throws std::invalid_argument on invalid text or nullptr.
	explicit UDecimal(const char* s) : UDecimal(s ? std::string(s) : std::string()) {}
	explicit UDecimal(const std::string& s) : UDecimal()
	{
		if (!parseDecimal(s)) throw std::invalid_argument("UDecimal: invalid decimal");
	}

	static bool tryParse(const std::string& s, UDecimal& out)
	{
		UDecimal tmp;
		if (!tmp.parseDecimal(s)) return false;
		out = tmp;
		return true;
	}
	static bool tryParse(const char* s, UDecimal& out)
	{
		return s && tryParse(std::string(s), out);
	}
#endif // __CUDA_ARCH__

	UDEC_HD constexpr bool getSign() const noexcept { return bSign; }
	UDEC_HD bool isZero() const noexcept { return isZeroMag(); }

#ifndef __CUDA_ARCH__
	std::string toString() const
	{
		std::string s;
		s.reserve(2 * TOTAL_LIMBS + 2);
		if (bSign && !isZeroMag()) s.push_back('-');
		bool started = false;
		for (size_t i = 0; i < L; ++i)
		{
			uint8_t v = left[i];
			if (!started)
			{
				if (v == 0 && i + 1 < L) continue;
				s += std::to_string(static_cast<unsigned>(v));
				started = true;
			}
			else
			{
				s += static_cast<char>('0' + v / 10u);
				s += static_cast<char>('0' + v % 10u);
			}
		}
		s += '.';
		for (size_t i = 0; i < R; ++i)
		{
			uint8_t v = right[i];
			s += static_cast<char>('0' + v / 10u);
			s += static_cast<char>('0' + v % 10u);
		}
		return s;
	}
#endif // __CUDA_ARCH__

	UDEC_HD UDecimal& operator++() noexcept
	{
		*this = addSigned(*this, unitOne());
		return *this;
	}
	UDEC_HD UDecimal operator++(int) noexcept
	{
		UDecimal old = *this;
		++(*this);
		return old;
	}
	UDEC_HD UDecimal& operator--() noexcept
	{
		UDecimal one = unitOne();
		one.bSign = true;
		*this = addSigned(*this, one);
		return *this;
	}
	UDEC_HD UDecimal operator--(int) noexcept
	{
		UDecimal old = *this;
		--(*this);
		return old;
	}

	UDEC_HD UDecimal& tickUp() noexcept
	{
		*this = addSigned(*this, unitTick());
		return *this;
	}
	UDEC_HD UDecimal& tickDown() noexcept
	{
		UDecimal t = unitTick();
		t.bSign = true;
		*this = addSigned(*this, t);
		return *this;
	}

	[[nodiscard]] UDEC_HD friend UDecimal operator+(const UDecimal& lhs, const UDecimal& rhs) noexcept
	{
#if defined(UDEC_ENABLE_AVX512) && !defined(__CUDA_ARCH__)
		if constexpr (L == 2 && R == 2)
		{
			uint8_t a5[5], b5[5], r5[5];
			lhs.pack5(a5); rhs.pack5(b5);
			if (udec_detail::Avx512OpHook<L, R>::tryAdd(a5, b5, r5))
			{
				UDecimal r; r.unpack5(r5); return r;
			}
		}
#endif
		return addSigned(lhs, rhs);
	}
	[[nodiscard]] UDEC_HD friend UDecimal operator-(const UDecimal& lhs, const UDecimal& rhs) noexcept
	{
#if defined(UDEC_ENABLE_AVX512) && !defined(__CUDA_ARCH__)
		if constexpr (L == 2 && R == 2)
		{
			uint8_t a5[5], b5[5], r5[5];
			lhs.pack5(a5); rhs.pack5(b5);
			if (udec_detail::Avx512OpHook<L, R>::trySub(a5, b5, r5))
			{
				UDecimal r; r.unpack5(r5); return r;
			}
		}
#endif
		UDecimal flipped = rhs;
		if (!flipped.isZeroMag()) flipped.bSign = !flipped.bSign;
		return addSigned(lhs, flipped);
	}
	[[nodiscard]] UDEC_HD friend UDecimal operator*(const UDecimal& lhs, const UDecimal& rhs) noexcept(USE_STACK_SCRATCH)
	{
#if defined(UDEC_ENABLE_AVX512) && !defined(__CUDA_ARCH__)
		if constexpr (L == 2 && R == 2)
		{
			uint8_t a5[5], b5[5], r5[5];
			lhs.pack5(a5); rhs.pack5(b5);
			if (udec_detail::Avx512OpHook<L, R>::tryMul(a5, b5, r5))
			{
				UDecimal r; r.unpack5(r5); return r;
			}
		}
#endif
		if (lhs.isZeroMag() || rhs.isZeroMag()) return UDecimal();
#ifdef __CUDA_ARCH__
		static_assert(USE_STACK_SCRATCH, "UDecimal device ops require L + R <= UDEC_STACK_LIMIT_TOTAL");
		return lhs.mulImpl(rhs, u_true_type());
#else
		return lhs.mulImpl(rhs, u_integral_constant<bool, USE_STACK_SCRATCH>());
#endif
	}
	[[nodiscard]] UDEC_HD friend UDecimal operator/(const UDecimal& lhs, const UDecimal& rhs) noexcept(USE_STACK_SCRATCH)
	{
#if defined(UDEC_ENABLE_AVX512) && !defined(__CUDA_ARCH__)
		if constexpr (L == 2 && R == 2)
		{
			uint8_t a5[5], b5[5], r5[5];
			lhs.pack5(a5); rhs.pack5(b5);
			if (udec_detail::Avx512OpHook<L, R>::tryDiv(a5, b5, r5))
			{
				UDecimal r; r.unpack5(r5); return r;
			}
		}
#endif
		if (rhs.isZeroMag())
		{
			UDecimal r;
			if (lhs.isZeroMag()) return r;
			r.setMaxMag();
			r.bSign = lhs.bSign;
			return r;
		}
		if (lhs.isZeroMag()) return UDecimal();
#ifdef __CUDA_ARCH__
		static_assert(USE_STACK_SCRATCH, "UDecimal device ops require L + R <= UDEC_STACK_LIMIT_TOTAL");
		return lhs.divImpl(rhs, u_true_type());
#else
		return lhs.divImpl(rhs, u_integral_constant<bool, USE_STACK_SCRATCH>());
#endif
	}

	UDEC_HD UDecimal operator-() const noexcept
	{
		UDecimal r = *this;
		if (!r.isZeroMag()) r.bSign = !r.bSign;
		return r;
	}
	UDEC_HD constexpr UDecimal operator+() const noexcept { return *this; }

	UDEC_HD UDecimal& operator+=(const UDecimal& rhs) noexcept { *this = *this + rhs; return *this; }
	UDEC_HD UDecimal& operator-=(const UDecimal& rhs) noexcept { *this = *this - rhs; return *this; }
	UDEC_HD UDecimal& operator*=(const UDecimal& rhs) noexcept(USE_STACK_SCRATCH) { *this = *this * rhs; return *this; }
	UDEC_HD UDecimal& operator/=(const UDecimal& rhs) noexcept(USE_STACK_SCRATCH) { *this = *this / rhs; return *this; }

	// ---------- Zero-loss widening arithmetic & exact divRem ----------
	struct DivRemResult
	{
		UDecimal<L, R> quotient{};
		UDecimal<2 * L, 2 * R> remainder{};
		bool exact{false};
		bool saturated{false};
		bool divByZero{false};
	};

	template <size_t L2, size_t R2>
	UDEC_HD UDecimal<L2, R2> widen() const noexcept
	{
		static_assert(L2 >= L && R2 >= R, "UDecimal::widen requires L2 >= L and R2 >= R");
		UDecimal<L2, R2> out;
		const size_t lOff = L2 - L;
		for (size_t i = 0; i < L; ++i)
			out.setLeftPair(lOff + i, left[i]);
		for (size_t i = 0; i < R; ++i)
			out.setRightPair(i, right[i]);
		out.setSignRaw(bSign);
		return out;
	}

	UDEC_HD UDecimal<L + 1, R> addWide(const UDecimal& rhs) const noexcept
	{
		return UDecimal<L + 1, R>::addSigned(
			widen<L + 1, R>(), rhs.template widen<L + 1, R>());
	}

	UDEC_HD UDecimal<L + 1, R> subWide(const UDecimal& rhs) const noexcept
	{
		UDecimal<L + 1, R> flipped = rhs.template widen<L + 1, R>();
		if (!flipped.isZeroMag()) flipped.bSign = !flipped.bSign;
		return UDecimal<L + 1, R>::addSigned(widen<L + 1, R>(), flipped);
	}

	UDEC_HD UDecimal<2 * L, 2 * R> mulWide(const UDecimal& rhs) const noexcept(USE_STACK_SCRATCH)
	{
#ifdef __CUDA_ARCH__
		static_assert(USE_STACK_SCRATCH, "UDecimal device ops require L + R <= UDEC_STACK_LIMIT_TOTAL");
		return mulWideImpl(rhs, u_true_type());
#else
		return mulWideImpl(rhs, u_integral_constant<bool, USE_STACK_SCRATCH>());
#endif
	}

	// ---------- Direct cross-width conversion (lossless widen or exact RNE narrow + sat) ----------
	template <size_t L2, size_t R2>
	[[nodiscard]] UDEC_HD UDecimal<L2, R2> castTo(QuantizationStatus* status = nullptr) const noexcept
	{
		QuantizationStatus st{};
		UDecimal<L2, R2> out;
		if constexpr (L2 >= L && R2 >= R)
		{
			out = widen<L2, R2>();
		}
		else
		{
			bool ovf = false;
			const size_t copyL = (L < L2) ? L : L2;
			for (size_t k = 0; k < copyL; ++k)
				out.setLeftPair(L2 - 1 - k, left[L - 1 - k]);
			if constexpr (L > L2)
			{
				for (size_t k = 0; k < L - L2; ++k)
					if (left[k] != 0) ovf = true;
			}
			const size_t copyR = (R < R2) ? R : R2;
			for (size_t k = 0; k < copyR; ++k)
				out.setRightPair(k, right[k]);
			bool discardedAny = false;
			bool up = false;
			if constexpr (R > R2)
			{
				const uint8_t guard = right[R2];
				bool sticky = false;
				for (size_t k = R2 + 1; k < R; ++k)
					if (right[k] != 0) { sticky = true; break; }
				discardedAny = (guard != 0u) || sticky;
				if (guard > 50u) up = true;
				else if (guard == 50u)
				{
					const uint8_t lsb = (R2 > 0) ? out.rightPair(R2 - 1) : out.leftPair(L2 - 1);
					if (sticky || (lsb % 2u != 0u)) up = true;
				}
			}
			if (!ovf && discardedAny)
			{
				bool preMax = true;
				for (size_t k = 0; k < L2; ++k) if (out.leftPair(k) != 99u) { preMax = false; break; }
				for (size_t k = 0; preMax && k < R2; ++k) if (out.rightPair(k) != 99u) { preMax = false; break; }
				if (preMax) ovf = true;
			}
			if (up && !ovf)
			{
				uint8_t carry = 1u;
				for (size_t k = R2; k-- > 0 && carry != 0u;)
				{
					const uint8_t s = static_cast<uint8_t>(out.rightPair(k) + carry);
					if (s >= 100u) { out.setRightPair(k, 0u); carry = 1u; }
					else { out.setRightPair(k, s); carry = 0u; }
				}
				for (size_t k = L2; k-- > 0 && carry != 0u;)
				{
					const uint8_t s = static_cast<uint8_t>(out.leftPair(k) + carry);
					if (s >= 100u) { out.setLeftPair(k, 0u); carry = 1u; }
					else { out.setLeftPair(k, s); carry = 0u; }
				}
				if (carry != 0u) ovf = true;
			}
			if (ovf)
			{
				for (size_t k = 0; k < L2; ++k) out.setLeftPair(k, 99u);
				for (size_t k = 0; k < R2; ++k) out.setRightPair(k, 99u);
				st.saturated = true;
			}
			out.setSignRaw(bSign);
			st.rounded = discardedAny;
			st.underflow = (!isZeroMag() && out.isZeroMag());
		}
		if (status != nullptr) *status = st;
		return out;
	}

	template <size_t L2, size_t R2>
	[[nodiscard]] UDEC_HD UDecimal<L2, R2> castTo(QuantizationStatus& status) const noexcept
	{
		return castTo<L2, R2>(&status);
	}

	// ---------- Exact fused multiply-add: single RNE round at the end ----------
	[[nodiscard]] UDEC_HD static UDecimal fma(
		const UDecimal& a, const UDecimal& b, const UDecimal& c,
		QuantizationStatus* status = nullptr) noexcept(USE_STACK_SCRATCH)
	{
		const UDecimal<2 * L, 2 * R> p = a.mulWide(b);
		const UDecimal<2 * L, 2 * R> cw = c.template widen<2 * L, 2 * R>();
		const UDecimal<2 * L + 1, 2 * R> exactSum = p.addWide(cw);
		return exactSum.template castTo<L, R>(status);
	}

	// ---------- Exact RNE rounding to fracDigits fractional decimal digits ----------
	[[nodiscard]] UDEC_HD UDecimal roundTo(size_t fracDigits) const noexcept
	{
		const size_t maxFrac = 2 * R;
		if (fracDigits >= maxFrac || isZeroMag()) return *this;
		UDecimal out = *this;
		const size_t keepPairs = fracDigits / 2;
		const bool keepTens = ((fracDigits & 1u) != 0u);
		bool up = false;
		bool sticky = false;
		if (keepTens)
		{
			// Keep tens digit of right[keepPairs]; round on ones digit + tail pairs.
			const uint8_t cur = out.right[keepPairs];
			const uint8_t kept = static_cast<uint8_t>(cur / 10u);
			const uint8_t guard = static_cast<uint8_t>(cur % 10u);
			for (size_t i = keepPairs + 1; i < R; ++i)
				if (out.right[i] != 0u) { sticky = true; break; }
			if (guard > 5u) up = true;
			else if (guard == 5u && (sticky || ((kept & 1u) != 0u))) up = true;
			out.right[keepPairs] = static_cast<uint8_t>(kept * 10u);
			for (size_t i = keepPairs + 1; i < R; ++i) out.right[i] = 0u;
			if (up)
			{
				uint8_t carry = 10u;
				uint8_t s = static_cast<uint8_t>(out.right[keepPairs] + carry);
				if (s >= 100u) { out.right[keepPairs] = 0u; carry = 1u; }
				else { out.right[keepPairs] = s; carry = 0u; }
				for (size_t i = keepPairs; i-- > 0 && carry != 0u;)
				{
					uint8_t sv = static_cast<uint8_t>(out.right[i] + carry);
					if (sv >= 100u) { out.right[i] = 0u; carry = 1u; }
					else { out.right[i] = sv; carry = 0u; }
				}
				for (size_t i = L; i-- > 0 && carry != 0u;)
				{
					uint8_t sv = static_cast<uint8_t>(out.left[i] + carry);
					if (sv >= 100u) { out.left[i] = 0u; carry = 1u; }
					else { out.left[i] = sv; carry = 0u; }
				}
				if (carry != 0u)
				{
					for (size_t i = 0; i < L; ++i) out.left[i] = 99u;
					for (size_t i = 0; i < keepPairs; ++i) out.right[i] = 99u;
					// Odd decimal places keep only the tens digit of right[keepPairs], so max is 90 (units digit dropped).
					out.right[keepPairs] = 90u;
					for (size_t i = keepPairs + 1; i < R; ++i) out.right[i] = 0u;
				}
			}
		}
		else
		{
			const uint8_t guard = out.right[keepPairs];
			for (size_t i = keepPairs + 1; i < R; ++i)
				if (out.right[i] != 0u) { sticky = true; break; }
			const uint8_t lsb = (keepPairs > 0) ? out.right[keepPairs - 1] : out.left[L - 1];
			if (guard > 50u) up = true;
			else if (guard == 50u && (sticky || ((lsb & 1u) != 0u))) up = true;
			for (size_t i = keepPairs; i < R; ++i) out.right[i] = 0u;
			if (up)
			{
				uint8_t carry = 1u;
				for (size_t i = keepPairs; i-- > 0 && carry != 0u;)
				{
					uint8_t sv = static_cast<uint8_t>(out.right[i] + carry);
					if (sv >= 100u) { out.right[i] = 0u; carry = 1u; }
					else { out.right[i] = sv; carry = 0u; }
				}
				for (size_t i = L; i-- > 0 && carry != 0u;)
				{
					uint8_t sv = static_cast<uint8_t>(out.left[i] + carry);
					if (sv >= 100u) { out.left[i] = 0u; carry = 1u; }
					else { out.left[i] = sv; carry = 0u; }
				}
				if (carry != 0u)
				{
					for (size_t i = 0; i < L; ++i) out.left[i] = 99u;
					for (size_t i = 0; i < keepPairs; ++i) out.right[i] = 99u;
					for (size_t i = keepPairs; i < R; ++i) out.right[i] = 0u;
				}
			}
		}
		if (out.isZeroMag()) out.bSign = false;
		return out;
	}

	// ---------- Exact RNE base-100 digit-by-digit square root (negative/zero -> 0) ----------
	[[nodiscard]] UDEC_HD UDecimal sqrt() const noexcept(USE_STACK_SCRATCH)
	{
		if (isZeroMag() || bSign) return UDecimal();
#ifdef __CUDA_ARCH__
		static_assert(USE_STACK_SCRATCH, "UDecimal device sqrt requires L + R <= UDEC_STACK_LIMIT_TOTAL");
		return sqrtImpl(u_true_type());
#else
		return sqrtImpl(u_integral_constant<bool, USE_STACK_SCRATCH>());
#endif
	}

	// ---------- Explicit double / float conversion bridge (host & device safe) ----------
	[[nodiscard]] UDEC_HD double toDouble() const noexcept
	{
		const uint64_t bits = udec_detail::limbs_to_fp64_bits_exact<L, R>(bSign, left, right);
		double out = 0.0;
#ifdef __CUDA_ARCH__
		out = __longlong_as_double(static_cast<long long>(bits));
#else
		UMemory::copyBytes(&out, &bits, sizeof(out));
#endif
		return out;
	}

	[[nodiscard]] UDEC_HD float toFloat() const noexcept
	{
		const uint32_t bits = udec_detail::limbs_to_fp32_bits_exact<L, R>(bSign, left, right);
		float out = 0.0f;
#ifdef __CUDA_ARCH__
		out = __int_as_float(static_cast<int>(bits));
#else
		UMemory::copyBytes(&out, &bits, sizeof(out));
#endif
		return out;
	}

	[[nodiscard]] UDEC_HD static UDecimal fromDouble(
		double v, QuantizationStatus* status = nullptr) noexcept
	{
		QuantizationStatus st{};
		UDecimal out;
		// Decode the raw IEEE-754 bits before any floating-point compare or arithmetic,
		// so x86 MXCSR denormals-are-zero (DAZ) cannot flush a subnormal input to zero.
		uint64_t bits = 0;
		UMemory::copyBytes(&bits, &v, sizeof(bits));
		const bool neg = ((bits >> 63) != 0);
		const uint64_t expBits = (bits >> 52) & 0x7FFULL;
		const uint64_t fracBits = bits & 0xFFFFFFFFFFFFFULL;
		if (expBits == 0x7FFULL)
		{
			if (fracBits == 0)
			{
				out.setMaxMag();
				out.setSignRaw(neg);
				st.saturated = true;
			}
			else
			{
				st.invalid = true;
			}
			if (status != nullptr) *status = st;
			return out;
		}
		if (expBits == 0 && fracBits == 0)
		{
			if (status != nullptr) *status = st;
			return out;
		}
		// Exact IEEE-754 binary64 decomposition: |v| == mant * 2^e (zero heap allocation, CUDA-safe).
		uint64_t mant = 0;
		int e = 0;
		if (expBits == 0)
		{
			mant = fracBits;          // subnormal: fracBits * 2^-1074
			e = -1074;
		}
		else
		{
			mant = fracBits | (1ULL << 52);
			e = static_cast<int>(expBits) - 1023 - 52;
		}
		while (mant != 0ULL && (mant & 1ULL) == 0ULL)
		{
			mant >>= 1;
			++e;
		}
		if (e >= 0)
		{
			// Exact integer value: mant * 2^e fits in at most 158 base-100 limbs (max binary64 < 2^1024).
			if (static_cast<uint64_t>(e) >= 7ULL * static_cast<uint64_t>(L))
			{
				out.setMaxMag();
				out.setSignRaw(neg);
				st.saturated = true;
				if (udec_detail::rounded_on_integer_saturation()) st.rounded = true;
				if (status != nullptr) *status = st;
				return out;
			}
			uint8_t digits[165]{};
			size_t len = 0;
			uint64_t tmp = mant;
			while (tmp != 0ULL)
			{
				digits[len++] = static_cast<uint8_t>(tmp % 100ULL);
				tmp /= 100ULL;
			}
			int remE = e;
			while (remE > 0)
			{
				const int step = (remE > 30) ? 30 : remE;
				const uint64_t mul = (1ULL << step);
				uint64_t carry = 0ULL;
				for (size_t i = 0; i < len; ++i)
				{
					const uint64_t cur = static_cast<uint64_t>(digits[i]) * mul + carry;
					digits[i] = static_cast<uint8_t>(cur % 100ULL);
					carry = cur / 100ULL;
				}
				while (carry != 0ULL && len < 165)
				{
					digits[len++] = static_cast<uint8_t>(carry % 100ULL);
					carry /= 100ULL;
				}
				remE -= step;
			}
			if (len > L)
			{
				out.setMaxMag();
				out.setSignRaw(neg);
				st.saturated = true;
				if (udec_detail::rounded_on_integer_saturation()) st.rounded = true;
				if (status != nullptr) *status = st;
				return out;
			}
			for (size_t i = 0; i < len; ++i) out.left[L - 1 - i] = digits[i];
			out.setSignRaw(neg);
			if (status != nullptr) *status = st;
			return out;
		}
		// Fractional case: |v| = mant / 2^p where 1 <= p <= 1074 (after stripping trailing zeros).
		const int pInit = -e;
		const uint64_t intVal = (pInit >= 53) ? 0ULL : (mant >> pInit);
		const uint64_t fracMant = (pInit >= 53) ? mant : (mant & ((1ULL << pInit) - 1ULL));
		uint8_t intDigits[12]{};
		size_t intLen = 0;
		uint64_t tmpI = intVal;
		while (tmpI != 0ULL)
		{
			intDigits[intLen++] = static_cast<uint8_t>(tmpI % 100ULL);
			tmpI /= 100ULL;
		}
		if (intLen > L)
		{
			out.setMaxMag();
			out.setSignRaw(neg);
			st.saturated = true;
			// mant has no trailing zero bits, so |v| is an integer multiple of 10^(-2R)
			// exactly when pInit <= 2*R; only a finer binary fraction is rounded away.
			st.rounded = (static_cast<size_t>(pInit) > 2u * R);
			if (status != nullptr) *status = st;
			return out;
		}
		for (size_t i = 0; i < intLen; ++i) out.left[L - 1 - i] = intDigits[i];

		// Exact base-2^32 remainder in [0, 2^p), p <= 1074 -> at most 34 words (+1 carry word).
		uint32_t rem[36]{};
		rem[0] = static_cast<uint32_t>(fracMant & 0xFFFFFFFFULL);
		rem[1] = static_cast<uint32_t>(fracMant >> 32);
		int p = pInit;
		bool remZero = (fracMant == 0ULL);
		for (size_t i = 0; i < R && !remZero; ++i)
		{
			if (p == 1)
			{
				out.right[i] = static_cast<uint8_t>(rem[0] != 0u ? 50u : 0u);
				rem[0] = 0u;
				p = 0;
				remZero = true;
				break;
			}
			const size_t nWords = static_cast<size_t>((p + 31) / 32);
			uint64_t carry = 0ULL;
			for (size_t w = 0; w < nWords; ++w)
			{
				const uint64_t cur = static_cast<uint64_t>(rem[w]) * 25ULL + carry;
				rem[w] = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
				carry = cur >> 32;
			}
			rem[nWords] = static_cast<uint32_t>(carry);
			const int newP = p - 2;
			const size_t qWord = static_cast<size_t>(newP / 32);
			const unsigned qBit = static_cast<unsigned>(newP % 32);
			uint32_t d = 0u;
			if (qBit == 0u)
			{
				d = rem[qWord];
				for (size_t w = qWord; w <= nWords; ++w) rem[w] = 0u;
			}
			else
			{
				d = (rem[qWord] >> qBit) | (rem[qWord + 1] << (32u - qBit));
				rem[qWord] &= ((1u << qBit) - 1u);
				for (size_t w = qWord + 1; w <= nWords; ++w) rem[w] = 0u;
			}
			out.right[i] = static_cast<uint8_t>(d);
			p = newP;
			if (p == 0)
			{
				remZero = true;
				break;
			}
			remZero = true;
			const size_t chkWords = static_cast<size_t>((p + 31) / 32);
			for (size_t w = 0; w < chkWords; ++w)
				if (rem[w] != 0u) { remZero = false; break; }
		}
		if (!remZero && p > 0)
		{
			st.rounded = true;
			// Match quantizeExact contract: |exact| > maxMag sets saturated=true even if < maxMag + 0.5 ulp.
			bool preMax = true;
			for (size_t i = 0; i < L; ++i) if (out.left[i] != 99u) { preMax = false; break; }
			for (size_t i = 0; preMax && i < R; ++i) if (out.right[i] != 99u) { preMax = false; break; }
			if (preMax)
			{
				st.saturated = true;
			}
			else
			{
				const size_t msbWord = static_cast<size_t>((p - 1) / 32);
				const unsigned msbBit = static_cast<unsigned>((p - 1) % 32);
				const bool geHalf = ((rem[msbWord] & (1u << msbBit)) != 0u);
				bool up = false;
				if (geHalf)
				{
					bool hasLower = ((rem[msbWord] & ((1u << msbBit) - 1u)) != 0u);
					for (size_t w = 0; !hasLower && w < msbWord; ++w)
						if (rem[w] != 0u) hasLower = true;
					const uint8_t lsb = (R > 0) ? out.right[R - 1] : out.left[L - 1];
					up = hasLower || ((lsb & 1u) != 0u);
				}
				if (up)
				{
					uint8_t carry = 1u;
					for (size_t i = R; i-- > 0 && carry != 0u;)
					{
						const uint8_t s = static_cast<uint8_t>(out.right[i] + carry);
						if (s >= 100u) { out.right[i] = 0u; carry = 1u; }
						else { out.right[i] = s; carry = 0u; }
					}
					for (size_t i = L; i-- > 0 && carry != 0u;)
					{
						const uint8_t s = static_cast<uint8_t>(out.left[i] + carry);
						if (s >= 100u) { out.left[i] = 0u; carry = 1u; }
						else { out.left[i] = s; carry = 0u; }
					}
					if (carry != 0u)
					{
						out.setMaxMag();
						st.saturated = true;
					}
				}
			}
		}
		out.setSignRaw(neg);
		if (out.isZeroMag()) st.underflow = true;
		if (status != nullptr) *status = st;
		return out;
	}

	[[nodiscard]] UDEC_HD static UDecimal fromDouble(
		double v, QuantizationStatus& status) noexcept
	{
		return fromDouble(v, &status);
	}

	[[nodiscard]] UDEC_HD static UDecimal fromFloat(
		float v, QuantizationStatus* status = nullptr) noexcept
	{
		// Widen binary32 to binary64 through integer bit manipulation only, so MXCSR DAZ
		// cannot flush a subnormal float before conversion (every binary32 value, including
		// subnormals, is exactly representable as a normal or subnormal binary64).
		uint32_t fbits = 0;
		UMemory::copyBytes(&fbits, &v, sizeof(fbits));
		const uint64_t signBit = static_cast<uint64_t>(fbits >> 31) << 63;
		const uint32_t fexp = (fbits >> 23) & 0xFFu;
		uint32_t ffrac = fbits & 0x7FFFFFu;
		uint64_t dbits = signBit;
		if (fexp == 0xFFu)
		{
			dbits |= (0x7FFULL << 52) | (static_cast<uint64_t>(ffrac) << 29);
		}
		else if (fexp == 0)
		{
			if (ffrac != 0)
			{
				// Subnormal: value = ffrac * 2^-149. Normalize so the leading 1 reaches bit 23.
				int shift = 0;
				while ((ffrac & 0x800000u) == 0u) { ffrac <<= 1; ++shift; }
				const int unbiased = -126 - shift;
				dbits |= static_cast<uint64_t>(unbiased + 1023) << 52;
				dbits |= static_cast<uint64_t>(ffrac & 0x7FFFFFu) << 29;
			}
		}
		else
		{
			dbits |= static_cast<uint64_t>(static_cast<int>(fexp) - 127 + 1023) << 52;
			dbits |= static_cast<uint64_t>(ffrac) << 29;
		}
		double d = 0.0;
		UMemory::copyBytes(&d, &dbits, sizeof(d));
		return fromDouble(d, status);
	}

	[[nodiscard]] UDEC_HD static UDecimal fromFloat(
		float v, QuantizationStatus& status) noexcept
	{
		return fromFloat(v, &status);
	}

private:
	// Exact base-100 digit-by-digit integer square root helper (zero FP, exact RNE).
	UDEC_HD static int cmpBase100(const uint8_t* a, size_t na, const uint8_t* b, size_t nb) noexcept
	{
		const size_t n = (na > nb) ? na : nb;
		for (size_t i = n; i-- > 0;)
		{
			const uint8_t va = (i < na) ? a[i] : 0u;
			const uint8_t vb = (i < nb) ? b[i] : 0u;
			if (va != vb) return (va < vb) ? -1 : 1;
		}
		return 0;
	}

	UDEC_HD UDecimal sqrtWithBuffers(
		uint8_t* rem, uint8_t* q, uint8_t* trial, uint8_t* bestTrial, size_t bufLen) const noexcept
	{
		// Invariant: the input stream is M * 100^(R + 1), i.e. L + 2*R + 1 base-100 pairs
		// (the L + R pairs of this value, most significant first, then R + 1 zero pairs).
		// Each step brings down one base-100 pair and produces one decimal digit, so the
		// digit-by-digit root q ends as floor(sqrt(X) * 10^(2*R + 1)): L + 2*R integer and
		// fraction digits plus one guard digit used for round-to-nearest-even.
		for (size_t i = 0; i < bufLen; ++i) { rem[i] = 0u; q[i] = 0u; trial[i] = 0u; bestTrial[i] = 0u; }
		size_t remLen = 0;
		size_t qLen = 0;
		constexpr size_t TOTAL_DIGS = L + 2 * R + 1;
		// Base-100 limbs, one decimal digit per step:
		// rem = rem * 100 + nextPair; find largest d in 0..9 with (20*q + d)*d <= rem;
		// rem -= (20*q + d)*d; q = q * 10 + d.
		for (size_t step = 0; step < TOTAL_DIGS; ++step)
		{
			uint8_t nextPair = 0u;
			if (step < L) nextPair = left[step];
			else if (step < L + R) nextPair = right[step - L];
			// rem = rem * 100 + nextPair (shift left by 1 base-100 limb)
			if (remLen > 0 || nextPair != 0u)
			{
				for (size_t i = remLen; i-- > 0;) rem[i + 1] = rem[i];
				rem[0] = nextPair;
				++remLen;
			}
			// Binary search d in 0..9 for largest d with (20*q + d)*d <= rem,
			// caching the winning trial product via pointer swap (zero recomputation).
			int lo = 0, hi = 9, best = 0;
			size_t bestLen = 0;
			while (lo <= hi)
			{
				const int mid = (lo + hi) / 2;
				size_t tLen = 0;
				uint32_t carry = static_cast<uint32_t>(mid * mid);
				for (size_t i = 0; i < qLen; ++i)
				{
					const uint32_t v = static_cast<uint32_t>(q[i]) * static_cast<uint32_t>(20 * mid) + carry;
					trial[i] = static_cast<uint8_t>(v % 100u);
					carry = v / 100u;
					tLen = i + 1;
				}
				while (carry > 0u)
				{
					trial[tLen++] = static_cast<uint8_t>(carry % 100u);
					carry /= 100u;
				}
				if (cmpBase100(trial, tLen, rem, remLen) <= 0)
				{
					best = mid;
					bestLen = tLen;
					uint8_t* sw = trial;
					trial = bestTrial;
					bestTrial = sw;
					lo = mid + 1;
				}
				else
				{
					hi = mid - 1;
				}
			}
			// Subtract cached (20*q + best)*best from rem.
			if (best > 0)
			{
				int borrow = 0;
				for (size_t i = 0; i < remLen; ++i)
				{
					const int tv = (i < bestLen) ? static_cast<int>(bestTrial[i]) : 0;
					int diff = static_cast<int>(rem[i]) - tv - borrow;
					if (diff < 0) { diff += 100; borrow = 1; }
					else { borrow = 0; }
					rem[i] = static_cast<uint8_t>(diff);
				}
				while (remLen > 0 && rem[remLen - 1] == 0u) --remLen;
			}
			// q = q * 10 + best (in base-100 LSB-first).
			uint32_t qCarry = static_cast<uint32_t>(best);
			for (size_t i = 0; i < qLen; ++i)
			{
				const uint32_t v = static_cast<uint32_t>(q[i]) * 10u + qCarry;
				q[i] = static_cast<uint8_t>(v % 100u);
				qCarry = v / 100u;
			}
			while (qCarry > 0u)
			{
				q[qLen++] = static_cast<uint8_t>(qCarry % 100u);
				qCarry /= 100u;
			}
		}
		// Now q holds integer digits (LSB-first) in base-100, representing floor(sqrt(X) * 10^(2*R + 1)).
		// Extract guard decimal digit (units digit of q[0]) and shift right by 1 decimal digit.
		const bool remNonZero = (remLen > 0);
		const uint8_t guardDec = (qLen > 0) ? static_cast<uint8_t>(q[0] % 10u) : 0u;
		uint32_t divCarry = 0u;
		for (size_t i = qLen; i-- > 0;)
		{
			const uint32_t cur = divCarry * 100u + q[i];
			q[i] = static_cast<uint8_t>(cur / 10u);
			divCarry = cur % 10u;
		}
		while (qLen > 0 && q[qLen - 1] == 0u) --qLen;
		const uint8_t lsbDec = (qLen > 0) ? static_cast<uint8_t>(q[0] % 10u) : 0u;
		bool up = false;
		if (guardDec > 5u) up = true;
		else if (guardDec == 5u && (remNonZero || ((lsbDec & 1u) != 0u))) up = true;
		if (up)
		{
			uint32_t carry = 1u;
			for (size_t i = 0; i < qLen; ++i)
			{
				const uint32_t v = static_cast<uint32_t>(q[i]) + carry;
				q[i] = static_cast<uint8_t>(v % 100u);
				carry = v / 100u;
			}
			while (carry > 0u)
			{
				q[qLen++] = static_cast<uint8_t>(carry % 100u);
				carry /= 100u;
			}
		}
		UDecimal out;
		for (size_t i = 0; i < R; ++i)
			out.right[R - 1 - i] = (i < qLen) ? q[i] : 0u;
		for (size_t i = 0; i < L; ++i)
			out.left[L - 1 - i] = ((R + i) < qLen) ? q[R + i] : 0u;
		out.bSign = false;
		return out;
	}

	UDEC_HD UDecimal sqrtImpl(u_true_type) const noexcept
	{
		constexpr size_t BUF = L + 2 * R + 4;
		uint8_t rem[BUF]{};
		uint8_t q[BUF]{};
		uint8_t trial[BUF]{};
		uint8_t bestTrial[BUF]{};
		return sqrtWithBuffers(rem, q, trial, bestTrial, BUF);
	}

#ifndef __CUDA_ARCH__
	UDecimal sqrtImpl(u_false_type) const
	{
		const size_t buf = L + 2 * R + 4;
		UVector<uint8_t> rem(buf, 0u);
		UVector<uint8_t> q(buf, 0u);
		UVector<uint8_t> trial(buf, 0u);
		UVector<uint8_t> bestTrial(buf, 0u);
		return sqrtWithBuffers(rem.data(), q.data(), trial.data(), bestTrial.data(), buf);
	}
#endif


private:
	UDEC_HD static DivRemResult divRemFinish(
		const UDecimal& lhs, const UDecimal& rhs,
		const uint32_t* qq, const uint32_t* rem) noexcept
	{
		DivRemResult res;
		bool ovf = false;
		for (size_t i = TOTAL_LIMBS; i < TOTAL_LIMBS + R; ++i)
			if (qq[i] != 0) ovf = true;
		if (ovf)
		{
			res.quotient.setMaxMag();
			res.quotient.bSign = (lhs.bSign != rhs.bSign);
			res.saturated = true;
			res.exact = false;
			return res;
		}
		for (int k = 0; k < PAIRS; ++k)
			res.quotient.setPairAt(k, static_cast<uint8_t>(qq[k]));
		res.quotient.bSign = (lhs.bSign != rhs.bSign) && !res.quotient.isZeroMag();
		bool remZero = true;
		for (size_t i = 0; i < TOTAL_LIMBS; ++i)
		{
			if (rem[i] != 0) remZero = false;
			res.remainder.setPairAt(static_cast<int>(i), static_cast<uint8_t>(rem[i]));
		}
		res.remainder.bSign = lhs.bSign && !remZero;
		res.exact = remZero;
		return res;
	}

	UDEC_HD DivRemResult divRemImpl(const UDecimal& rhs, u_true_type) const noexcept
	{
		uint32_t dd[TOTAL_LIMBS + R]{};
		uint32_t bb[TOTAL_LIMBS]{};
		uint32_t qq[TOTAL_LIMBS + R]{};
		uint32_t rem[TOTAL_LIMBS + 1]{};
		uint32_t prod[TOTAL_LIMBS + 1]{};
		divLongCore(*this, rhs, dd, bb, qq, rem, prod);
		return divRemFinish(*this, rhs, qq, rem);
	}
#ifndef __CUDA_ARCH__
	DivRemResult divRemImpl(const UDecimal& rhs, u_false_type) const
	{
		const size_t t = TOTAL_LIMBS;
		const size_t tr = TOTAL_LIMBS + R;
		UVector<uint32_t> scratch(2 * tr + 3 * t + 2, 0);
		uint32_t* dd   = scratch.data();
		uint32_t* bb   = dd + tr;
		uint32_t* qq   = bb + t;
		uint32_t* rem  = qq + tr;
		uint32_t* prod = rem + (t + 1);
		divLongCore(*this, rhs, dd, bb, qq, rem, prod);
		return divRemFinish(*this, rhs, qq, rem);
	}
#endif

public:
	UDEC_HD DivRemResult divRem(const UDecimal& rhs) const noexcept(USE_STACK_SCRATCH)
	{
		if (rhs.isZeroMag())
		{
			DivRemResult res;
			res.divByZero = true;
			res.exact = false;
			res.remainder = widen<2 * L, 2 * R>();
			if (!isZeroMag())
			{
				res.quotient.setMaxMag();
				res.quotient.bSign = bSign;
				res.saturated = true;
			}
			return res;
		}
		if (isZeroMag())
		{
			DivRemResult res;
			res.exact = true;
			return res;
		}
#ifdef __CUDA_ARCH__
		static_assert(USE_STACK_SCRATCH, "UDecimal device ops require L + R <= UDEC_STACK_LIMIT_TOTAL");
		return divRemImpl(rhs, u_true_type());
#else
		return divRemImpl(rhs, u_integral_constant<bool, USE_STACK_SCRATCH>());
#endif
	}

	[[nodiscard]] UDEC_HD friend bool operator==(const UDecimal& a, const UDecimal& b) noexcept
	{
		return a.bSign == b.bSign && a.cmpMag(b) == 0;
	}
	[[nodiscard]] UDEC_HD friend bool operator!=(const UDecimal& a, const UDecimal& b) noexcept { return !(a == b); }
	[[nodiscard]] UDEC_HD friend bool operator<(const UDecimal& a, const UDecimal& b) noexcept
	{
		if (a.bSign != b.bSign) return a.bSign;
		const int c = a.cmpMag(b);
		return a.bSign ? c > 0 : c < 0;
	}
	[[nodiscard]] UDEC_HD friend bool operator>(const UDecimal& a, const UDecimal& b) noexcept { return b < a; }
	[[nodiscard]] UDEC_HD friend bool operator<=(const UDecimal& a, const UDecimal& b) noexcept { return !(b < a); }
	[[nodiscard]] UDEC_HD friend bool operator>=(const UDecimal& a, const UDecimal& b) noexcept { return !(a < b); }

#ifndef __CUDA_ARCH__
	friend std::ostream& operator<<(std::ostream& os, const UDecimal& v)
	{
		return os << v.toString();
	}
	friend std::istream& operator>>(std::istream& is, UDecimal& v)
	{
		constexpr size_t kMaxTokenLen = (2 * (L + R) + 64 > 4096) ? (2 * (L + R) + 64) : 4096;
		std::istream::sentry sen(is);
		if (!sen) return is;
		std::string s;
		s.reserve(64);
		while (s.size() <= kMaxTokenLen)
		{
			const int ch = is.peek();
			if (ch == std::char_traits<char>::eof()) break;
			const char c = static_cast<char>(ch);
			if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f') break;
			if (s.size() == kMaxTokenLen)
			{
				is.setstate(std::ios_base::failbit);
				return is;
			}
			if (!((c >= '0' && c <= '9') || c == '.' || c == '-' || c == '+'))
			{
				is.setstate(std::ios_base::failbit);
				return is;
			}
			s.push_back(static_cast<char>(is.get()));
		}
		if (s.empty() || !tryParse(s, v)) is.setstate(std::ios_base::failbit);
		return is;
	}
#endif // __CUDA_ARCH__
};

#if !defined(__CUDA_ARCH__)

// ============================================================================
// Runtime CPUID+XGETBV Backend Selector, Opt-In AVX-512 Inline Assembly
// (GCC/Clang) / _mm512_* Intrinsics (MSVC x64), and 16-Wide Batch Kernels
// (folded directly into UDecimal.h for single-header distribution)
// ============================================================================

enum class UDecBackend : int
{
	Auto = 0,
	Scalar = 1,
	Avx512 = 2,
	Avx2 = 3,
	Neon = 4,
	Avx = 5,
	Sse42 = 6
};

struct UDecCpuInfo
{
	bool is_x86_64;
	bool max_leaf_ok;
	bool osxsave;
	bool xcr0_ymm;
	bool xcr0_zmm;
	bool sse41;
	bool sse42;
	bool avx;
	bool avx2;
	bool avx512f;
	bool avx512bw;
	bool avx512vl;
	bool avx512dq;
	bool usable;       // AVX-512F/BW/VL/DQ + OS ZMM state
	bool usable_avx2;  // AVX2 + OS YMM state
	bool usable_avx;   // AVX (1.0) + OS YMM state
	bool usable_sse42; // SSE4.1 + SSE4.2
	bool usable_neon;  // ARM64 NEON (compile-time guaranteed on AArch64)
	uint64_t xcr0;
};

namespace udec_detail {

inline constexpr int32_t UDEC2_MAX_TICK = 99999999;
inline constexpr int32_t UDEC2_MIN_TICK = -99999999;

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
		const uint32_t ecx1 = static_cast<uint32_t>(regs[2]);
		info.sse41   = ((ecx1 & (1u << 19)) != 0u);
		info.sse42   = ((ecx1 & (1u << 20)) != 0u);
		info.osxsave = ((ecx1 & (1u << 27)) != 0u);
		info.avx     = ((ecx1 & (1u << 28)) != 0u);
	}
	if (info.osxsave)
	{
		info.xcr0 = _xgetbv(0);
		info.xcr0_ymm = ((info.xcr0 & 0x06ULL) == 0x06ULL);
		info.xcr0_zmm = ((info.xcr0 & 0xE6ULL) == 0xE6ULL);
	}
	if (info.max_leaf_ok)
	{
		__cpuidex(regs, 7, 0);
		uint32_t ebx = static_cast<uint32_t>(regs[1]);
		info.avx2     = ((ebx & (1u << 5)) != 0u);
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
		info.sse41   = ((ecx & (1u << 19)) != 0u);
		info.sse42   = ((ecx & (1u << 20)) != 0u);
		info.osxsave = ((ecx & (1u << 27)) != 0u);
		info.avx     = ((ecx & (1u << 28)) != 0u);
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
		info.xcr0_ymm = ((info.xcr0 & 0x06ULL) == 0x06ULL);
		info.xcr0_zmm = ((info.xcr0 & 0xE6ULL) == 0xE6ULL);
	}
	if (info.max_leaf_ok)
	{
		__asm__ volatile(
			"cpuid"
			: "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx)
			: "a"(7u), "c"(0u)
		);
		info.avx2     = ((ebx & (1u << 5)) != 0u);
		info.avx512f  = ((ebx & (1u << 16)) != 0u);
		info.avx512dq = ((ebx & (1u << 17)) != 0u);
		info.avx512bw = ((ebx & (1u << 30)) != 0u);
		info.avx512vl = ((ebx & (1u << 31)) != 0u);
	}
#  endif
	info.usable = info.max_leaf_ok && info.osxsave && info.xcr0_zmm &&
		info.avx512f && info.avx512bw && info.avx512vl && info.avx512dq;
	info.usable_avx2 = info.max_leaf_ok && info.osxsave && info.xcr0_ymm && info.avx2;
	info.usable_avx = info.osxsave && info.xcr0_ymm && info.avx;
	info.usable_sse42 = info.sse41 && info.sse42;
#elif defined(__aarch64__) || defined(_M_ARM64)
	info.usable_neon = true;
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
	sg = (t < 0) ? uint8_t{1} : uint8_t{0};
	uint32_t m = static_cast<uint32_t>(t < 0 ? -t : t);
	r1 = static_cast<uint8_t>(m % 100u); m /= 100u;
	r0 = static_cast<uint8_t>(m % 100u); m /= 100u;
	l1 = static_cast<uint8_t>(m % 100u); m /= 100u;
	l0 = static_cast<uint8_t>(m);
}

inline int32_t udec2_add_tick_scalar(int32_t a, int32_t b) noexcept
{
	int64_t s = static_cast<int64_t>(a) + static_cast<int64_t>(b);
	if (s > UDEC2_MAX_TICK) s = UDEC2_MAX_TICK;
	if (s < UDEC2_MIN_TICK) s = UDEC2_MIN_TICK;
	return static_cast<int32_t>(s);
}

inline int32_t udec2_sub_tick_scalar(int32_t a, int32_t b) noexcept
{
	int64_t s = static_cast<int64_t>(a) - static_cast<int64_t>(b);
	if (s > UDEC2_MAX_TICK) s = UDEC2_MAX_TICK;
	if (s < UDEC2_MIN_TICK) s = UDEC2_MIN_TICK;
	return static_cast<int32_t>(s);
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

// clang-format off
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

// 16-wide saturating add in ZMM. Precondition: |a[i]|, |b[i]| <= 99,999,999.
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

// 16-wide saturating subtract in ZMM. Precondition: |a[i]|, |b[i]| <= 99,999,999.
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
	const double c_invsc = 1.0 / 10000.0;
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
		"vcvtqq2pd    %{rn-sae%}, %%zmm3, %%zmm4\n\t"
		"vbroadcastsd %[csd], %%zmm11\n\t"
		"vmulpd       %{rn-sae%}, %%zmm11, %%zmm4, %%zmm4\n\t"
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
		  [csc]"m"(c_scale), [chf]"m"(c_half), [csatp]"m"(c_satp), [csd]"m"(c_invsc)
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

// ---------- AVX-512 Zero-Loss Wide Kernels (AT&T inline asm, GCC/Clang) ----------

// 8-wide base-100 unpack for |t| <= 199,999,998 -> 5 limbs (l0, l1, l2, r0, r1) + sign.
// Exact magic multiplier q = (u * 1374389535ULL) >> 37 (exact up to 999,999,999).
UDEC_AVX512_TARGET
inline void ticks_to_udec32_8_hw(
	const int32_t in[8],
	uint8_t l0[8], uint8_t l1[8], uint8_t l2[8],
	uint8_t r0[8], uint8_t r1[8], uint8_t sg[8]) noexcept
{
	const int64_t c_zero  = 0LL;
	const int64_t c_one   = 1LL;
	const int64_t c_magic = 1374389535LL;
	const int64_t c_100   = 100LL;
	__asm__ volatile(
		"vpmovsxdq    (%[in]), %%zmm0\n\t"
		"vpbroadcastq %[cz], %%zmm9\n\t"
		"vpbroadcastq %[c1], %%zmm10\n\t"
		"vpbroadcastq %[cm], %%zmm11\n\t"
		"vpbroadcastq %[c100], %%zmm12\n\t"
		"vpcmpq       $1, %%zmm9, %%zmm0, %%k1\n\t"
		"vpabsq       %%zmm0, %%zmm0\n\t"
		"vpcmpq       $4, %%zmm9, %%zmm0, %%k2\n\t"
		"kandb        %%k2, %%k1, %%k1\n\t"
		"vmovdqa64    %%zmm9, %%zmm4\n\t"
		"vmovdqa64    %%zmm10, %%zmm4 %{%%k1%}\n\t"
		"vpmovqb      %%zmm4, (%[sg])\n\t"
		"vpmuludq     %%zmm11, %%zmm0, %%zmm1\n\t"
		"vpsrlq       $37, %%zmm1, %%zmm1\n\t"
		"vpmuludq     %%zmm12, %%zmm1, %%zmm2\n\t"
		"vpsubq       %%zmm2, %%zmm0, %%zmm2\n\t"
		"vpmovqb      %%zmm2, (%[r1])\n\t"
		"vmovdqa64    %%zmm1, %%zmm0\n\t"
		"vpmuludq     %%zmm11, %%zmm0, %%zmm1\n\t"
		"vpsrlq       $37, %%zmm1, %%zmm1\n\t"
		"vpmuludq     %%zmm12, %%zmm1, %%zmm2\n\t"
		"vpsubq       %%zmm2, %%zmm0, %%zmm2\n\t"
		"vpmovqb      %%zmm2, (%[r0])\n\t"
		"vmovdqa64    %%zmm1, %%zmm0\n\t"
		"vpmuludq     %%zmm11, %%zmm0, %%zmm1\n\t"
		"vpsrlq       $37, %%zmm1, %%zmm1\n\t"
		"vpmuludq     %%zmm12, %%zmm1, %%zmm2\n\t"
		"vpsubq       %%zmm2, %%zmm0, %%zmm2\n\t"
		"vpmovqb      %%zmm2, (%[l2])\n\t"
		"vmovdqa64    %%zmm1, %%zmm0\n\t"
		"vpmuludq     %%zmm11, %%zmm0, %%zmm1\n\t"
		"vpsrlq       $37, %%zmm1, %%zmm1\n\t"
		"vpmuludq     %%zmm12, %%zmm1, %%zmm2\n\t"
		"vpsubq       %%zmm2, %%zmm0, %%zmm2\n\t"
		"vpmovqb      %%zmm2, (%[l1])\n\t"
		"vpmovqb      %%zmm1, (%[l0])\n\t"
		:
		: [in]"r"(in), [l0]"r"(l0), [l1]"r"(l1), [l2]"r"(l2),
		  [r0]"r"(r0), [r1]"r"(r1), [sg]"r"(sg),
		  [cz]"m"(c_zero), [c1]"m"(c_one), [cm]"m"(c_magic), [c100]"m"(c_100)
		: "zmm0","zmm1","zmm2","zmm4","zmm9","zmm10","zmm11","zmm12","k1","k2","memory"
	);
}

UDEC_AVX512_TARGET
inline void ticks_to_udec32_16_hw(
	const int32_t in[16],
	uint8_t l0[16], uint8_t l1[16], uint8_t l2[16],
	uint8_t r0[16], uint8_t r1[16], uint8_t sg[16]) noexcept
{
	ticks_to_udec32_8_hw(in, l0, l1, l2, r0, r1, sg);
	ticks_to_udec32_8_hw(in + 8, l0 + 8, l1 + 8, l2 + 8, r0 + 8, r1 + 8, sg + 8);
}

UDEC_AVX512_TARGET
inline void udec2_add_wide_16_hw(const int32_t a[16], const int32_t b[16], int32_t out[16]) noexcept
{
	__asm__ volatile(
		"vmovdqu32    (%[a]), %%zmm0\n\t"
		"vpaddd       (%[b]), %%zmm0, %%zmm0\n\t"
		"vmovdqu32    %%zmm0, (%[out])\n\t"
		:
		: [a]"r"(a), [b]"r"(b), [out]"r"(out)
		: "zmm0","memory"
	);
}

UDEC_AVX512_TARGET
inline void udec2_sub_wide_16_hw(const int32_t a[16], const int32_t b[16], int32_t out[16]) noexcept
{
	__asm__ volatile(
		"vmovdqu32    (%[a]), %%zmm0\n\t"
		"vpsubd       (%[b]), %%zmm0, %%zmm0\n\t"
		"vmovdqu32    %%zmm0, (%[out])\n\t"
		:
		: [a]"r"(a), [b]"r"(b), [out]"r"(out)
		: "zmm0","memory"
	);
}

UDEC_AVX512_TARGET
inline void udec2_mul_ticks64_8_hw(const int32_t a[8], const int32_t b[8], int64_t out[8]) noexcept
{
	const int64_t c_zero = 0LL;
	__asm__ volatile(
		"vpmovsxdq    (%[a]), %%zmm0\n\t"
		"vpmovsxdq    (%[b]), %%zmm1\n\t"
		"vpbroadcastq %[cz], %%zmm9\n\t"
		"vpxorq       %%zmm1, %%zmm0, %%zmm2\n\t"
		"vpcmpq       $1, %%zmm9, %%zmm2, %%k1\n\t"
		"vpabsq       %%zmm0, %%zmm0\n\t"
		"vpabsq       %%zmm1, %%zmm1\n\t"
		"vpmuludq     %%zmm1, %%zmm0, %%zmm3\n\t"
		"vpsubq       %%zmm3, %%zmm9, %%zmm3 %{%%k1%}\n\t"
		"vmovdqu64    %%zmm3, (%[out])\n\t"
		:
		: [a]"r"(a), [b]"r"(b), [out]"r"(out), [cz]"m"(c_zero)
		: "zmm0","zmm1","zmm2","zmm3","zmm9","k1","memory"
	);
}

UDEC_AVX512_TARGET
inline void udec2_mul_ticks64_16_hw(const int32_t a[16], const int32_t b[16], int64_t out[16]) noexcept
{
	udec2_mul_ticks64_8_hw(a, b, out);
	udec2_mul_ticks64_8_hw(a + 8, b + 8, out + 8);
}

UDEC_AVX512_TARGET
inline void udec2_mul_wide_8_hw(
	const int32_t a[8], const int32_t b[8],
	int32_t outHi[8], int32_t outLo[8], uint8_t outSg[8]) noexcept
{
	const int64_t c_zero  = 0LL;
	const int64_t c_one   = 1LL;
	const int64_t c_sc8   = 100000000LL;
	const double  c_inv8d = 1.0 / 100000000.0;
	__asm__ volatile(
		"vpmovsxdq    (%[a]), %%zmm0\n\t"
		"vpmovsxdq    (%[b]), %%zmm1\n\t"
		"vpbroadcastq %[cz], %%zmm9\n\t"
		"vpbroadcastq %[c1], %%zmm13\n\t"
		"vpbroadcastq %[csc8], %%zmm12\n\t"
		"vpxorq       %%zmm1, %%zmm0, %%zmm2\n\t"
		"vpcmpq       $1, %%zmm9, %%zmm2, %%k3\n\t"
		"vpabsq       %%zmm0, %%zmm0\n\t"
		"vpabsq       %%zmm1, %%zmm1\n\t"
		"vpmuludq     %%zmm1, %%zmm0, %%zmm3\n\t"
		"vpcmpq       $4, %%zmm9, %%zmm3, %%k2\n\t"
		"kandb        %%k2, %%k3, %%k3\n\t"
		"vmovdqa64    %%zmm9, %%zmm7\n\t"
		"vmovdqa64    %%zmm13, %%zmm7 %{%%k3%}\n\t"
		"vpmovqb      %%zmm7, (%[sg])\n\t"
		"vcvtqq2pd    %{rn-sae%}, %%zmm3, %%zmm4\n\t"
		"vbroadcastsd %[csc8d], %%zmm11\n\t"
		"vmulpd       %{rn-sae%}, %%zmm11, %%zmm4, %%zmm4\n\t"
		"vcvttpd2uqq  %%zmm4, %%zmm5\n\t"
		"vpmuludq     %%zmm12, %%zmm5, %%zmm6\n\t"
		"vpsubq       %%zmm6, %%zmm3, %%zmm6\n\t"
		"vpcmpq       $1, %%zmm9, %%zmm6, %%k1\n\t"
		"vpsubq       %%zmm13, %%zmm5, %%zmm5 %{%%k1%}\n\t"
		"vpaddq       %%zmm12, %%zmm6, %%zmm6 %{%%k1%}\n\t"
		"vpcmpq       $5, %%zmm12, %%zmm6, %%k1\n\t"
		"vpaddq       %%zmm13, %%zmm5, %%zmm5 %{%%k1%}\n\t"
		"vpsubq       %%zmm12, %%zmm6, %%zmm6 %{%%k1%}\n\t"
		"vpmovqd      %%zmm5, (%[hi])\n\t"
		"vpmovqd      %%zmm6, (%[lo])\n\t"
		:
		: [a]"r"(a), [b]"r"(b), [hi]"r"(outHi), [lo]"r"(outLo), [sg]"r"(outSg),
		  [cz]"m"(c_zero), [c1]"m"(c_one), [csc8]"m"(c_sc8), [csc8d]"m"(c_inv8d)
		: "zmm0","zmm1","zmm2","zmm3","zmm4","zmm5","zmm6","zmm7",
		  "zmm9","zmm11","zmm12","zmm13","k1","k2","k3","memory"
	);
}

UDEC_AVX512_TARGET
inline void udec2_mul_wide_16_hw(
	const int32_t a[16], const int32_t b[16],
	int32_t outHi[16], int32_t outLo[16], uint8_t outSg[16]) noexcept
{
	udec2_mul_wide_8_hw(a, b, outHi, outLo, outSg);
	udec2_mul_wide_8_hw(a + 8, b + 8, outHi + 8, outLo + 8, outSg + 8);
}

UDEC_AVX512_TARGET
inline void udec2_div_rem_8_hw(
	const int32_t a[8], const int32_t b[8],
	int32_t outQ[8], int32_t outR[8],
	uint8_t outExact[8], uint8_t outSat[8], uint8_t outDbz[8]) noexcept
{
	const int64_t c_zero  = 0LL;
	const int64_t c_one   = 1LL;
	const int64_t c_max   = UDEC2_MAX_TICK;
	const int64_t c_min   = UDEC2_MIN_TICK;
	const int64_t c_scale = 10000LL;
	const int64_t c_lim   = 100000000LL;
	__asm__ volatile(
		"vpmovsxdq    (%[a]), %%zmm0\n\t"
		"vpmovsxdq    (%[b]), %%zmm1\n\t"
		"vpbroadcastq %[cz], %%zmm9\n\t"
		"vpbroadcastq %[c1], %%zmm13\n\t"
		"vpbroadcastq %[cmax], %%zmm14\n\t"
		"vpbroadcastq %[cmin], %%zmm15\n\t"
		"vpbroadcastq %[csc], %%zmm12\n\t"
		"vpbroadcastq %[clim], %%zmm11\n\t"
		"vpcmpq       $0, %%zmm9, %%zmm1, %%k5\n\t"
		"vpcmpq       $0, %%zmm9, %%zmm0, %%k6\n\t"
		"vpcmpq       $1, %%zmm9, %%zmm0, %%k7\n\t"
		"vpxorq       %%zmm1, %%zmm0, %%zmm2\n\t"
		"vpcmpq       $1, %%zmm9, %%zmm2, %%k3\n\t"
		"vpabsq       %%zmm0, %%zmm0\n\t"
		"vpabsq       %%zmm1, %%zmm1\n\t"
		"vmovdqa64    %%zmm13, %%zmm1 %{%%k5%}\n\t"
		"vpmuludq     %%zmm12, %%zmm1, %%zmm4\n\t"
		"vpcmpuq      $5, %%zmm4, %%zmm0, %%k4\n\t"
		"vpmuludq     %%zmm12, %%zmm0, %%zmm3\n\t"
		"vmovdqa64    %%zmm9, %%zmm3 %{%%k4%}\n\t"
		"vcvtqq2pd    %%zmm3, %%zmm4\n\t"
		"vcvtqq2pd    %%zmm1, %%zmm6\n\t"
		"vdivpd       %%zmm6, %%zmm4, %%zmm4\n\t"
		"vcvttpd2uqq  %%zmm4, %%zmm5\n\t"
		"vpmuludq     %%zmm1, %%zmm5, %%zmm6\n\t"
		"vpsubq       %%zmm6, %%zmm3, %%zmm6\n\t"
		"vpcmpq       $1, %%zmm9, %%zmm6, %%k1\n\t"
		"vpsubq       %%zmm13, %%zmm5, %%zmm5 %{%%k1%}\n\t"
		"vpaddq       %%zmm1, %%zmm6, %%zmm6 %{%%k1%}\n\t"
		"vpcmpq       $5, %%zmm1, %%zmm6, %%k1\n\t"
		"vpaddq       %%zmm13, %%zmm5, %%zmm5 %{%%k1%}\n\t"
		"vpsubq       %%zmm1, %%zmm6, %%zmm6 %{%%k1%}\n\t"
		"vpcmpuq      $5, %%zmm11, %%zmm5, %%k1\n\t"
		"korb         %%k1, %%k4, %%k4\n\t"
		"kandnb       %%k4, %%k5, %%k2\n\t"
		"kandnb       %%k5, %%k6, %%k1\n\t"
		"korb         %%k1, %%k2, %%k2\n\t"
		"vmovdqa64    %%zmm9, %%zmm7\n\t"
		"vmovdqa64    %%zmm13, %%zmm7 %{%%k5%}\n\t"
		"vpmovqb      %%zmm7, (%[dbz])\n\t"
		"vmovdqa64    %%zmm9, %%zmm7\n\t"
		"vmovdqa64    %%zmm13, %%zmm7 %{%%k2%}\n\t"
		"vpmovqb      %%zmm7, (%[sat])\n\t"
		"vpcmpq       $0, %%zmm9, %%zmm6, %%k1\n\t"
		"kandnb       %%k1, %%k5, %%k1\n\t"
		"kandnb       %%k1, %%k2, %%k1\n\t"
		"vmovdqa64    %%zmm9, %%zmm7\n\t"
		"vmovdqa64    %%zmm13, %%zmm7 %{%%k1%}\n\t"
		"vpmovqb      %%zmm7, (%[ex])\n\t"
		"vmovdqa64    %%zmm14, %%zmm5 %{%%k4%}\n\t"
		"vpsubq       %%zmm5, %%zmm9, %%zmm5 %{%%k3%}\n\t"
		"vmovdqa64    %%zmm14, %%zmm5 %{%%k5%}\n\t"
		"kandb        %%k5, %%k7, %%k1\n\t"
		"vmovdqa64    %%zmm15, %%zmm5 %{%%k1%}\n\t"
		"kandb        %%k5, %%k6, %%k1\n\t"
		"vmovdqa64    %%zmm9, %%zmm5 %{%%k1%}\n\t"
		"vpmovqd      %%zmm5, (%[outq])\n\t"
		"vmovdqa64    %%zmm9, %%zmm6 %{%%k4%}\n\t"
		"vmovdqa64    %%zmm0, %%zmm6 %{%%k5%}\n\t"
		"vpsubq       %%zmm6, %%zmm9, %%zmm6 %{%%k7%}\n\t"
		"vpmovqd      %%zmm6, (%[outr])\n\t"
		:
		: [a]"r"(a), [b]"r"(b), [outq]"r"(outQ), [outr]"r"(outR),
		  [ex]"r"(outExact), [sat]"r"(outSat), [dbz]"r"(outDbz),
		  [cz]"m"(c_zero), [c1]"m"(c_one), [cmax]"m"(c_max), [cmin]"m"(c_min),
		  [csc]"m"(c_scale), [clim]"m"(c_lim)
		: "zmm0","zmm1","zmm2","zmm3","zmm4","zmm5","zmm6","zmm7",
		  "zmm9","zmm11","zmm12","zmm13","zmm14","zmm15",
		  "k1","k2","k3","k4","k5","k6","k7","memory"
	);
}

UDEC_AVX512_TARGET
inline void udec2_div_rem_16_hw(
	const int32_t a[16], const int32_t b[16],
	int32_t outQ[16], int32_t outR[16],
	uint8_t outExact[16], uint8_t outSat[16], uint8_t outDbz[16]) noexcept
{
	udec2_div_rem_8_hw(a, b, outQ, outR, outExact, outSat, outDbz);
	udec2_div_rem_8_hw(a + 8, b + 8, outQ + 8, outR + 8, outExact + 8, outSat + 8, outDbz + 8);
}

// clang-format on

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

// Precondition: |a[i]|, |b[i]| <= 99,999,999.
__declspec(noinline) inline void udec2_add_16_hw(const int32_t a[16], const int32_t b[16], int32_t out[16]) noexcept
{
	__m512i s = _mm512_add_epi32(_mm512_loadu_si512(a), _mm512_loadu_si512(b));
	s = _mm512_min_epi32(s, _mm512_set1_epi32(UDEC2_MAX_TICK));
	s = _mm512_max_epi32(s, _mm512_set1_epi32(UDEC2_MIN_TICK));
	_mm512_storeu_si512(out, s);
}

// Precondition: |a[i]|, |b[i]| <= 99,999,999.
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
	__m512i q = _mm512_cvttpd_epu64(_mm512_div_round_pd(_mm512_cvt_roundepi64_pd(p, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), _mm512_set1_pd(10000.0), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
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
	__m512i q = _mm512_cvttpd_epu64(_mm512_div_round_pd(_mm512_cvt_roundepi64_pd(num, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), _mm512_cvt_roundepi64_pd(vb, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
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

// ---------- AVX-512 Zero-Loss Wide Kernels (MSVC x64 intrinsics, noinline) ----------

__declspec(noinline) inline void ticks_to_udec32_8_hw(
	const int32_t in[8],
	uint8_t l0[8], uint8_t l1[8], uint8_t l2[8],
	uint8_t r0[8], uint8_t r1[8], uint8_t sg[8]) noexcept
{
	const __m512i vz = _mm512_setzero_si512();
	const __m512i v1 = _mm512_set1_epi64(1);
	const __m512i vm = _mm512_set1_epi64(1374389535LL);
	const __m512i v100 = _mm512_set1_epi64(100);
	__m512i v = _mm512_cvtepi32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in)));
	__mmask8 kneg = _mm512_cmplt_epi64_mask(v, vz);
	v = _mm512_abs_epi64(v);
	__mmask8 knz = _mm512_cmpneq_epi64_mask(v, vz);
	__mmask8 ks = static_cast<__mmask8>(kneg & knz);
	alignas(64) uint64_t tmp[8];
	_mm512_store_si512(tmp, _mm512_mask_mov_epi64(vz, ks, v1));
	for (int k = 0; k < 8; ++k) sg[k] = static_cast<uint8_t>(tmp[k]);
	auto step = [&](uint8_t dst[8]) {
		__m512i q = _mm512_srli_epi64(_mm512_mul_epu32(v, vm), 37);
		__m512i r = _mm512_sub_epi64(v, _mm512_mul_epu32(q, v100));
		_mm512_store_si512(tmp, r);
		for (int k = 0; k < 8; ++k) dst[k] = static_cast<uint8_t>(tmp[k]);
		v = q;
	};
	step(r1); step(r0); step(l2); step(l1);
	_mm512_store_si512(tmp, v);
	for (int k = 0; k < 8; ++k) l0[k] = static_cast<uint8_t>(tmp[k]);
}

inline void ticks_to_udec32_16_hw(
	const int32_t in[16],
	uint8_t l0[16], uint8_t l1[16], uint8_t l2[16],
	uint8_t r0[16], uint8_t r1[16], uint8_t sg[16]) noexcept
{
	ticks_to_udec32_8_hw(in, l0, l1, l2, r0, r1, sg);
	ticks_to_udec32_8_hw(in + 8, l0 + 8, l1 + 8, l2 + 8, r0 + 8, r1 + 8, sg + 8);
}

__declspec(noinline) inline void udec2_add_wide_16_hw(const int32_t a[16], const int32_t b[16], int32_t out[16]) noexcept
{
	__m512i va = _mm512_loadu_si512(a);
	__m512i vb = _mm512_loadu_si512(b);
	_mm512_storeu_si512(out, _mm512_add_epi32(va, vb));
}

__declspec(noinline) inline void udec2_sub_wide_16_hw(const int32_t a[16], const int32_t b[16], int32_t out[16]) noexcept
{
	__m512i va = _mm512_loadu_si512(a);
	__m512i vb = _mm512_loadu_si512(b);
	_mm512_storeu_si512(out, _mm512_sub_epi32(va, vb));
}

__declspec(noinline) inline void udec2_mul_ticks64_8_hw(const int32_t a[8], const int32_t b[8], int64_t out[8]) noexcept
{
	const __m512i vz = _mm512_setzero_si512();
	__m512i va = _mm512_cvtepi32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a)));
	__m512i vb = _mm512_cvtepi32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b)));
	__mmask8 kneg = _mm512_cmplt_epi64_mask(_mm512_xor_si512(va, vb), vz);
	__m512i p = _mm512_mul_epu32(_mm512_abs_epi64(va), _mm512_abs_epi64(vb));
	p = _mm512_mask_sub_epi64(p, kneg, vz, p);
	_mm512_storeu_si512(out, p);
}

inline void udec2_mul_ticks64_16_hw(const int32_t a[16], const int32_t b[16], int64_t out[16]) noexcept
{
	udec2_mul_ticks64_8_hw(a, b, out);
	udec2_mul_ticks64_8_hw(a + 8, b + 8, out + 8);
}

__declspec(noinline) inline void udec2_mul_wide_8_hw(
	const int32_t a[8], const int32_t b[8],
	int32_t outHi[8], int32_t outLo[8], uint8_t outSg[8]) noexcept
{
	const __m512i vz = _mm512_setzero_si512();
	const __m512i v1 = _mm512_set1_epi64(1);
	const __m512i vsc8 = _mm512_set1_epi64(100000000LL);
	const __m512d vsc8d = _mm512_set1_pd(100000000.0);
	__m512i va = _mm512_cvtepi32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a)));
	__m512i vb = _mm512_cvtepi32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b)));
	__mmask8 kneg = _mm512_cmplt_epi64_mask(_mm512_xor_si512(va, vb), vz);
	__m512i p = _mm512_mul_epu32(_mm512_abs_epi64(va), _mm512_abs_epi64(vb));
	__mmask8 knz = _mm512_cmpneq_epi64_mask(p, vz);
	__mmask8 ks = static_cast<__mmask8>(kneg & knz);
	alignas(64) uint64_t tmp[8];
	_mm512_store_si512(tmp, _mm512_mask_mov_epi64(vz, ks, v1));
	for (int k = 0; k < 8; ++k) outSg[k] = static_cast<uint8_t>(tmp[k]);
	__m512i q = _mm512_cvttpd_epu64(_mm512_div_round_pd(_mm512_cvt_roundepi64_pd(p, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), vsc8d, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
	__m512i rem = _mm512_sub_epi64(p, _mm512_mul_epu32(q, vsc8));
	__mmask8 klo = _mm512_cmplt_epi64_mask(rem, vz);
	q = _mm512_mask_sub_epi64(q, klo, q, v1);
	rem = _mm512_mask_add_epi64(rem, klo, rem, vsc8);
	__mmask8 khi = _mm512_cmpge_epi64_mask(rem, vsc8);
	q = _mm512_mask_add_epi64(q, khi, q, v1);
	rem = _mm512_mask_sub_epi64(rem, khi, rem, vsc8);
	_mm256_storeu_si256(reinterpret_cast<__m256i*>(outHi), _mm512_cvtepi64_epi32(q));
	_mm256_storeu_si256(reinterpret_cast<__m256i*>(outLo), _mm512_cvtepi64_epi32(rem));
}

inline void udec2_mul_wide_16_hw(
	const int32_t a[16], const int32_t b[16],
	int32_t outHi[16], int32_t outLo[16], uint8_t outSg[16]) noexcept
{
	udec2_mul_wide_8_hw(a, b, outHi, outLo, outSg);
	udec2_mul_wide_8_hw(a + 8, b + 8, outHi + 8, outLo + 8, outSg + 8);
}

__declspec(noinline) inline void udec2_div_rem_8_hw(
	const int32_t a[8], const int32_t b[8],
	int32_t outQ[8], int32_t outR[8],
	uint8_t outExact[8], uint8_t outSat[8], uint8_t outDbz[8]) noexcept
{
	const __m512i vz = _mm512_setzero_si512();
	const __m512i v1 = _mm512_set1_epi64(1);
	const __m512i vmax = _mm512_set1_epi64(UDEC2_MAX_TICK);
	const __m512i vmin = _mm512_set1_epi64(UDEC2_MIN_TICK);
	const __m512i vsc = _mm512_set1_epi64(10000);
	const __m512i vlim = _mm512_set1_epi64(100000000LL);
	__m512i va = _mm512_cvtepi32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a)));
	__m512i vb = _mm512_cvtepi32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b)));
	__mmask8 kbz = _mm512_cmpeq_epi64_mask(vb, vz);
	__mmask8 kaz = _mm512_cmpeq_epi64_mask(va, vz);
	__mmask8 kan = _mm512_cmplt_epi64_mask(va, vz);
	__mmask8 kneg = _mm512_cmplt_epi64_mask(_mm512_xor_si512(va, vb), vz);
	va = _mm512_abs_epi64(va);
	vb = _mm512_mask_mov_epi64(_mm512_abs_epi64(vb), kbz, v1);
	__mmask8 kovf = _mm512_cmpge_epu64_mask(va, _mm512_mul_epu32(vb, vsc));
	__m512i num = _mm512_mask_mov_epi64(_mm512_mul_epu32(va, vsc), kovf, vz);
	__m512i q = _mm512_cvttpd_epu64(_mm512_div_round_pd(_mm512_cvt_roundepi64_pd(num, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), _mm512_cvt_roundepi64_pd(vb, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
	__m512i rem = _mm512_sub_epi64(num, _mm512_mul_epu32(vb, q));
	__mmask8 klo = _mm512_cmplt_epi64_mask(rem, vz);
	q = _mm512_mask_sub_epi64(q, klo, q, v1);
	rem = _mm512_mask_add_epi64(rem, klo, rem, vb);
	__mmask8 khi = _mm512_cmpge_epi64_mask(rem, vb);
	q = _mm512_mask_add_epi64(q, khi, q, v1);
	rem = _mm512_mask_sub_epi64(rem, khi, rem, vb);
	kovf = static_cast<__mmask8>(kovf | _mm512_cmpge_epu64_mask(q, vlim));
	__mmask8 ksat = static_cast<__mmask8>((kovf & static_cast<__mmask8>(~kbz)) | (kbz & static_cast<__mmask8>(~kaz)));
	__mmask8 kex = static_cast<__mmask8>(_mm512_cmpeq_epi64_mask(rem, vz) & static_cast<__mmask8>(~kbz) & static_cast<__mmask8>(~ksat));
	alignas(64) uint64_t tmp[8];
	_mm512_store_si512(tmp, _mm512_mask_mov_epi64(vz, kbz, v1));
	for (int k = 0; k < 8; ++k) outDbz[k] = static_cast<uint8_t>(tmp[k]);
	_mm512_store_si512(tmp, _mm512_mask_mov_epi64(vz, ksat, v1));
	for (int k = 0; k < 8; ++k) outSat[k] = static_cast<uint8_t>(tmp[k]);
	_mm512_store_si512(tmp, _mm512_mask_mov_epi64(vz, kex, v1));
	for (int k = 0; k < 8; ++k) outExact[k] = static_cast<uint8_t>(tmp[k]);
	q = _mm512_mask_mov_epi64(q, kovf, vmax);
	q = _mm512_mask_sub_epi64(q, kneg, vz, q);
	q = _mm512_mask_mov_epi64(q, kbz, vmax);
	q = _mm512_mask_mov_epi64(q, static_cast<__mmask8>(kbz & kan), vmin);
	q = _mm512_mask_mov_epi64(q, static_cast<__mmask8>(kbz & kaz), vz);
	_mm256_storeu_si256(reinterpret_cast<__m256i*>(outQ), _mm512_cvtepi64_epi32(q));
	rem = _mm512_mask_mov_epi64(rem, kovf, vz);
	rem = _mm512_mask_mov_epi64(rem, kbz, va);
	rem = _mm512_mask_sub_epi64(rem, kan, vz, rem);
	_mm256_storeu_si256(reinterpret_cast<__m256i*>(outR), _mm512_cvtepi64_epi32(rem));
}

inline void udec2_div_rem_16_hw(
	const int32_t a[16], const int32_t b[16],
	int32_t outQ[16], int32_t outR[16],
	uint8_t outExact[16], uint8_t outSat[16], uint8_t outDbz[16]) noexcept
{
	udec2_div_rem_8_hw(a, b, outQ, outR, outExact, outSat, outDbz);
	udec2_div_rem_8_hw(a + 8, b + 8, outQ + 8, outR + 8, outExact + 8, outSat + 8, outDbz + 8);
}

#else
#  define UDEC_HAS_AVX512_IMPL 0
#  define UDEC_AVX512_IMPL_NAME "scalar-only (default; define UDEC_ENABLE_AVX512 on x86-64 to enable)"
#endif

// ---------- Runtime-Gated AVX2 (8-wide) & ARM64 NEON (4-wide) Batch Kernels ----------
#if (defined(UDEC_ENABLE_AVX2) || defined(UDEC_ENABLE_AVX512)) && (defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)) && !defined(__CUDA_ARCH__)
#  define UDEC_HAS_AVX2_IMPL 1
#  if defined(_MSC_VER)
#    define UDEC_AVX2_ATTR __declspec(noinline)
#  elif defined(__GNUC__) || defined(__clang__)
#    define UDEC_AVX2_ATTR __attribute__((target("avx2"), noinline))
#  else
#    define UDEC_AVX2_ATTR
#  endif

// Precondition: |a[i]|, |b[i]| <= 99,999,999.
UDEC_AVX2_ATTR
inline void udec2_add_8_avx2_hw(const int32_t a[8], const int32_t b[8], int32_t out[8]) noexcept
{
	const __m256i vmax = _mm256_set1_epi32(UDEC2_MAX_TICK);
	const __m256i vmin = _mm256_set1_epi32(UDEC2_MIN_TICK);
	const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
	const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b));
	__m256i s = _mm256_add_epi32(va, vb);
	s = _mm256_min_epi32(s, vmax);
	s = _mm256_max_epi32(s, vmin);
	_mm256_storeu_si256(reinterpret_cast<__m256i*>(out), s);
}

// Precondition: |a[i]|, |b[i]| <= 99,999,999.
UDEC_AVX2_ATTR
inline void udec2_sub_8_avx2_hw(const int32_t a[8], const int32_t b[8], int32_t out[8]) noexcept
{
	const __m256i vmax = _mm256_set1_epi32(UDEC2_MAX_TICK);
	const __m256i vmin = _mm256_set1_epi32(UDEC2_MIN_TICK);
	const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
	const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b));
	__m256i s = _mm256_sub_epi32(va, vb);
	s = _mm256_min_epi32(s, vmax);
	s = _mm256_max_epi32(s, vmin);
	_mm256_storeu_si256(reinterpret_cast<__m256i*>(out), s);
}

UDEC_AVX2_ATTR
inline void udec2_mul_ticks64_8_avx2_hw(const int32_t a[8], const int32_t b[8], int64_t out[8]) noexcept
{
	const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
	const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b));
	// Process low 4 lanes then high 4 lanes as exact signed 64-bit products.
	const __m256i lo_a = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(va));
	const __m256i lo_b = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(vb));
	const __m256i hi_a = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(va, 1));
	const __m256i hi_b = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(vb, 1));
	_mm256_storeu_si256(reinterpret_cast<__m256i*>(out), _mm256_mul_epi32(lo_a, lo_b));
	_mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 4), _mm256_mul_epi32(hi_a, hi_b));
}

UDEC_AVX2_ATTR
inline void udec2_mul_8_avx2_hw(const int32_t a[8], const int32_t b[8], int32_t out[8]) noexcept
{
	// Bit-exact RNE base-10000 division via exact 64-bit products computed on YMM.
	alignas(32) int64_t p[8];
	udec2_mul_ticks64_8_avx2_hw(a, b, p);
	for (int k = 0; k < 8; ++k)
	{
		const bool neg = (p[k] < 0);
		const uint64_t mag = neg ? (0ULL - static_cast<uint64_t>(p[k])) : static_cast<uint64_t>(p[k]);
		uint64_t q = mag / 10000ULL;
		const uint64_t r = mag % 10000ULL;
		if (r > 5000ULL || (r == 5000ULL && ((q & 1ULL) != 0ULL))) ++q;
		if (q > static_cast<uint64_t>(UDEC2_MAX_TICK)) q = static_cast<uint64_t>(UDEC2_MAX_TICK);
		const int32_t sq = static_cast<int32_t>(q);
		out[k] = (neg && sq != 0) ? -sq : sq;
	}
}

UDEC_AVX2_ATTR
inline void udec2_div_8_avx2_hw(const int32_t a[8], const int32_t b[8], int32_t out[8]) noexcept
{
	for (int k = 0; k < 8; ++k) out[k] = udec2_div_tick_scalar(a[k], b[k]);
}

#  undef UDEC_AVX2_ATTR
#else
#  define UDEC_HAS_AVX2_IMPL 0
#endif

// ---------- Runtime-Gated AVX (1.0) (256-bit FP / 128-bit VEX) Batch Kernels ----------
#if (defined(UDEC_ENABLE_AVX) || defined(__AVX__)) && (defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)) && !defined(__CUDA_ARCH__)
#  define UDEC_HAS_AVX_IMPL 1
#  if defined(_MSC_VER)
#    define UDEC_AVX_ATTR __declspec(noinline)
#  elif defined(__GNUC__) || defined(__clang__)
#    define UDEC_AVX_ATTR __attribute__((target("avx"), noinline))
#  else
#    define UDEC_AVX_ATTR
#  endif

UDEC_AVX_ATTR
inline void udec2_to_ticks_4_avx_hw(
	const uint8_t l0[4], const uint8_t l1[4],
	const uint8_t r0[4], const uint8_t r1[4],
	const uint8_t sg[4], int32_t out[4]) noexcept
{
#  if defined(__GNUC__) || defined(__clang__)
	alignas(16) static constexpr int32_t c100[4] = { 100, 100, 100, 100 };
	__asm__ volatile(
		"vpmovzxbd (%[l0]), %%xmm0\n\t"
		"vpmovzxbd (%[l1]), %%xmm1\n\t"
		"vpmovzxbd (%[r0]), %%xmm2\n\t"
		"vpmovzxbd (%[r1]), %%xmm3\n\t"
		"vmovdqa   (%[c100]), %%xmm4\n\t"
		"vpmulld   %%xmm4, %%xmm0, %%xmm0\n\t"
		"vpaddd    %%xmm1, %%xmm0, %%xmm0\n\t"
		"vpmulld   %%xmm4, %%xmm0, %%xmm0\n\t"
		"vpaddd    %%xmm2, %%xmm0, %%xmm0\n\t"
		"vpmulld   %%xmm4, %%xmm0, %%xmm0\n\t"
		"vpaddd    %%xmm3, %%xmm0, %%xmm0\n\t"
		"vpmovzxbd (%[sg]), %%xmm5\n\t"
		"vpxor     %%xmm6, %%xmm6, %%xmm6\n\t"
		"vpcmpgtd  %%xmm6, %%xmm5, %%xmm5\n\t"
		"vpsubd    %%xmm0, %%xmm6, %%xmm7\n\t"
		"vpblendvb %%xmm5, %%xmm7, %%xmm0, %%xmm0\n\t"
		"vmovdqu   %%xmm0, (%[out])\n\t"
		:
		: [l0] "r"(l0), [l1] "r"(l1), [r0] "r"(r0), [r1] "r"(r1),
		  [sg] "r"(sg), [c100] "r"(c100), [out] "r"(out)
		: "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "memory"
	);
#  else
	const __m128i vc100 = _mm_set1_epi32(100);
	__m128i m = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(*reinterpret_cast<const int*>(l0)));
	m = _mm_add_epi32(_mm_mullo_epi32(m, vc100), _mm_cvtepu8_epi32(_mm_cvtsi32_si128(*reinterpret_cast<const int*>(l1))));
	m = _mm_add_epi32(_mm_mullo_epi32(m, vc100), _mm_cvtepu8_epi32(_mm_cvtsi32_si128(*reinterpret_cast<const int*>(r0))));
	m = _mm_add_epi32(_mm_mullo_epi32(m, vc100), _mm_cvtepu8_epi32(_mm_cvtsi32_si128(*reinterpret_cast<const int*>(r1))));
	const __m128i vz = _mm_setzero_si128();
	const __m128i sgn = _mm_cmpgt_epi32(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(*reinterpret_cast<const int*>(sg))), vz);
	const __m128i neg = _mm_sub_epi32(vz, m);
	_mm_storeu_si128(reinterpret_cast<__m128i*>(out), _mm_blendv_epi8(m, neg, sgn));
#  endif
}

// Precondition: |a[i]|, |b[i]| <= 99,999,999.
UDEC_AVX_ATTR
inline void udec2_add_4_avx_hw(const int32_t a[4], const int32_t b[4], int32_t out[4]) noexcept
{
#  if defined(__GNUC__) || defined(__clang__)
	alignas(16) static constexpr int32_t vmax[4] = { UDEC2_MAX_TICK, UDEC2_MAX_TICK, UDEC2_MAX_TICK, UDEC2_MAX_TICK };
	alignas(16) static constexpr int32_t vmin[4] = { UDEC2_MIN_TICK, UDEC2_MIN_TICK, UDEC2_MIN_TICK, UDEC2_MIN_TICK };
	__asm__ volatile(
		"vmovdqu (%[a]), %%xmm0\n\t"
		"vpaddd  (%[b]), %%xmm0, %%xmm0\n\t"
		"vpminsd (%[hi]), %%xmm0, %%xmm0\n\t"
		"vpmaxsd (%[lo]), %%xmm0, %%xmm0\n\t"
		"vmovdqu %%xmm0, (%[out])\n\t"
		:
		: [a] "r"(a), [b] "r"(b), [hi] "r"(vmax), [lo] "r"(vmin), [out] "r"(out)
		: "xmm0", "memory"
	);
#  else
	const __m128i vmax = _mm_set1_epi32(UDEC2_MAX_TICK);
	const __m128i vmin = _mm_set1_epi32(UDEC2_MIN_TICK);
	__m128i s = _mm_add_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a)),
	                          _mm_loadu_si128(reinterpret_cast<const __m128i*>(b)));
	s = _mm_max_epi32(_mm_min_epi32(s, vmax), vmin);
	_mm_storeu_si128(reinterpret_cast<__m128i*>(out), s);
#  endif
}

// Precondition: |a[i]|, |b[i]| <= 99,999,999.
UDEC_AVX_ATTR
inline void udec2_sub_4_avx_hw(const int32_t a[4], const int32_t b[4], int32_t out[4]) noexcept
{
#  if defined(__GNUC__) || defined(__clang__)
	alignas(16) static constexpr int32_t vmax[4] = { UDEC2_MAX_TICK, UDEC2_MAX_TICK, UDEC2_MAX_TICK, UDEC2_MAX_TICK };
	alignas(16) static constexpr int32_t vmin[4] = { UDEC2_MIN_TICK, UDEC2_MIN_TICK, UDEC2_MIN_TICK, UDEC2_MIN_TICK };
	__asm__ volatile(
		"vmovdqu (%[a]), %%xmm0\n\t"
		"vpsubd  (%[b]), %%xmm0, %%xmm0\n\t"
		"vpminsd (%[hi]), %%xmm0, %%xmm0\n\t"
		"vpmaxsd (%[lo]), %%xmm0, %%xmm0\n\t"
		"vmovdqu %%xmm0, (%[out])\n\t"
		:
		: [a] "r"(a), [b] "r"(b), [hi] "r"(vmax), [lo] "r"(vmin), [out] "r"(out)
		: "xmm0", "memory"
	);
#  else
	const __m128i vmax = _mm_set1_epi32(UDEC2_MAX_TICK);
	const __m128i vmin = _mm_set1_epi32(UDEC2_MIN_TICK);
	__m128i s = _mm_sub_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a)),
	                          _mm_loadu_si128(reinterpret_cast<const __m128i*>(b)));
	s = _mm_max_epi32(_mm_min_epi32(s, vmax), vmin);
	_mm_storeu_si128(reinterpret_cast<__m128i*>(out), s);
#  endif
}

UDEC_AVX_ATTR
inline void udec2_mul_ticks64_4_avx_hw(const int32_t a[4], const int32_t b[4], int64_t out[4]) noexcept
{
#  if defined(__GNUC__) || defined(__clang__)
	__asm__ volatile(
		"vpmovsxdq (%[a]),  %%xmm0\n\t"
		"vpmovsxdq (%[b]),  %%xmm1\n\t"
		"vpmuldq   %%xmm1, %%xmm0, %%xmm0\n\t"
		"vmovdqu   %%xmm0, 0(%[out])\n\t"
		"vpmovsxdq 8(%[a]), %%xmm2\n\t"
		"vpmovsxdq 8(%[b]), %%xmm3\n\t"
		"vpmuldq   %%xmm3, %%xmm2, %%xmm2\n\t"
		"vmovdqu   %%xmm2, 16(%[out])\n\t"
		:
		: [a] "r"(a), [b] "r"(b), [out] "r"(out)
		: "xmm0", "xmm1", "xmm2", "xmm3", "memory"
	);
#  else
	const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a));
	const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b));
	_mm_storeu_si128(reinterpret_cast<__m128i*>(out), _mm_mul_epi32(_mm_cvtepi32_epi64(va), _mm_cvtepi32_epi64(vb)));
	_mm_storeu_si128(reinterpret_cast<__m128i*>(out + 2),
	                 _mm_mul_epi32(_mm_cvtepi32_epi64(_mm_srli_si128(va, 8)),
	                               _mm_cvtepi32_epi64(_mm_srli_si128(vb, 8))));
#  endif
}

UDEC_AVX_ATTR
inline void udec2_mul_4_avx_hw(const int32_t a[4], const int32_t b[4], int32_t out[4]) noexcept
{
	alignas(16) int64_t p[4];
	udec2_mul_ticks64_4_avx_hw(a, b, p);
	for (int k = 0; k < 4; ++k)
	{
		const bool neg = (p[k] < 0);
		const uint64_t mag = neg ? (0ULL - static_cast<uint64_t>(p[k])) : static_cast<uint64_t>(p[k]);
		uint64_t q = mag / 10000ULL;
		const uint64_t r = mag % 10000ULL;
		if (r > 5000ULL || (r == 5000ULL && ((q & 1ULL) != 0ULL))) ++q;
		if (q > static_cast<uint64_t>(UDEC2_MAX_TICK)) q = static_cast<uint64_t>(UDEC2_MAX_TICK);
		const int32_t sq = static_cast<int32_t>(q);
		out[k] = (neg && sq != 0) ? -sq : sq;
	}
}

// 4-wide AVX 1.0 division using 256-bit YMM vcvtdq2pd/vmulpd/vdivpd + exact integer remainder check.
UDEC_AVX_ATTR
inline void udec2_div_4_avx_hw(const int32_t a[4], const int32_t b[4], int32_t out[4]) noexcept
{
	alignas(16) int32_t aa[4], bb[4];
	for (int k = 0; k < 4; ++k)
	{
		aa[k] = (a[k] < 0) ? -a[k] : a[k];
		bb[k] = (b[k] == 0) ? 1 : ((b[k] < 0) ? -b[k] : b[k]);
	}
	alignas(32) double qd[4];
#  if defined(__GNUC__) || defined(__clang__)
	alignas(32) static constexpr double kScale[4] = { 10000.0, 10000.0, 10000.0, 10000.0 };
	__asm__ volatile(
		"vcvtdq2pd (%[aa]), %%ymm0\n\t"
		"vcvtdq2pd (%[bb]), %%ymm1\n\t"
		"vmulpd    (%[sc]), %%ymm0, %%ymm0\n\t"
		"vdivpd    %%ymm1, %%ymm0, %%ymm0\n\t"
		"vroundpd  $3, %%ymm0, %%ymm0\n\t"
		"vmovapd   %%ymm0, (%[qd])\n\t"
		"vzeroupper\n\t"
		:
		: [aa] "r"(aa), [bb] "r"(bb), [sc] "r"(kScale), [qd] "r"(qd)
		: "ymm0", "ymm1", "memory"
	);
#  else
	const __m256d va = _mm256_mul_pd(_mm256_cvtepi32_pd(_mm_load_si128(reinterpret_cast<const __m128i*>(aa))), _mm256_set1_pd(10000.0));
	const __m256d vb = _mm256_cvtepi32_pd(_mm_load_si128(reinterpret_cast<const __m128i*>(bb)));
	_mm256_store_pd(qd, _mm256_round_pd(_mm256_div_pd(va, vb), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
#  endif
	for (int k = 0; k < 4; ++k)
	{
		if (b[k] == 0)
		{
			out[k] = (a[k] == 0) ? 0 : ((a[k] < 0) ? UDEC2_MIN_TICK : UDEC2_MAX_TICK);
			continue;
		}
		if (a[k] == 0) { out[k] = 0; continue; }
		const bool neg = (a[k] < 0) != (b[k] < 0);
		const uint64_t ubb = static_cast<uint64_t>(bb[k]);
		const uint64_t num = static_cast<uint64_t>(aa[k]) * 10000ULL;
		if (qd[k] >= 100000000.0)
		{
			out[k] = neg ? UDEC2_MIN_TICK : UDEC2_MAX_TICK;
			continue;
		}
		uint64_t q = static_cast<uint64_t>(qd[k]);
		while (q * ubb > num) --q;
		uint64_t rem = num - q * ubb;
		while (rem >= ubb) { ++q; rem -= ubb; }
		const uint64_t twice = rem * 2ULL;
		if (twice > ubb || (twice == ubb && (q & 1ULL))) ++q;
		if (q > static_cast<uint64_t>(UDEC2_MAX_TICK)) q = static_cast<uint64_t>(UDEC2_MAX_TICK);
		const int32_t sq = static_cast<int32_t>(q);
		out[k] = (neg && sq != 0) ? -sq : sq;
	}
}

#  undef UDEC_AVX_ATTR
#else
#  define UDEC_HAS_AVX_IMPL 0
#endif

// ---------- Runtime-Gated SSE4.1 / SSE4.2 (4-wide XMM) Batch Kernels ----------
#if (defined(UDEC_ENABLE_SSE42) || defined(__SSE4_2__) || defined(__SSE4_1__)) && (defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)) && !defined(__CUDA_ARCH__)
#  define UDEC_HAS_SSE42_IMPL 1
#  if defined(_MSC_VER)
#    define UDEC_SSE42_ATTR __declspec(noinline)
#  elif defined(__GNUC__) || defined(__clang__)
#    define UDEC_SSE42_ATTR __attribute__((target("sse4.2"), noinline))
#  else
#    define UDEC_SSE42_ATTR
#  endif

UDEC_SSE42_ATTR
inline void udec2_to_ticks_4_sse42_hw(
	const uint8_t l0[4], const uint8_t l1[4],
	const uint8_t r0[4], const uint8_t r1[4],
	const uint8_t sg[4], int32_t out[4]) noexcept
{
#  if defined(__GNUC__) || defined(__clang__)
	alignas(16) static constexpr int32_t c100[4] = { 100, 100, 100, 100 };
	__asm__ volatile(
		"pmovzxbd (%[l0]), %%xmm1\n\t"
		"pmovzxbd (%[l1]), %%xmm2\n\t"
		"pmovzxbd (%[r0]), %%xmm3\n\t"
		"pmovzxbd (%[r1]), %%xmm4\n\t"
		"movdqa   (%[c100]), %%xmm5\n\t"
		"pmulld   %%xmm5, %%xmm1\n\t"
		"paddd    %%xmm2, %%xmm1\n\t"
		"pmulld   %%xmm5, %%xmm1\n\t"
		"paddd    %%xmm3, %%xmm1\n\t"
		"pmulld   %%xmm5, %%xmm1\n\t"
		"paddd    %%xmm4, %%xmm1\n\t"
		"pmovzxbd (%[sg]), %%xmm0\n\t"
		"pxor     %%xmm6, %%xmm6\n\t"
		"pcmpgtd  %%xmm6, %%xmm0\n\t"
		"pxor     %%xmm7, %%xmm7\n\t"
		"psubd    %%xmm1, %%xmm7\n\t"
		"pblendvb %%xmm0, %%xmm7, %%xmm1\n\t"
		"movdqu   %%xmm1, (%[out])\n\t"
		:
		: [l0] "r"(l0), [l1] "r"(l1), [r0] "r"(r0), [r1] "r"(r1),
		  [sg] "r"(sg), [c100] "r"(c100), [out] "r"(out)
		: "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "memory"
	);
#  else
	const __m128i vc100 = _mm_set1_epi32(100);
	__m128i m = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(*reinterpret_cast<const int*>(l0)));
	m = _mm_add_epi32(_mm_mullo_epi32(m, vc100), _mm_cvtepu8_epi32(_mm_cvtsi32_si128(*reinterpret_cast<const int*>(l1))));
	m = _mm_add_epi32(_mm_mullo_epi32(m, vc100), _mm_cvtepu8_epi32(_mm_cvtsi32_si128(*reinterpret_cast<const int*>(r0))));
	m = _mm_add_epi32(_mm_mullo_epi32(m, vc100), _mm_cvtepu8_epi32(_mm_cvtsi32_si128(*reinterpret_cast<const int*>(r1))));
	const __m128i vz = _mm_setzero_si128();
	const __m128i sgn = _mm_cmpgt_epi32(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(*reinterpret_cast<const int*>(sg))), vz);
	const __m128i neg = _mm_sub_epi32(vz, m);
	_mm_storeu_si128(reinterpret_cast<__m128i*>(out), _mm_blendv_epi8(m, neg, sgn));
#  endif
}

// Precondition: |a[i]|, |b[i]| <= 99,999,999.
UDEC_SSE42_ATTR
inline void udec2_add_4_sse42_hw(const int32_t a[4], const int32_t b[4], int32_t out[4]) noexcept
{
#  if defined(__GNUC__) || defined(__clang__)
	alignas(16) static constexpr int32_t vmax[4] = { UDEC2_MAX_TICK, UDEC2_MAX_TICK, UDEC2_MAX_TICK, UDEC2_MAX_TICK };
	alignas(16) static constexpr int32_t vmin[4] = { UDEC2_MIN_TICK, UDEC2_MIN_TICK, UDEC2_MIN_TICK, UDEC2_MIN_TICK };
	__asm__ volatile(
		"movdqu (%[a]), %%xmm0\n\t"
		"movdqu (%[b]), %%xmm1\n\t"
		"paddd  %%xmm1, %%xmm0\n\t"
		"pminsd (%[hi]), %%xmm0\n\t"
		"pmaxsd (%[lo]), %%xmm0\n\t"
		"movdqu %%xmm0, (%[out])\n\t"
		:
		: [a] "r"(a), [b] "r"(b), [hi] "r"(vmax), [lo] "r"(vmin), [out] "r"(out)
		: "xmm0", "xmm1", "memory"
	);
#  else
	const __m128i vmax = _mm_set1_epi32(UDEC2_MAX_TICK);
	const __m128i vmin = _mm_set1_epi32(UDEC2_MIN_TICK);
	__m128i s = _mm_add_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a)),
	                          _mm_loadu_si128(reinterpret_cast<const __m128i*>(b)));
	s = _mm_max_epi32(_mm_min_epi32(s, vmax), vmin);
	_mm_storeu_si128(reinterpret_cast<__m128i*>(out), s);
#  endif
}

// Precondition: |a[i]|, |b[i]| <= 99,999,999.
UDEC_SSE42_ATTR
inline void udec2_sub_4_sse42_hw(const int32_t a[4], const int32_t b[4], int32_t out[4]) noexcept
{
#  if defined(__GNUC__) || defined(__clang__)
	alignas(16) static constexpr int32_t vmax[4] = { UDEC2_MAX_TICK, UDEC2_MAX_TICK, UDEC2_MAX_TICK, UDEC2_MAX_TICK };
	alignas(16) static constexpr int32_t vmin[4] = { UDEC2_MIN_TICK, UDEC2_MIN_TICK, UDEC2_MIN_TICK, UDEC2_MIN_TICK };
	__asm__ volatile(
		"movdqu (%[a]), %%xmm0\n\t"
		"movdqu (%[b]), %%xmm1\n\t"
		"psubd  %%xmm1, %%xmm0\n\t"
		"pminsd (%[hi]), %%xmm0\n\t"
		"pmaxsd (%[lo]), %%xmm0\n\t"
		"movdqu %%xmm0, (%[out])\n\t"
		:
		: [a] "r"(a), [b] "r"(b), [hi] "r"(vmax), [lo] "r"(vmin), [out] "r"(out)
		: "xmm0", "xmm1", "memory"
	);
#  else
	const __m128i vmax = _mm_set1_epi32(UDEC2_MAX_TICK);
	const __m128i vmin = _mm_set1_epi32(UDEC2_MIN_TICK);
	__m128i s = _mm_sub_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a)),
	                          _mm_loadu_si128(reinterpret_cast<const __m128i*>(b)));
	s = _mm_max_epi32(_mm_min_epi32(s, vmax), vmin);
	_mm_storeu_si128(reinterpret_cast<__m128i*>(out), s);
#  endif
}

UDEC_SSE42_ATTR
inline void udec2_mul_ticks64_4_sse42_hw(const int32_t a[4], const int32_t b[4], int64_t out[4]) noexcept
{
#  if defined(__GNUC__) || defined(__clang__)
	__asm__ volatile(
		"pmovsxdq (%[a]),  %%xmm0\n\t"
		"pmovsxdq (%[b]),  %%xmm1\n\t"
		"pmuldq   %%xmm1, %%xmm0\n\t"
		"movdqu   %%xmm0, 0(%[out])\n\t"
		"pmovsxdq 8(%[a]), %%xmm2\n\t"
		"pmovsxdq 8(%[b]), %%xmm3\n\t"
		"pmuldq   %%xmm3, %%xmm2\n\t"
		"movdqu   %%xmm2, 16(%[out])\n\t"
		:
		: [a] "r"(a), [b] "r"(b), [out] "r"(out)
		: "xmm0", "xmm1", "xmm2", "xmm3", "memory"
	);
#  else
	const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a));
	const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b));
	_mm_storeu_si128(reinterpret_cast<__m128i*>(out), _mm_mul_epi32(_mm_cvtepi32_epi64(va), _mm_cvtepi32_epi64(vb)));
	_mm_storeu_si128(reinterpret_cast<__m128i*>(out + 2),
	                 _mm_mul_epi32(_mm_cvtepi32_epi64(_mm_srli_si128(va, 8)),
	                               _mm_cvtepi32_epi64(_mm_srli_si128(vb, 8))));
#  endif
}

UDEC_SSE42_ATTR
inline void udec2_mul_4_sse42_hw(const int32_t a[4], const int32_t b[4], int32_t out[4]) noexcept
{
	alignas(16) int64_t p[4];
	udec2_mul_ticks64_4_sse42_hw(a, b, p);
	for (int k = 0; k < 4; ++k)
	{
		const bool neg = (p[k] < 0);
		const uint64_t mag = neg ? (0ULL - static_cast<uint64_t>(p[k])) : static_cast<uint64_t>(p[k]);
		uint64_t q = mag / 10000ULL;
		const uint64_t r = mag % 10000ULL;
		if (r > 5000ULL || (r == 5000ULL && ((q & 1ULL) != 0ULL))) ++q;
		if (q > static_cast<uint64_t>(UDEC2_MAX_TICK)) q = static_cast<uint64_t>(UDEC2_MAX_TICK);
		const int32_t sq = static_cast<int32_t>(q);
		out[k] = (neg && sq != 0) ? -sq : sq;
	}
}

UDEC_SSE42_ATTR
inline void udec2_div_4_sse42_hw(const int32_t a[4], const int32_t b[4], int32_t out[4]) noexcept
{
	alignas(16) int32_t aa[4], bb[4];
	for (int k = 0; k < 4; ++k)
	{
		aa[k] = (a[k] < 0) ? -a[k] : a[k];
		bb[k] = (b[k] == 0) ? 1 : ((b[k] < 0) ? -b[k] : b[k]);
	}
	alignas(16) double qd[4];
#  if defined(__GNUC__) || defined(__clang__)
	alignas(16) static constexpr double kScale[2] = { 10000.0, 10000.0 };
	__asm__ volatile(
		"movapd   (%[sc]), %%xmm4\n\t"
		"cvtdq2pd 0(%[aa]), %%xmm0\n\t"
		"cvtdq2pd 0(%[bb]), %%xmm1\n\t"
		"mulpd    %%xmm4, %%xmm0\n\t"
		"divpd    %%xmm1, %%xmm0\n\t"
		"roundpd  $3, %%xmm0, %%xmm0\n\t"
		"movapd   %%xmm0, 0(%[qd])\n\t"
		"cvtdq2pd 8(%[aa]), %%xmm2\n\t"
		"cvtdq2pd 8(%[bb]), %%xmm3\n\t"
		"mulpd    %%xmm4, %%xmm2\n\t"
		"divpd    %%xmm3, %%xmm2\n\t"
		"roundpd  $3, %%xmm2, %%xmm2\n\t"
		"movapd   %%xmm2, 16(%[qd])\n\t"
		:
		: [aa] "r"(aa), [bb] "r"(bb), [sc] "r"(kScale), [qd] "r"(qd)
		: "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "memory"
	);
#  else
	const __m128d vsc = _mm_set1_pd(10000.0);
	const __m128i va = _mm_load_si128(reinterpret_cast<const __m128i*>(aa));
	const __m128i vb = _mm_load_si128(reinterpret_cast<const __m128i*>(bb));
	_mm_store_pd(qd, _mm_round_pd(_mm_div_pd(_mm_mul_pd(_mm_cvtepi32_pd(va), vsc), _mm_cvtepi32_pd(vb)), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
	_mm_store_pd(qd + 2, _mm_round_pd(_mm_div_pd(_mm_mul_pd(_mm_cvtepi32_pd(_mm_srli_si128(va, 8)), vsc), _mm_cvtepi32_pd(_mm_srli_si128(vb, 8))), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
#  endif
	for (int k = 0; k < 4; ++k)
	{
		if (b[k] == 0)
		{
			out[k] = (a[k] == 0) ? 0 : ((a[k] < 0) ? UDEC2_MIN_TICK : UDEC2_MAX_TICK);
			continue;
		}
		if (a[k] == 0) { out[k] = 0; continue; }
		const bool neg = (a[k] < 0) != (b[k] < 0);
		const uint64_t ubb = static_cast<uint64_t>(bb[k]);
		const uint64_t num = static_cast<uint64_t>(aa[k]) * 10000ULL;
		if (qd[k] >= 100000000.0)
		{
			out[k] = neg ? UDEC2_MIN_TICK : UDEC2_MAX_TICK;
			continue;
		}
		uint64_t q = static_cast<uint64_t>(qd[k]);
		while (q * ubb > num) --q;
		uint64_t rem = num - q * ubb;
		while (rem >= ubb) { ++q; rem -= ubb; }
		const uint64_t twice = rem * 2ULL;
		if (twice > ubb || (twice == ubb && (q & 1ULL))) ++q;
		if (q > static_cast<uint64_t>(UDEC2_MAX_TICK)) q = static_cast<uint64_t>(UDEC2_MAX_TICK);
		const int32_t sq = static_cast<int32_t>(q);
		out[k] = (neg && sq != 0) ? -sq : sq;
	}
}

#  undef UDEC_SSE42_ATTR
#else
#  define UDEC_HAS_SSE42_IMPL 0
#endif

#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDA_ARCH__)
#  define UDEC_HAS_NEON_IMPL 1

// Precondition: |a[i]|, |b[i]| <= 99,999,999.
inline void udec2_add_4_neon_hw(const int32_t a[4], const int32_t b[4], int32_t out[4]) noexcept
{
	const int32x4_t vmax = vdupq_n_s32(UDEC2_MAX_TICK);
	const int32x4_t vmin = vdupq_n_s32(UDEC2_MIN_TICK);
	int32x4_t s = vaddq_s32(vld1q_s32(a), vld1q_s32(b));
	s = vminq_s32(s, vmax);
	s = vmaxq_s32(s, vmin);
	vst1q_s32(out, s);
}

// Precondition: |a[i]|, |b[i]| <= 99,999,999.
inline void udec2_sub_4_neon_hw(const int32_t a[4], const int32_t b[4], int32_t out[4]) noexcept
{
	const int32x4_t vmax = vdupq_n_s32(UDEC2_MAX_TICK);
	const int32x4_t vmin = vdupq_n_s32(UDEC2_MIN_TICK);
	int32x4_t s = vsubq_s32(vld1q_s32(a), vld1q_s32(b));
	s = vminq_s32(s, vmax);
	s = vmaxq_s32(s, vmin);
	vst1q_s32(out, s);
}

inline void udec2_mul_ticks64_4_neon_hw(const int32_t a[4], const int32_t b[4], int64_t out[4]) noexcept
{
	const int32x4_t va = vld1q_s32(a);
	const int32x4_t vb = vld1q_s32(b);
	vst1q_s64(out, vmull_s32(vget_low_s32(va), vget_low_s32(vb)));
	vst1q_s64(out + 2, vmull_high_s32(va, vb));
}

#else
#  define UDEC_HAS_NEON_IMPL 0
#endif

} // namespace udec_detail

// ---------- Public Runtime Backend Selector API ----------

inline const UDecCpuInfo& udec_cpu_info() noexcept { return udec_detail::cached_cpu_info(); }
inline bool udec_cpu_has_avx512() noexcept { return udec_detail::cached_cpu_info().usable; }
inline bool udec_cpu_has_avx2() noexcept { return udec_detail::cached_cpu_info().usable_avx2; }
inline bool udec_cpu_has_avx() noexcept { return udec_detail::cached_cpu_info().usable_avx; }
inline bool udec_cpu_has_sse42() noexcept { return udec_detail::cached_cpu_info().usable_sse42; }
inline bool udec_cpu_has_neon() noexcept { return udec_detail::cached_cpu_info().usable_neon; }
inline constexpr bool udec_avx512_compiled_in() noexcept { return (UDEC_HAS_AVX512_IMPL != 0); }
inline constexpr bool udec_avx2_compiled_in() noexcept { return (UDEC_HAS_AVX2_IMPL != 0); }
inline constexpr bool udec_avx_compiled_in() noexcept { return (UDEC_HAS_AVX_IMPL != 0); }
inline constexpr bool udec_sse42_compiled_in() noexcept { return (UDEC_HAS_SSE42_IMPL != 0); }
inline constexpr bool udec_neon_compiled_in() noexcept { return (UDEC_HAS_NEON_IMPL != 0); }
inline const char* udec_avx512_impl_name() noexcept { return UDEC_AVX512_IMPL_NAME; }

namespace udec_detail {
inline UDecBackend resolve_backend(UDecBackend req) noexcept
{
	if (req == UDecBackend::Scalar) return UDecBackend::Scalar;
#if UDEC_HAS_AVX512_IMPL
	if ((req == UDecBackend::Auto || req == UDecBackend::Avx512) && udec_cpu_has_avx512())
		return UDecBackend::Avx512;
#endif
#if UDEC_HAS_AVX2_IMPL
	if ((req == UDecBackend::Auto || req == UDecBackend::Avx2) && udec_cpu_has_avx2())
		return UDecBackend::Avx2;
#endif
#if UDEC_HAS_AVX_IMPL
	if ((req == UDecBackend::Auto || req == UDecBackend::Avx) && udec_cpu_has_avx())
		return UDecBackend::Avx;
#endif
#if UDEC_HAS_SSE42_IMPL
	if ((req == UDecBackend::Auto || req == UDecBackend::Sse42) && udec_cpu_has_sse42())
		return UDecBackend::Sse42;
#endif
#if UDEC_HAS_NEON_IMPL
	if ((req == UDecBackend::Auto || req == UDecBackend::Neon) && udec_cpu_has_neon())
		return UDecBackend::Neon;
#endif
	return UDecBackend::Scalar;
}
inline uint32_t pack_backends(UDecBackend req, UDecBackend eff) noexcept
{
	return static_cast<uint32_t>(static_cast<uint16_t>(req)) |
	       (static_cast<uint32_t>(static_cast<uint16_t>(eff)) << 16);
}
inline std::atomic<uint32_t>& packed_backend_state() noexcept
{
	static std::atomic<uint32_t> st(
		pack_backends(UDecBackend::Auto, resolve_backend(UDecBackend::Auto)));
	return st;
}
} // namespace udec_detail

inline void udec_set_backend(UDecBackend b) noexcept
{
	udec_detail::packed_backend_state().store(
		udec_detail::pack_backends(b, udec_detail::resolve_backend(b)),
		std::memory_order_relaxed);
}
inline UDecBackend udec_get_backend() noexcept
{
	return static_cast<UDecBackend>(
		udec_detail::packed_backend_state().load(std::memory_order_relaxed) & 0xFFFFu);
}
inline UDecBackend udec_effective_backend() noexcept
{
	return static_cast<UDecBackend>(
		(udec_detail::packed_backend_state().load(std::memory_order_relaxed) >> 16) & 0xFFFFu);
}
inline const char* udec_backend_name(UDecBackend b) noexcept
{
	switch (b)
	{
		case UDecBackend::Auto:   return "Auto";
		case UDecBackend::Scalar: return "Scalar";
		case UDecBackend::Avx512: return "Avx512";
		case UDecBackend::Avx2:   return "Avx2";
		case UDecBackend::Avx:    return "Avx";
		case UDecBackend::Sse42:  return "Sse42";
		case UDecBackend::Neon:   return "Neon";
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
#if UDEC_HAS_AVX_IMPL
	if (udec_effective_backend() == UDecBackend::Avx)
	{
		alignas(16) uint8_t l0[4], l1[4], r0[4], r1[4], sg[4];
		alignas(16) int32_t tmp[4];
		size_t i = 0;
		for (; i + 4 <= n; i += 4)
		{
			for (size_t k = 0; k < 4; ++k)
			{
				l0[k] = in[i + k].leftPair(0); l1[k] = in[i + k].leftPair(1);
				r0[k] = in[i + k].rightPair(0); r1[k] = in[i + k].rightPair(1);
				sg[k] = in[i + k].getSign() ? 1u : 0u;
			}
			udec_detail::udec2_to_ticks_4_avx_hw(l0, l1, r0, r1, sg, out + i);
		}
		if (i < n)
		{
			const size_t rem = n - i;
			for (size_t k = 0; k < 4; ++k)
			{
				if (k < rem)
				{
					l0[k] = in[i + k].leftPair(0); l1[k] = in[i + k].leftPair(1);
					r0[k] = in[i + k].rightPair(0); r1[k] = in[i + k].rightPair(1);
					sg[k] = in[i + k].getSign() ? 1u : 0u;
				}
				else { l0[k] = l1[k] = r0[k] = r1[k] = sg[k] = 0; }
			}
			udec_detail::udec2_to_ticks_4_avx_hw(l0, l1, r0, r1, sg, tmp);
			for (size_t k = 0; k < rem; ++k) out[i + k] = tmp[k];
		}
		return;
	}
#endif
#if UDEC_HAS_SSE42_IMPL
	if (udec_effective_backend() == UDecBackend::Sse42)
	{
		alignas(16) uint8_t l0[4], l1[4], r0[4], r1[4], sg[4];
		alignas(16) int32_t tmp[4];
		size_t i = 0;
		for (; i + 4 <= n; i += 4)
		{
			for (size_t k = 0; k < 4; ++k)
			{
				l0[k] = in[i + k].leftPair(0); l1[k] = in[i + k].leftPair(1);
				r0[k] = in[i + k].rightPair(0); r1[k] = in[i + k].rightPair(1);
				sg[k] = in[i + k].getSign() ? 1u : 0u;
			}
			udec_detail::udec2_to_ticks_4_sse42_hw(l0, l1, r0, r1, sg, out + i);
		}
		if (i < n)
		{
			const size_t rem = n - i;
			for (size_t k = 0; k < 4; ++k)
			{
				if (k < rem)
				{
					l0[k] = in[i + k].leftPair(0); l1[k] = in[i + k].leftPair(1);
					r0[k] = in[i + k].rightPair(0); r1[k] = in[i + k].rightPair(1);
					sg[k] = in[i + k].getSign() ? 1u : 0u;
				}
				else { l0[k] = l1[k] = r0[k] = r1[k] = sg[k] = 0; }
			}
			udec_detail::udec2_to_ticks_4_sse42_hw(l0, l1, r0, r1, sg, tmp);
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

namespace udec_detail {
enum class UDecOpKind { Add, Sub, Mul, Div };

inline bool ranges_overlap_fwd(const void* dst, const void* src, size_t bytes) noexcept
{
	if (bytes == 0 || dst == src) return false;
	const uint8_t* d = static_cast<const uint8_t*>(dst);
	const uint8_t* s = static_cast<const uint8_t*>(src);
	return UAlgorithm::ptrLess(s, d) && UAlgorithm::ptrLess(d, s + bytes);
}

inline bool ranges_overlap_bwd(const void* dst, const void* src, size_t bytes) noexcept
{
	if (bytes == 0 || dst == src) return false;
	const uint8_t* d = static_cast<const uint8_t*>(dst);
	const uint8_t* s = static_cast<const uint8_t*>(src);
	return UAlgorithm::ptrLess(d, s) && UAlgorithm::ptrLess(s, d + bytes);
}

inline bool byte_ranges_overlap(const void* p1, size_t b1, const void* p2, size_t b2) noexcept
{
	if (b1 == 0 || b2 == 0) return false;
	const uint8_t* a = static_cast<const uint8_t*>(p1);
	const uint8_t* b = static_cast<const uint8_t*>(p2);
	return UAlgorithm::ptrLess(a, b + b2) && UAlgorithm::ptrLess(b, a + b1);
}

// Forward/backward/staged batch op using a pre-snapshotted effective backend.
inline void udec2_op_batch_with_backend(
	UDecOpKind op, const UDecimal<2>* a, const UDecimal<2>* b, UDecimal<2>* out, size_t n, UDecBackend eff)
{
	(void)eff;
	const size_t bytes = n * sizeof(UDecimal<2>);
	const bool ovFwdA = ranges_overlap_fwd(out, a, bytes);
	const bool ovFwdB = ranges_overlap_fwd(out, b, bytes);
	const bool ovBwdA = ranges_overlap_bwd(out, a, bytes);
	const bool ovBwdB = ranges_overlap_bwd(out, b, bytes);
	const bool ovFwd = ovFwdA || ovFwdB;
	const bool ovBwd = ovBwdA || ovBwdB;
	if (ovFwd && ovBwd)
	{
		// Bidirectional partial overlap (e.g., a < out < b): stage overlapping input(s) safely.
		UVector<UDecimal<2>> aBuf;
		UVector<UDecimal<2>> bBuf;
		const UDecimal<2>* aUse = a;
		const UDecimal<2>* bUse = b;
		if (ovFwdA || ovBwdA) { aBuf.assign(a, a + n); aUse = aBuf.data(); }
		if (ovFwdB || ovBwdB) { bBuf.assign(b, b + n); bUse = bBuf.data(); }
		udec2_op_batch_with_backend(op, aUse, bUse, out, n, eff);
		return;
	}
	if (ovFwd)
	{
		for (size_t i = n; i-- > 0;)
		{
			const int32_t ta = udec2_bytes_to_tick_scalar(
				a[i].leftPair(0), a[i].leftPair(1), a[i].rightPair(0), a[i].rightPair(1), a[i].getSign() ? 1u : 0u);
			const int32_t tb = udec2_bytes_to_tick_scalar(
				b[i].leftPair(0), b[i].leftPair(1), b[i].rightPair(0), b[i].rightPair(1), b[i].getSign() ? 1u : 0u);
			int32_t tr = 0;
			switch (op)
			{
				case UDecOpKind::Add: tr = udec2_add_tick_scalar(ta, tb); break;
				case UDecOpKind::Sub: tr = udec2_sub_tick_scalar(ta, tb); break;
				case UDecOpKind::Mul: tr = udec2_mul_tick_scalar(ta, tb); break;
				case UDecOpKind::Div: tr = udec2_div_tick_scalar(ta, tb); break;
			}
			uint8_t l0, l1, r0, r1, sg;
			tick_to_udec2_bytes_scalar(tr, l0, l1, r0, r1, sg);
			out[i].setLeftPair(0, l0); out[i].setLeftPair(1, l1);
			out[i].setRightPair(0, r0); out[i].setRightPair(1, r1);
			out[i].setSignRaw(sg != 0);
		}
		return;
	}
#if UDEC_HAS_AVX512_IMPL
	if (eff == UDecBackend::Avx512)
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
#if UDEC_HAS_AVX2_IMPL
	if (eff == UDecBackend::Avx2)
	{
		alignas(32) int32_t ta[8], tb[8], tr[8];
		size_t i = 0;
		while (i < n)
		{
			const size_t chunk = (n - i >= 8) ? 8 : (n - i);
			for (size_t k = 0; k < chunk; ++k)
			{
				ta[k] = udec_detail::udec2_bytes_to_tick_scalar(
					a[i + k].leftPair(0), a[i + k].leftPair(1), a[i + k].rightPair(0), a[i + k].rightPair(1), a[i + k].getSign() ? 1u : 0u);
				tb[k] = udec_detail::udec2_bytes_to_tick_scalar(
					b[i + k].leftPair(0), b[i + k].leftPair(1), b[i + k].rightPair(0), b[i + k].rightPair(1), b[i + k].getSign() ? 1u : 0u);
			}
			for (size_t k = chunk; k < 8; ++k) { ta[k] = 0; tb[k] = 1; }
			switch (op)
			{
				case UDecOpKind::Add: udec_detail::udec2_add_8_avx2_hw(ta, tb, tr); break;
				case UDecOpKind::Sub: udec_detail::udec2_sub_8_avx2_hw(ta, tb, tr); break;
				case UDecOpKind::Mul: udec_detail::udec2_mul_8_avx2_hw(ta, tb, tr); break;
				case UDecOpKind::Div: udec_detail::udec2_div_8_avx2_hw(ta, tb, tr); break;
			}
			for (size_t k = 0; k < chunk; ++k)
			{
				uint8_t l0, l1, r0, r1, sg;
				udec_detail::tick_to_udec2_bytes_scalar(tr[k], l0, l1, r0, r1, sg);
				out[i + k].setLeftPair(0, l0); out[i + k].setLeftPair(1, l1);
				out[i + k].setRightPair(0, r0); out[i + k].setRightPair(1, r1);
				out[i + k].setSignRaw(sg != 0);
			}
			i += chunk;
		}
		return;
	}
#endif
#if UDEC_HAS_AVX_IMPL
	if (eff == UDecBackend::Avx)
	{
		alignas(16) uint8_t l0[4], l1[4], r0[4], r1[4], sg[4];
		alignas(16) int32_t ta[4], tb[4], tr[4];
		size_t i = 0;
		while (i < n)
		{
			const size_t chunk = (n - i >= 4) ? 4 : (n - i);
			for (size_t k = 0; k < 4; ++k)
			{
				if (k < chunk)
				{
					l0[k] = a[i + k].leftPair(0); l1[k] = a[i + k].leftPair(1);
					r0[k] = a[i + k].rightPair(0); r1[k] = a[i + k].rightPair(1);
					sg[k] = a[i + k].getSign() ? 1u : 0u;
				}
				else { l0[k] = l1[k] = r0[k] = r1[k] = sg[k] = 0; }
			}
			udec_detail::udec2_to_ticks_4_avx_hw(l0, l1, r0, r1, sg, ta);
			for (size_t k = 0; k < 4; ++k)
			{
				if (k < chunk)
				{
					l0[k] = b[i + k].leftPair(0); l1[k] = b[i + k].leftPair(1);
					r0[k] = b[i + k].rightPair(0); r1[k] = b[i + k].rightPair(1);
					sg[k] = b[i + k].getSign() ? 1u : 0u;
				}
				else { l0[k] = l1[k] = r0[k] = sg[k] = 0; r1[k] = 1; }
			}
			udec_detail::udec2_to_ticks_4_avx_hw(l0, l1, r0, r1, sg, tb);
			switch (op)
			{
				case UDecOpKind::Add: udec_detail::udec2_add_4_avx_hw(ta, tb, tr); break;
				case UDecOpKind::Sub: udec_detail::udec2_sub_4_avx_hw(ta, tb, tr); break;
				case UDecOpKind::Mul: udec_detail::udec2_mul_4_avx_hw(ta, tb, tr); break;
				case UDecOpKind::Div: udec_detail::udec2_div_4_avx_hw(ta, tb, tr); break;
			}
			for (size_t k = 0; k < chunk; ++k)
			{
				uint8_t ol0, ol1, or0, or1, osg;
				udec_detail::tick_to_udec2_bytes_scalar(tr[k], ol0, ol1, or0, or1, osg);
				out[i + k].setLeftPair(0, ol0); out[i + k].setLeftPair(1, ol1);
				out[i + k].setRightPair(0, or0); out[i + k].setRightPair(1, or1);
				out[i + k].setSignRaw(osg != 0);
			}
			i += chunk;
		}
		return;
	}
#endif
#if UDEC_HAS_SSE42_IMPL
	if (eff == UDecBackend::Sse42)
	{
		alignas(16) uint8_t l0[4], l1[4], r0[4], r1[4], sg[4];
		alignas(16) int32_t ta[4], tb[4], tr[4];
		size_t i = 0;
		while (i < n)
		{
			const size_t chunk = (n - i >= 4) ? 4 : (n - i);
			for (size_t k = 0; k < 4; ++k)
			{
				if (k < chunk)
				{
					l0[k] = a[i + k].leftPair(0); l1[k] = a[i + k].leftPair(1);
					r0[k] = a[i + k].rightPair(0); r1[k] = a[i + k].rightPair(1);
					sg[k] = a[i + k].getSign() ? 1u : 0u;
				}
				else { l0[k] = l1[k] = r0[k] = r1[k] = sg[k] = 0; }
			}
			udec_detail::udec2_to_ticks_4_sse42_hw(l0, l1, r0, r1, sg, ta);
			for (size_t k = 0; k < 4; ++k)
			{
				if (k < chunk)
				{
					l0[k] = b[i + k].leftPair(0); l1[k] = b[i + k].leftPair(1);
					r0[k] = b[i + k].rightPair(0); r1[k] = b[i + k].rightPair(1);
					sg[k] = b[i + k].getSign() ? 1u : 0u;
				}
				else { l0[k] = l1[k] = r0[k] = sg[k] = 0; r1[k] = 1; }
			}
			udec_detail::udec2_to_ticks_4_sse42_hw(l0, l1, r0, r1, sg, tb);
			switch (op)
			{
				case UDecOpKind::Add: udec_detail::udec2_add_4_sse42_hw(ta, tb, tr); break;
				case UDecOpKind::Sub: udec_detail::udec2_sub_4_sse42_hw(ta, tb, tr); break;
				case UDecOpKind::Mul: udec_detail::udec2_mul_4_sse42_hw(ta, tb, tr); break;
				case UDecOpKind::Div: udec_detail::udec2_div_4_sse42_hw(ta, tb, tr); break;
			}
			for (size_t k = 0; k < chunk; ++k)
			{
				uint8_t ol0, ol1, or0, or1, osg;
				udec_detail::tick_to_udec2_bytes_scalar(tr[k], ol0, ol1, or0, or1, osg);
				out[i + k].setLeftPair(0, ol0); out[i + k].setLeftPair(1, ol1);
				out[i + k].setRightPair(0, or0); out[i + k].setRightPair(1, or1);
				out[i + k].setSignRaw(osg != 0);
			}
			i += chunk;
		}
		return;
	}
#endif
#if UDEC_HAS_NEON_IMPL
	if (eff == UDecBackend::Neon && (op == UDecOpKind::Add || op == UDecOpKind::Sub))
	{
		alignas(16) int32_t ta[4], tb[4], tr[4];
		size_t i = 0;
		while (i < n)
		{
			const size_t chunk = (n - i >= 4) ? 4 : (n - i);
			for (size_t k = 0; k < chunk; ++k)
			{
				ta[k] = udec_detail::udec2_bytes_to_tick_scalar(
					a[i + k].leftPair(0), a[i + k].leftPair(1), a[i + k].rightPair(0), a[i + k].rightPair(1), a[i + k].getSign() ? 1u : 0u);
				tb[k] = udec_detail::udec2_bytes_to_tick_scalar(
					b[i + k].leftPair(0), b[i + k].leftPair(1), b[i + k].rightPair(0), b[i + k].rightPair(1), b[i + k].getSign() ? 1u : 0u);
			}
			for (size_t k = chunk; k < 4; ++k) { ta[k] = 0; tb[k] = 0; }
			if (op == UDecOpKind::Add) udec_detail::udec2_add_4_neon_hw(ta, tb, tr);
			else udec_detail::udec2_sub_4_neon_hw(ta, tb, tr);
			for (size_t k = 0; k < chunk; ++k)
			{
				uint8_t l0, l1, r0, r1, sg;
				udec_detail::tick_to_udec2_bytes_scalar(tr[k], l0, l1, r0, r1, sg);
				out[i + k].setLeftPair(0, l0); out[i + k].setLeftPair(1, l1);
				out[i + k].setRightPair(0, r0); out[i + k].setRightPair(1, r1);
				out[i + k].setSignRaw(sg != 0);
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
} // namespace udec_detail

// Exact in-place aliasing (out == a or out == b) and disjoint ranges never allocate;
// partial-overlap aliasing stages through a temporary buffer (which may allocate and throw).
inline void udec2_op_batch_impl(
	udec_detail::UDecOpKind op, const UDecimal<2>* a, const UDecimal<2>* b, UDecimal<2>* out, size_t n)
{
	udec_detail::udec2_op_batch_with_backend(op, a, b, out, n, udec_effective_backend());
}

inline void udec2_add_batch(const UDecimal<2>* a, const UDecimal<2>* b, UDecimal<2>* out, size_t n)
{
	udec2_op_batch_impl(udec_detail::UDecOpKind::Add, a, b, out, n);
}
inline void udec2_sub_batch(const UDecimal<2>* a, const UDecimal<2>* b, UDecimal<2>* out, size_t n)
{
	udec2_op_batch_impl(udec_detail::UDecOpKind::Sub, a, b, out, n);
}
inline void udec2_mul_batch(const UDecimal<2>* a, const UDecimal<2>* b, UDecimal<2>* out, size_t n)
{
	udec2_op_batch_impl(udec_detail::UDecOpKind::Mul, a, b, out, n);
}
inline void udec2_div_batch(const UDecimal<2>* a, const UDecimal<2>* b, UDecimal<2>* out, size_t n)
{
	udec2_op_batch_impl(udec_detail::UDecOpKind::Div, a, b, out, n);
}

// ---------- Zero-Loss Wide Batch APIs (UDecimal<2,2> AVX-512 ZMM + scalar fallback) ----------

inline void udec2_add_sub_wide_batch_impl(
	bool isSub, const UDecimal<2, 2>* a, const UDecimal<2, 2>* b, UDecimal<3, 2>* out, size_t n) noexcept
{
#if UDEC_HAS_AVX512_IMPL
	if (udec_effective_backend() == UDecBackend::Avx512)
	{
		alignas(64) uint8_t l0[16], l1[16], l2[16], r0[16], r1[16], sg[16];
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
			if (isSub) udec_detail::udec2_sub_wide_16_hw(ta, tb, tr);
			else udec_detail::udec2_add_wide_16_hw(ta, tb, tr);
			udec_detail::ticks_to_udec32_16_hw(tr, l0, l1, l2, r0, r1, sg);
			for (size_t k = 0; k < chunk; ++k)
			{
				out[i + k].setLeftPair(0, l0[k]); out[i + k].setLeftPair(1, l1[k]); out[i + k].setLeftPair(2, l2[k]);
				out[i + k].setRightPair(0, r0[k]); out[i + k].setRightPair(1, r1[k]);
				out[i + k].setSignRaw(sg[k] != 0);
			}
			i += chunk;
		}
		return;
	}
#endif
	for (size_t i = 0; i < n; ++i)
		out[i] = isSub ? a[i].subWide(b[i]) : a[i].addWide(b[i]);
}

inline void udec2_add_wide_batch(
	const UDecimal<2, 2>* a, const UDecimal<2, 2>* b, UDecimal<3, 2>* out, size_t n) noexcept
{
	udec2_add_sub_wide_batch_impl(false, a, b, out, n);
}

inline void udec2_sub_wide_batch(
	const UDecimal<2, 2>* a, const UDecimal<2, 2>* b, UDecimal<3, 2>* out, size_t n) noexcept
{
	udec2_add_sub_wide_batch_impl(true, a, b, out, n);
}

inline void udec2_mul_wide_batch(
	const UDecimal<2, 2>* a, const UDecimal<2, 2>* b, UDecimal<4, 4>* out, size_t n) noexcept
{
#if UDEC_HAS_AVX512_IMPL
	if (udec_effective_backend() == UDecBackend::Avx512)
	{
		alignas(64) uint8_t l0[16], l1[16], r0[16], r1[16], sg[16];
		alignas(64) uint8_t h0[16], h1[16], h2[16], h3[16], hs[16];
		alignas(64) uint8_t m0[16], m1[16], m2[16], m3[16], ms[16];
		alignas(64) int32_t ta[16], tb[16], pHi[16], pLo[16];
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
			udec_detail::udec2_mul_wide_16_hw(ta, tb, pHi, pLo, sg);
			udec_detail::ticks_to_udec2_16_hw(pHi, h0, h1, h2, h3, hs);
			udec_detail::ticks_to_udec2_16_hw(pLo, m0, m1, m2, m3, ms);
			for (size_t k = 0; k < chunk; ++k)
			{
				out[i + k].setLeftPair(0, h0[k]); out[i + k].setLeftPair(1, h1[k]);
				out[i + k].setLeftPair(2, h2[k]); out[i + k].setLeftPair(3, h3[k]);
				out[i + k].setRightPair(0, m0[k]); out[i + k].setRightPair(1, m1[k]);
				out[i + k].setRightPair(2, m2[k]); out[i + k].setRightPair(3, m3[k]);
				out[i + k].setSignRaw(sg[k] != 0);
			}
			i += chunk;
		}
		return;
	}
#endif
	for (size_t i = 0; i < n; ++i) out[i] = a[i].mulWide(b[i]);
}

// outR may be nullptr to compute only quotients and flags.
// outExact, outSat, and outDbz (each may be nullptr) must be disjoint from
// a, b, outQ, and outR; the overlap staging below covers only a, b, outQ, and outR.
inline void udec2_div_rem_batch(
	const UDecimal<2, 2>* a, const UDecimal<2, 2>* b,
	UDecimal<2, 2>* outQ, UDecimal<4, 4>* outR,
	bool* outExact, bool* outSat, bool* outDbz, size_t n)
{
	const size_t qBytes = n * sizeof(UDecimal<2, 2>);
	const size_t rBytes = n * sizeof(UDecimal<4, 4>);
	const bool qOvFwdA = udec_detail::ranges_overlap_fwd(outQ, a, qBytes);
	const bool qOvFwdB = udec_detail::ranges_overlap_fwd(outQ, b, qBytes);
	const bool qOvBwdA = udec_detail::ranges_overlap_bwd(outQ, a, qBytes);
	const bool qOvBwdB = udec_detail::ranges_overlap_bwd(outQ, b, qBytes);
	const bool rOvA = (outR != nullptr) && udec_detail::byte_ranges_overlap(outR, rBytes, a, qBytes);
	const bool rOvB = (outR != nullptr) && udec_detail::byte_ranges_overlap(outR, rBytes, b, qBytes);
	const bool rOvQ = (outR != nullptr) && udec_detail::byte_ranges_overlap(outR, rBytes, outQ, qBytes);
	if (qOvFwdA || qOvFwdB || qOvBwdA || qOvBwdB || rOvA || rOvB || rOvQ)
	{
		// Safe staging for any shifted/bidirectional overlap involving outQ or outR.
		UVector<UDecimal<2, 2>> aBuf(a, a + n);
		UVector<UDecimal<2, 2>> bBuf(b, b + n);
		UVector<UDecimal<2, 2>> qBuf(n);
		UVector<UDecimal<4, 4>> rBuf(n);
		udec2_div_rem_batch(aBuf.data(), bBuf.data(), qBuf.data(), rBuf.data(), outExact, outSat, outDbz, n);
		for (size_t i = 0; i < n; ++i)
		{
			outQ[i] = qBuf[i];
			if (outR != nullptr) outR[i] = rBuf[i];
		}
		return;
	}
	const UDecBackend eff = udec_effective_backend();
	(void)eff;
#if UDEC_HAS_AVX512_IMPL
	if (eff == UDecBackend::Avx512)
	{
		alignas(64) uint8_t l0[16], l1[16], r0[16], r1[16], sg[16];
		alignas(64) uint8_t q0[16], q1[16], q2[16], q3[16], qs[16];
		alignas(64) uint8_t m0[16], m1[16], m2[16], m3[16], ms[16];
		alignas(64) uint8_t ex[16], st[16], dz[16];
		alignas(64) int32_t ta[16], tb[16], tq[16], tr[16];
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
			udec_detail::udec2_div_rem_16_hw(ta, tb, tq, tr, ex, st, dz);
			udec_detail::ticks_to_udec2_16_hw(tq, q0, q1, q2, q3, qs);
			udec_detail::ticks_to_udec2_16_hw(tr, m0, m1, m2, m3, ms);
			for (size_t k = 0; k < chunk; ++k)
			{
				const UDecimal<2, 2> origA = a[i + k];  // Safe when outQ == a (in-place div-by-zero).
				outQ[i + k].setLeftPair(0, q0[k]); outQ[i + k].setLeftPair(1, q1[k]);
				outQ[i + k].setRightPair(0, q2[k]); outQ[i + k].setRightPair(1, q3[k]);
				outQ[i + k].setSignRaw(qs[k] != 0);
				if (outR != nullptr)
				{
					if (dz[k] != 0)
					{
						outR[i + k] = origA.template widen<4, 4>();
					}
					else
					{
						outR[i + k].setLeftPair(0, 0); outR[i + k].setLeftPair(1, 0);
						outR[i + k].setLeftPair(2, 0); outR[i + k].setLeftPair(3, 0);
						outR[i + k].setRightPair(0, m0[k]); outR[i + k].setRightPair(1, m1[k]);
						outR[i + k].setRightPair(2, m2[k]); outR[i + k].setRightPair(3, m3[k]);
						outR[i + k].setSignRaw(ms[k] != 0);
					}
				}
				if (outExact != nullptr) outExact[i + k] = (ex[k] != 0);
				if (outSat != nullptr) outSat[i + k] = (st[k] != 0);
				if (outDbz != nullptr) outDbz[i + k] = (dz[k] != 0);
			}
			i += chunk;
		}
		return;
	}
#endif
	for (size_t i = 0; i < n; ++i)
	{
		UDecimal<2, 2>::DivRemResult dr = a[i].divRem(b[i]);
		outQ[i] = dr.quotient;
		if (outR != nullptr) outR[i] = dr.remainder;
		if (outExact != nullptr) outExact[i] = dr.exact;
		if (outSat != nullptr) outSat[i] = dr.saturated;
		if (outDbz != nullptr) outDbz[i] = dr.divByZero;
	}
}

inline void udec2_mul_ticks64_chunk16_with_backend(
	const UDecimal<2, 2>* a, const UDecimal<2, 2>* b, int64_t out[16], size_t count, UDecBackend eff) noexcept
{
	if (count > 16) count = 16;
	(void)eff;
#if UDEC_HAS_AVX512_IMPL
	if (eff == UDecBackend::Avx512)
	{
		alignas(64) uint8_t l0[16], l1[16], r0[16], r1[16], sg[16];
		alignas(64) int32_t ta[16], tb[16];
		for (size_t k = 0; k < 16; ++k)
		{
			if (k < count)
			{
				l0[k] = a[k].leftPair(0); l1[k] = a[k].leftPair(1);
				r0[k] = a[k].rightPair(0); r1[k] = a[k].rightPair(1);
				sg[k] = a[k].getSign() ? 1u : 0u;
			}
			else { l0[k] = l1[k] = r0[k] = r1[k] = sg[k] = 0; }
		}
		udec_detail::udec2_to_ticks_16_hw(l0, l1, r0, r1, sg, ta);
		for (size_t k = 0; k < 16; ++k)
		{
			if (k < count)
			{
				l0[k] = b[k].leftPair(0); l1[k] = b[k].leftPair(1);
				r0[k] = b[k].rightPair(0); r1[k] = b[k].rightPair(1);
				sg[k] = b[k].getSign() ? 1u : 0u;
			}
			else { l0[k] = l1[k] = r0[k] = r1[k] = sg[k] = 0; }
		}
		udec_detail::udec2_to_ticks_16_hw(l0, l1, r0, r1, sg, tb);
		udec_detail::udec2_mul_ticks64_16_hw(ta, tb, out);
		return;
	}
#endif
#if UDEC_HAS_AVX2_IMPL
	if (eff == UDecBackend::Avx2)
	{
		alignas(32) int32_t ta[16]{}, tb[16]{};
		for (size_t k = 0; k < count; ++k)
		{
			ta[k] = udec_detail::udec2_bytes_to_tick_scalar(
				a[k].leftPair(0), a[k].leftPair(1), a[k].rightPair(0), a[k].rightPair(1), a[k].getSign() ? 1u : 0u);
			tb[k] = udec_detail::udec2_bytes_to_tick_scalar(
				b[k].leftPair(0), b[k].leftPair(1), b[k].rightPair(0), b[k].rightPair(1), b[k].getSign() ? 1u : 0u);
		}
		udec_detail::udec2_mul_ticks64_8_avx2_hw(ta, tb, out);
		if (count > 8) udec_detail::udec2_mul_ticks64_8_avx2_hw(ta + 8, tb + 8, out + 8);
		return;
	}
#endif
#if UDEC_HAS_AVX_IMPL
	if (eff == UDecBackend::Avx)
	{
		alignas(16) int32_t ta[16]{}, tb[16]{};
		for (size_t k = 0; k < count; ++k)
		{
			ta[k] = udec_detail::udec2_bytes_to_tick_scalar(
				a[k].leftPair(0), a[k].leftPair(1), a[k].rightPair(0), a[k].rightPair(1), a[k].getSign() ? 1u : 0u);
			tb[k] = udec_detail::udec2_bytes_to_tick_scalar(
				b[k].leftPair(0), b[k].leftPair(1), b[k].rightPair(0), b[k].rightPair(1), b[k].getSign() ? 1u : 0u);
		}
		for (size_t base = 0; base < count; base += 4)
			udec_detail::udec2_mul_ticks64_4_avx_hw(ta + base, tb + base, out + base);
		return;
	}
#endif
#if UDEC_HAS_SSE42_IMPL
	if (eff == UDecBackend::Sse42)
	{
		alignas(16) int32_t ta[16]{}, tb[16]{};
		for (size_t k = 0; k < count; ++k)
		{
			ta[k] = udec_detail::udec2_bytes_to_tick_scalar(
				a[k].leftPair(0), a[k].leftPair(1), a[k].rightPair(0), a[k].rightPair(1), a[k].getSign() ? 1u : 0u);
			tb[k] = udec_detail::udec2_bytes_to_tick_scalar(
				b[k].leftPair(0), b[k].leftPair(1), b[k].rightPair(0), b[k].rightPair(1), b[k].getSign() ? 1u : 0u);
		}
		for (size_t base = 0; base < count; base += 4)
			udec_detail::udec2_mul_ticks64_4_sse42_hw(ta + base, tb + base, out + base);
		return;
	}
#endif
#if UDEC_HAS_NEON_IMPL
	if (eff == UDecBackend::Neon)
	{
		alignas(16) int32_t ta[16]{}, tb[16]{};
		for (size_t k = 0; k < count; ++k)
		{
			ta[k] = udec_detail::udec2_bytes_to_tick_scalar(
				a[k].leftPair(0), a[k].leftPair(1), a[k].rightPair(0), a[k].rightPair(1), a[k].getSign() ? 1u : 0u);
			tb[k] = udec_detail::udec2_bytes_to_tick_scalar(
				b[k].leftPair(0), b[k].leftPair(1), b[k].rightPair(0), b[k].rightPair(1), b[k].getSign() ? 1u : 0u);
		}
		for (size_t base = 0; base < count; base += 4)
			udec_detail::udec2_mul_ticks64_4_neon_hw(ta + base, tb + base, out + base);
		return;
	}
#endif
	for (size_t k = 0; k < count; ++k)
	{
		const int64_t ta = udec_detail::udec2_bytes_to_tick_scalar(
			a[k].leftPair(0), a[k].leftPair(1), a[k].rightPair(0), a[k].rightPair(1), a[k].getSign() ? 1u : 0u);
		const int64_t tb = udec_detail::udec2_bytes_to_tick_scalar(
			b[k].leftPair(0), b[k].leftPair(1), b[k].rightPair(0), b[k].rightPair(1), b[k].getSign() ? 1u : 0u);
		out[k] = ta * tb;
	}
}

inline void udec2_mul_ticks64_chunk16(
	const UDecimal<2, 2>* a, const UDecimal<2, 2>* b, int64_t out[16], size_t count) noexcept
{
	udec2_mul_ticks64_chunk16_with_backend(a, b, out, count, udec_effective_backend());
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

#endif // !__CUDA_ARCH__

#ifdef UDEC_HAS_AVX512_IMPL
#  undef UDEC_HAS_AVX512_IMPL
#endif
#ifdef UDEC_AVX512_IMPL_NAME
#  undef UDEC_AVX512_IMPL_NAME
#endif
#ifdef UDEC_AVX512_TARGET
#  undef UDEC_AVX512_TARGET
#endif

#ifdef UDEC_HAS_AVX2_IMPL
#  undef UDEC_HAS_AVX2_IMPL
#endif
#ifdef UDEC_HAS_AVX_IMPL
#  undef UDEC_HAS_AVX_IMPL
#endif
#ifdef UDEC_HAS_SSE42_IMPL
#  undef UDEC_HAS_SSE42_IMPL
#endif
#ifdef UDEC_HAS_NEON_IMPL
#  undef UDEC_HAS_NEON_IMPL
#endif
#ifdef UDEC_HD
#  undef UDEC_HD
#endif

#endif  // UDECIMAL_INCLUDE_UDECIMAL_H_
