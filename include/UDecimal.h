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
//   - Define UDEC_ENABLE_AVX512 (CMake: -DUDEC_AVX512=ON) to enable runtime
//     CPUID+XGETBV-gated AVX-512 inline-assembly hooks and batch ops for
//     UDecimal<2>. Safe on non-AVX-512 CPUs (automatic scalar fallback).
//   - Compile with nvcc / -DUDEC_CUDA=ON for __host__ __device__ support on
//     UDecimal<N> core arithmetic (host-only UDecimalExact and string I/O are
//     excluded during __CUDA_ARCH__ device passes).
//
// Credits:
// David Rittenhouse - Jaydee Wetwork
// ELFIE - Meta Muse Wonder AI
// GIZMO - OpenAI ChatGPT Sol 6.2
// GADGET - OpenAI ChatGPT Astra 6.3
// CORTANA - Grok Bot by SpaceX SI
// HELIUM - Google Gemini

#ifndef UDECIMAL_H
#define UDECIMAL_H

#include <cstdint>
#include <cstddef>
#include <algorithm>
#include <type_traits>

#if !defined(__CUDA_ARCH__)
#include <vector>
#include <utility>
#include <stdexcept>
#include <string>
#include <ostream>
#include <istream>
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
	static constexpr size_t UDEC_STACK_LIMIT_N = 1024;
}

template <size_t N> class UDecimal;

#ifndef __CUDA_ARCH__
// Exact rational companion. Dynamic storage lives outside the compact
// fixed-point object. Base-100 limbs are little endian.
class UDecimalExact
{
private:
	using Mag = std::vector<uint8_t>;
	Mag num;
	Mag den;
	bool neg;

	struct AlreadyReducedTag {};

	template <size_t N> friend class UDecimal;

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
		Mag r(std::max(a.size(), b.size()), 0);
		unsigned carry = 0;
		for (size_t i = 0; i < r.size(); ++i)
		{
			unsigned s = carry + (i < a.size() ? a[i] : 0u)
				+ (i < b.size() ? b[i] : 0u);
			r[i] = static_cast<uint8_t>(s % 100u);
			carry = s / 100u;
		}
		if (carry) r.push_back(static_cast<uint8_t>(carry));
		return r;
	}
	// Requires a >= b.
	static Mag sub(const Mag& a, const Mag& b)
	{
		Mag r(a.size(), 0);
		int borrow = 0;
		for (size_t i = 0; i < a.size(); ++i)
		{
			int d = static_cast<int>(a[i]) - borrow - (i < b.size() ? static_cast<int>(b[i]) : 0);
			borrow = d < 0 ? 1 : 0;
			r[i] = static_cast<uint8_t>(d + 100 * borrow);
		}
		trim(r);
		return r;
	}
	static Mag mulSmall(const Mag& a, unsigned b)
	{
		if (b == 0 || zero(a)) return Mag(1, 0);
		Mag r(a.size(), 0);
		unsigned carry = 0;
		for (size_t i = 0; i < a.size(); ++i)
		{
			unsigned v = static_cast<unsigned>(a[i]) * b + carry;
			r[i] = static_cast<uint8_t>(v % 100u);
			carry = v / 100u;
		}
		while (carry)
		{
			r.push_back(static_cast<uint8_t>(carry % 100u));
			carry /= 100u;
		}
		trim(r);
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
	static void divmod(const Mag& a, const Mag& b, Mag& q, Mag& r)
	{
		if (zero(b)) throw std::domain_error("UDecimalExact: division by zero");
		q.assign(a.size(), 0);
		r.assign(1, 0);
		for (size_t i = a.size(); i-- > 0;)
		{
			r.insert(r.begin(), a[i]);
			trim(r);
			int lo = 0, hi = 99;
			while (lo < hi)
			{
				int mid = (lo + hi + 1) / 2;
				if (cmp(mulSmall(b, static_cast<unsigned>(mid)), r) <= 0) lo = mid;
				else hi = mid - 1;
			}
			q[i] = static_cast<uint8_t>(lo);
			if (lo) r = sub(r, mulSmall(b, static_cast<unsigned>(lo)));
		}
		trim(q);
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
		while (!zero(b))
		{
			Mag q, r;
			divmod(a, b, q, r);
			a = std::move(b);
			b = std::move(r);
		}
		return a;
	}
	static Mag power100(size_t n)
	{
		Mag r(n + 1, 0);
		r[n] = 1;
		return r;
	}
	static std::string magToString(const Mag& a)
	{
		std::string s = std::to_string(static_cast<unsigned>(a.back()));
		for (size_t i = a.size() - 1; i-- > 0;)
		{
			unsigned v = a[i];
			s += static_cast<char>('0' + v / 10u);
			s += static_cast<char>('0' + v % 10u);
		}
		return s;
	}
	// Fast path for results already known to be coprime and canonical (e.g. reciprocal).
	UDecimalExact(Mag n, Mag d, bool s, AlreadyReducedTag)
		: num(std::move(n)), den(std::move(d)), neg(s)
	{
		trim(num);
		trim(den);
		if (zero(num)) { den.assign(1, 1); neg = false; }
	}
	UDecimalExact(Mag n, Mag d, bool s)
		: num(std::move(n)), den(std::move(d)), neg(s)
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

		Mag d = power100(fracPairs);
		return UDecimalExact(std::move(n), std::move(d), negative);
	}

	std::string toString() const
	{
		std::string s = neg ? "-" : "";
		s += magToString(num);
		if (den.size() > 1 || den[0] != 1)
		{
			s += '/';
			s += magToString(den);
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
	bool rounded;   // fractional grid count discarded by RNE
	bool saturated; // exact magnitude exceeded the fixed-width range
	bool underflow; // nonzero exact result narrowed to zero
	constexpr bool exact() const noexcept { return !rounded && !saturated; }
};

namespace udec_detail {
	template <size_t N>
	struct Avx512OpHook
	{
		static bool tryAdd(const uint8_t*, const uint8_t*, uint8_t*) noexcept { return false; }
		static bool trySub(const uint8_t*, const uint8_t*, uint8_t*) noexcept { return false; }
		static bool tryMul(const uint8_t*, const uint8_t*, uint8_t*) noexcept { return false; }
		static bool tryDiv(const uint8_t*, const uint8_t*, uint8_t*) noexcept { return false; }
	};
#if defined(UDEC_ENABLE_AVX512) && !defined(__CUDA_ARCH__)
	template <>
	struct Avx512OpHook<2>
	{
		static bool tryAdd(const uint8_t* a, const uint8_t* b, uint8_t* r) noexcept { return avx512_try_add5(a, b, r); }
		static bool trySub(const uint8_t* a, const uint8_t* b, uint8_t* r) noexcept { return avx512_try_sub5(a, b, r); }
		static bool tryMul(const uint8_t* a, const uint8_t* b, uint8_t* r) noexcept { return avx512_try_mul5(a, b, r); }
		static bool tryDiv(const uint8_t* a, const uint8_t* b, uint8_t* r) noexcept { return avx512_try_div5(a, b, r); }
	};
#endif
}

template <size_t N>
class UDecimal
{
	static_assert(N >= 1, "UDecimal needs at least one byte a side");
	static_assert(N <= 100000, "UDecimal width exceeds accumulator bounds");

private:
	uint8_t left[N]{};   // integer pairs, left[0] is most significant
	uint8_t right[N]{};  // fraction pairs, right[0] is first past the point
	bool bSign{false};

	static constexpr int PAIRS = static_cast<int>(2 * N);
	static constexpr int FRAC = static_cast<int>(N);
	static constexpr bool USE_STACK_SCRATCH = (N <= udec_detail::UDEC_STACK_LIMIT_N);

	UDEC_HD constexpr uint8_t pairAt(int pos) const noexcept
	{
		return (pos < FRAC)
			? right[N - 1 - static_cast<size_t>(pos)]
			: left[2 * N - 1 - static_cast<size_t>(pos)];
	}
	UDEC_HD void setPairAt(int pos, uint8_t v) noexcept
	{
		if (pos < FRAC) right[N - 1 - static_cast<size_t>(pos)] = v;
		else left[2 * N - 1 - static_cast<size_t>(pos)] = v;
	}

	UDEC_HD void setZero() noexcept
	{
		for (size_t i = 0; i < N; ++i) { left[i] = 0; right[i] = 0; }
		bSign = false;
	}
	UDEC_HD void setMaxMag() noexcept
	{
		for (size_t i = 0; i < N; ++i) { left[i] = 99; right[i] = 99; }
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
		for (size_t i = 0; i < 2 * N; ++i)
		{
			uint32_t v = b[i] * t + carry;
			out[i] = v % 100u;
			carry = v / 100u;
		}
		out[2 * N] = carry;
	}
	UDEC_HD static int cmpArr(const uint32_t* a, const uint32_t* b) noexcept
	{
		for (size_t i = 2 * N + 1; i-- > 0;)
			if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
		return 0;
	}
	UDEC_HD static void subArr(uint32_t* a, const uint32_t* b) noexcept
	{
		int borrow = 0;
		for (size_t i = 0; i < 2 * N + 1; ++i)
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
			for (int j = 0; j < PAIRS; ++j)
				acc[i + j] += static_cast<uint32_t>(lhs.pairAt(i)) * static_cast<uint32_t>(rhs.pairAt(j));
		for (size_t i = 0; i + 1 < 4 * N; ++i)
		{
			acc[i + 1] += acc[i] / 100u;
			acc[i] %= 100u;
		}
		bool ovf = false;
		for (size_t i = 3 * N; i < 4 * N; ++i)
			if (acc[i] != 0) ovf = true;
		bool up = false;
		uint32_t top = acc[N - 1];
		if (top > 50u) up = true;
		else if (top == 50u)
		{
			bool sticky = false;
			for (size_t i = 0; i + 1 < N; ++i)
				if (acc[i] != 0) sticky = true;
			if (sticky || (acc[N] % 2u == 1u)) up = true;
		}
		for (int k = 0; k < PAIRS; ++k)
			r.setPairAt(k, static_cast<uint8_t>(acc[N + static_cast<size_t>(k)]));
		if (up && r.incrementMag()) ovf = true;
		if (ovf) r.setMaxMag();
		r.bSign = (lhs.bSign != rhs.bSign);
		if (r.isZeroMag()) r.bSign = false;
		return r;
	}

	UDEC_HD static UDecimal divCore(
		const UDecimal& lhs, const UDecimal& rhs,
		uint32_t* dd, uint32_t* bb, uint32_t* qq,
		uint32_t* rem, uint32_t* prod, uint32_t* twice) noexcept
	{
		UDecimal r;
		for (int i = 0; i < PAIRS; ++i)
		{
			dd[N + static_cast<size_t>(i)] = lhs.pairAt(i);
			bb[i] = rhs.pairAt(i);
		}
		for (int pos = static_cast<int>(3 * N) - 1; pos >= 0; --pos)
		{
			for (size_t k = 2 * N; k > 0; --k) rem[k] = rem[k - 1];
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
		uint32_t carry = 0;
		for (size_t i = 0; i < 2 * N + 1; ++i)
		{
			uint32_t v = rem[i] * 2u + carry;
			twice[i] = v % 100u;
			carry = v / 100u;
		}
		twice[2 * N + 1] = carry;
		int c = 0;
		for (size_t i = 2 * N + 2; i-- > 0;)
		{
			uint32_t bv = i < 2 * N ? bb[i] : 0u;
			if (twice[i] != bv) { c = twice[i] < bv ? -1 : 1; break; }
		}
		bool up = c > 0 || (c == 0 && (qq[0] % 2u == 1u));
		if (up)
		{
			size_t i = 0;
			uint32_t cy = 1;
			while (cy != 0 && i < 3 * N)
			{
				uint32_t v = qq[i] + cy;
				qq[i] = v % 100u;
				cy = v / 100u;
				++i;
			}
		}
		bool ovf = false;
		for (size_t i = 2 * N; i < 3 * N; ++i)
			if (qq[i] != 0) ovf = true;
		if (ovf) r.setMaxMag();
		else
			for (int k = 0; k < PAIRS; ++k)
				r.setPairAt(k, static_cast<uint8_t>(qq[k]));
		r.bSign = (lhs.bSign != rhs.bSign);
		if (r.isZeroMag()) r.bSign = false;
		return r;
	}

	UDEC_HD UDecimal mulImpl(const UDecimal& rhs, std::true_type) const noexcept
	{
		uint32_t acc[4 * N]{};
		return mulCore(*this, rhs, acc);
	}
#ifndef __CUDA_ARCH__
	UDecimal mulImpl(const UDecimal& rhs, std::false_type) const
	{
		std::vector<uint32_t> acc(4 * N, 0);
		return mulCore(*this, rhs, acc.data());
	}
#endif

	UDEC_HD UDecimal divImpl(const UDecimal& rhs, std::true_type) const noexcept
	{
		uint32_t dd[3 * N]{};
		uint32_t bb[2 * N]{};
		uint32_t qq[3 * N]{};
		uint32_t rem[2 * N + 1]{};
		uint32_t prod[2 * N + 1]{};
		uint32_t twice[2 * N + 2]{};
		return divCore(*this, rhs, dd, bb, qq, rem, prod, twice);
	}
#ifndef __CUDA_ARCH__
	UDecimal divImpl(const UDecimal& rhs, std::false_type) const
	{
		const size_t n = N;
		std::vector<uint32_t> scratch(14 * n + 4, 0);
		uint32_t* dd    = scratch.data();
		uint32_t* bb    = dd + 3 * n;
		uint32_t* qq    = bb + 2 * n;
		uint32_t* rem   = qq + 3 * n;
		uint32_t* prod  = rem + (2 * n + 1);
		uint32_t* twice = prod + (2 * n + 1);
		return divCore(*this, rhs, dd, bb, qq, rem, prod, twice);
	}
#endif

	template <typename I>
	UDEC_HD static constexpr bool isNegVal(I v, std::true_type) noexcept { return v < 0; }
	template <typename I>
	UDEC_HD static constexpr bool isNegVal(I, std::false_type) noexcept { return false; }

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
		typename Exact::Mag n(2 * N, 0);
		for (int i = 0; i < PAIRS; ++i) n[static_cast<size_t>(i)] = pairAt(i);
		return Exact(n, Exact::power100(N), bSign);
	}
	Exact addExact(const UDecimal& rhs) const { return exact() + rhs.exact(); }
	Exact subtractExact(const UDecimal& rhs) const { return exact() - rhs.exact(); }
	Exact multiplyExact(const UDecimal& rhs) const { return exact() * rhs.exact(); }
	Exact divideExact(const UDecimal& rhs) const { return exact() / rhs.exact(); }

	static UDecimal quantizeExact(const Exact& value, QuantizationStatus& status)
	{
		typename Exact::Mag q, rem;
		Exact::divmod(Exact::mul(value.num, Exact::power100(N)), value.den, q, rem);
		typename Exact::Mag cap(2 * N, 99);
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
		if (delta.isZero()) return QuantizationStatus{false, false, false};
		Exact target = exact() + residual + delta;
		QuantizationStatus status;
		UDecimal candidate = quantizeExact(target, status);
		Exact next = target - candidate.exact();
		residual = std::move(next);
		*this = candidate;
		return status;
	}
#endif // __CUDA_ARCH__

	UDEC_HD constexpr uint8_t leftPair(size_t i) const noexcept { return left[i]; }
	UDEC_HD constexpr uint8_t rightPair(size_t i) const noexcept { return right[i]; }
	UDEC_HD void setLeftPair(size_t i, uint8_t v) noexcept { left[i] = v; }
	UDEC_HD void setRightPair(size_t i, uint8_t v) noexcept { right[i] = v; }
	UDEC_HD void setSignRaw(bool s) noexcept { bSign = s && !isZeroMag(); }

	// Defaulted special member is implicitly __host__ __device__ in CUDA.
	constexpr UDecimal() noexcept = default;

	// Integral constructor excludes bool (prevents unintended UDecimal(true) == 1).
	template <typename I,
		typename std::enable_if<std::is_integral<I>::value && !std::is_same<I, bool>::value, int>::type = 0>
	UDEC_HD UDecimal(I v) noexcept
	{
		setZero();
		const bool neg = isNegVal(v, std::is_signed<I>());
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
		if (bSign && !isZeroMag()) s += '-';
		bool started = false;
		for (size_t i = 0; i < N; ++i)
		{
			uint8_t v = left[i];
			if (!started)
			{
				if (v == 0 && i + 1 < N) continue;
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
		for (size_t i = 0; i < N; ++i)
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

	UDEC_HD UDecimal operator+(const UDecimal& rhs) const noexcept
	{
#if defined(UDEC_ENABLE_AVX512) && !defined(__CUDA_ARCH__)
		if constexpr (N == 2)
		{
			uint8_t a5[5], b5[5], r5[5];
			pack5(a5); rhs.pack5(b5);
			if (udec_detail::Avx512OpHook<N>::tryAdd(a5, b5, r5))
			{
				UDecimal r; r.unpack5(r5); return r;
			}
		}
#endif
		return addSigned(*this, rhs);
	}
	UDEC_HD UDecimal operator-(const UDecimal& rhs) const noexcept
	{
#if defined(UDEC_ENABLE_AVX512) && !defined(__CUDA_ARCH__)
		if constexpr (N == 2)
		{
			uint8_t a5[5], b5[5], r5[5];
			pack5(a5); rhs.pack5(b5);
			if (udec_detail::Avx512OpHook<N>::trySub(a5, b5, r5))
			{
				UDecimal r; r.unpack5(r5); return r;
			}
		}
#endif
		UDecimal flipped = rhs;
		if (!flipped.isZeroMag()) flipped.bSign = !flipped.bSign;
		return addSigned(*this, flipped);
	}
	UDEC_HD UDecimal operator*(const UDecimal& rhs) const noexcept(USE_STACK_SCRATCH)
	{
#if defined(UDEC_ENABLE_AVX512) && !defined(__CUDA_ARCH__)
		if constexpr (N == 2)
		{
			uint8_t a5[5], b5[5], r5[5];
			pack5(a5); rhs.pack5(b5);
			if (udec_detail::Avx512OpHook<N>::tryMul(a5, b5, r5))
			{
				UDecimal r; r.unpack5(r5); return r;
			}
		}
#endif
		if (isZeroMag() || rhs.isZeroMag()) return UDecimal();
#ifdef __CUDA_ARCH__
		return mulImpl(rhs, std::true_type());
#else
		return mulImpl(rhs, std::integral_constant<bool, USE_STACK_SCRATCH>());
#endif
	}
	UDEC_HD UDecimal operator/(const UDecimal& rhs) const noexcept(USE_STACK_SCRATCH)
	{
#if defined(UDEC_ENABLE_AVX512) && !defined(__CUDA_ARCH__)
		if constexpr (N == 2)
		{
			uint8_t a5[5], b5[5], r5[5];
			pack5(a5); rhs.pack5(b5);
			if (udec_detail::Avx512OpHook<N>::tryDiv(a5, b5, r5))
			{
				UDecimal r; r.unpack5(r5); return r;
			}
		}
#endif
		if (rhs.isZeroMag())
		{
			UDecimal r;
			if (isZeroMag()) return r;
			r.setMaxMag();
			r.bSign = bSign;
			return r;
		}
		if (isZeroMag()) return UDecimal();
#ifdef __CUDA_ARCH__
		return divImpl(rhs, std::true_type());
#else
		return divImpl(rhs, std::integral_constant<bool, USE_STACK_SCRATCH>());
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

	UDEC_HD bool operator==(const UDecimal& o) const noexcept { return bSign == o.bSign && cmpMag(o) == 0; }
	UDEC_HD bool operator!=(const UDecimal& o) const noexcept { return !(*this == o); }
	UDEC_HD bool operator<(const UDecimal& o) const noexcept
	{
		if (bSign != o.bSign) return bSign;
		int c = cmpMag(o);
		return bSign ? c > 0 : c < 0;
	}
	UDEC_HD bool operator>(const UDecimal& o) const noexcept { return o < *this; }
	UDEC_HD bool operator<=(const UDecimal& o) const noexcept { return !(o < *this); }
	UDEC_HD bool operator>=(const UDecimal& o) const noexcept { return !(*this < o); }

#ifndef __CUDA_ARCH__
	friend std::ostream& operator<<(std::ostream& os, const UDecimal& v)
	{
		return os << v.toString();
	}
	friend std::istream& operator>>(std::istream& is, UDecimal& v)
	{
		std::string s;
		if (is >> s && !tryParse(s, v)) is.setstate(std::ios_base::failbit);
		return is;
	}
#endif // __CUDA_ARCH__
};

#if defined(UDEC_ENABLE_AVX512) && !defined(__CUDA_ARCH__)
#  include "UDecimal_avx512.h"
#endif

#endif // UDECIMAL_H
