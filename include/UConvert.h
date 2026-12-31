// UConvert.h
// UConvert: the UDecimal family's universal weight-format converter
// (JD, 2026-12-30). Baseline scalar reference implementations, built on
// the bench by Elfie; the vector (SSE / AVX / AVX-512 / NEON) and CUDA
// paths that Cortana fills in later are proven against this file bit
// for bit, so exactness here outranks speed everywhere.
//
// Hub design (JD's ruling, 2026-12-30): UDecimal is the pivot. Every
// format converts INTO the hub (exact wherever the source allows) and
// OUT of the hub into any format, correctly rounded (round to nearest,
// ties to even), with the toll of any lossy step reported in the status,
// never assumed zero. The hub currency is uconv::ExactValue, whose
// finite part is a UDecimalExact (the library's exact rational type).
// Any-to-any conversion routes through the hub: one exact center, and
// every spoke proven against it.
//
// Status reporting uses the library's UDecimalQuantizationStatus
// (rounded / saturated / underflow / invalid), the same contract as
// UDecimal::quantizeExact and fromDouble.
//
// Special values: the hub carries NaN and infinities as kinds beside
// the finite exact value. NaN payloads are NOT preserved through the
// hub; encoding a NaN produces the target format's canonical NaN
// (sign preserved where the format has signed NaN encodings).
// Signed zero IS preserved through the hub: ExactValue::negative is
// the sign of a finite zero.
//
// Credits:
// David Rittenhouse - Jaydee Wetwork (direction and rulings)
// ELFIE - Meta Muse Wonder AI (baseline implementation, bench)
// CORTANA - Grok Bot by SpaceX SI (vector / CUDA fill-out, workstation)

#ifndef UDECIMAL_INCLUDE_UCONVERT_H_
#define UDECIMAL_INCLUDE_UCONVERT_H_

#include "UDecimal.h"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace uconv_detail {

// ---------- BigUint: exact unsigned integer, base 2^32, little endian ----------
// Normalized: no leading zero limbs; zero is the empty vector. Reference
// implementation: simple, obviously correct, not fast.
struct BigUint
{
	std::vector<uint32_t> w;

	void normalize()
	{
		while (!w.empty() && w.back() == 0) w.pop_back();
	}
	bool isZero() const { return w.empty(); }
	bool isEven() const { return w.empty() || (w[0] & 1u) == 0; }
	size_t bitLength() const
	{
		if (w.empty()) return 0;
		uint32_t top = w.back();
		size_t bits = (w.size() - 1) * 32;
		while (top) { ++bits; top >>= 1; }
		return bits;
	}
	bool testBit(size_t i) const
	{
		const size_t limb = i / 32;
		if (limb >= w.size()) return false;
		return (w[limb] >> (i % 32)) & 1u;
	}
	static BigUint fromU64(uint64_t v)
	{
		BigUint r;
		if (v)
		{
			r.w.push_back(static_cast<uint32_t>(v));
			if (v >> 32) r.w.push_back(static_cast<uint32_t>(v >> 32));
		}
		return r;
	}
};

inline int bigCmp(const BigUint& a, const BigUint& b)
{
	if (a.w.size() != b.w.size()) return a.w.size() < b.w.size() ? -1 : 1;
	for (size_t i = a.w.size(); i-- > 0;)
		if (a.w[i] != b.w[i]) return a.w[i] < b.w[i] ? -1 : 1;
	return 0;
}

inline BigUint bigAdd(const BigUint& a, const BigUint& b)
{
	BigUint r;
	const size_t n = a.w.size() > b.w.size() ? a.w.size() : b.w.size();
	r.w.assign(n, 0);
	uint64_t carry = 0;
	for (size_t i = 0; i < n; ++i)
	{
		uint64_t s = carry + (i < a.w.size() ? a.w[i] : 0u) + (i < b.w.size() ? b.w[i] : 0u);
		r.w[i] = static_cast<uint32_t>(s);
		carry = s >> 32;
	}
	if (carry) r.w.push_back(static_cast<uint32_t>(carry));
	r.normalize();
	return r;
}

// Requires a >= b.
inline BigUint bigSub(const BigUint& a, const BigUint& b)
{
	BigUint r;
	r.w.assign(a.w.size(), 0);
	int64_t borrow = 0;
	for (size_t i = 0; i < a.w.size(); ++i)
	{
		int64_t d = static_cast<int64_t>(a.w[i]) - borrow - (i < b.w.size() ? static_cast<int64_t>(b.w[i]) : 0);
		if (d < 0) { d += int64_t{1} << 32; borrow = 1; }
		else borrow = 0;
		r.w[i] = static_cast<uint32_t>(d);
	}
	r.normalize();
	return r;
}

inline BigUint bigMul(const BigUint& a, const BigUint& b)
{
	if (a.isZero() || b.isZero()) return BigUint{};
	BigUint r;
	r.w.assign(a.w.size() + b.w.size(), 0);
	for (size_t i = 0; i < a.w.size(); ++i)
	{
		uint64_t carry = 0;
		for (size_t j = 0; j < b.w.size(); ++j)
		{
			uint64_t cur = r.w[i + j] + static_cast<uint64_t>(a.w[i]) * b.w[j] + carry;
			r.w[i + j] = static_cast<uint32_t>(cur);
			carry = cur >> 32;
		}
		r.w[i + b.w.size()] = static_cast<uint32_t>(carry);
	}
	r.normalize();
	return r;
}

inline BigUint bigMulU32(const BigUint& a, uint32_t m)
{
	if (m == 0 || a.isZero()) return BigUint{};
	BigUint r;
	r.w.assign(a.w.size(), 0);
	uint64_t carry = 0;
	for (size_t i = 0; i < a.w.size(); ++i)
	{
		uint64_t cur = static_cast<uint64_t>(a.w[i]) * m + carry;
		r.w[i] = static_cast<uint32_t>(cur);
		carry = cur >> 32;
	}
	if (carry) r.w.push_back(static_cast<uint32_t>(carry));
	r.normalize();
	return r;
}

// Quotient and remainder by a nonzero 32-bit divisor.
inline BigUint bigDivmodU32(const BigUint& a, uint32_t d, uint32_t& rem)
{
	BigUint q;
	q.w.assign(a.w.size(), 0);
	uint64_t cur = 0;
	for (size_t i = a.w.size(); i-- > 0;)
	{
		cur = (cur << 32) | a.w[i];
		q.w[i] = static_cast<uint32_t>(cur / d);
		cur %= d;
	}
	rem = static_cast<uint32_t>(cur);
	q.normalize();
	return q;
}

// Shift left by k bits (k >= 0).
inline BigUint bigShl(const BigUint& a, size_t k)
{
	if (a.isZero()) return BigUint{};
	const size_t limbs = k / 32;
	const unsigned bits = static_cast<unsigned>(k % 32);
	BigUint r;
	r.w.assign(limbs, 0);
	uint32_t carry = 0;
	for (size_t i = 0; i < a.w.size(); ++i)
	{
		uint64_t cur = (static_cast<uint64_t>(a.w[i]) << bits) | carry;
		r.w.push_back(static_cast<uint32_t>(cur));
		carry = static_cast<uint32_t>(cur >> 32);
	}
	if (carry) r.w.push_back(carry);
	r.normalize();
	return r;
}

// Full division: q = a / b, r = a % b. b must be nonzero. Binary long
// division: slow and obviously correct, which is the baseline's job.
inline void bigDivmod(const BigUint& a, const BigUint& b, BigUint& q, BigUint& r)
{
	q = BigUint{};
	r = BigUint{};
	if (bigCmp(a, b) < 0) { r = a; return; }
	const size_t shift = a.bitLength() - b.bitLength();
	BigUint denom = bigShl(b, shift);
	r = a;
	q.w.assign(shift / 32 + 1, 0);
	for (size_t i = shift + 1; i-- > 0;)
	{
		if (bigCmp(r, denom) >= 0)
		{
			r = bigSub(r, denom);
			q.w[i / 32] |= uint32_t{1} << (i % 32);
		}
		// denom >>= 1
		uint32_t carry = 0;
		for (size_t j = denom.w.size(); j-- > 0;)
		{
			uint32_t next = denom.w[j] & 1u;
			denom.w[j] = (denom.w[j] >> 1) | (carry << 31);
			carry = next;
		}
		denom.normalize();
	}
	q.normalize();
	r.normalize();
}

inline BigUint bigPow10(unsigned n)
{
	BigUint r = BigUint::fromU64(1);
	while (n >= 9) { r = bigMulU32(r, 1000000000u); n -= 9; }
	uint32_t m = 1;
	while (n--) m *= 10u;
	return bigMulU32(r, m);
}

// Low 64 bits of a BigUint (callers guarantee the value fits).
inline uint64_t bigToU64(const BigUint& a)
{
	uint64_t r = 0;
	if (!a.w.empty()) r = a.w[0];
	if (a.w.size() > 1) r |= static_cast<uint64_t>(a.w[1]) << 32;
	return r;
}

inline std::string bigToDecimal(const BigUint& a)
{
	if (a.isZero()) return "0";
	BigUint cur = a;
	std::string out;
	while (!cur.isZero())
	{
		uint32_t rem = 0;
		cur = bigDivmodU32(cur, 1000000000u, rem);
		char chunk[16];
		if (cur.isZero())
			std::snprintf(chunk, sizeof(chunk), "%u", rem);
		else
			std::snprintf(chunk, sizeof(chunk), "%09u", rem);
		out = std::string(chunk) + out;
	}
	return out;
}

inline BigUint bigFromDecimal(const std::string& s)
{
	BigUint r;
	for (char c : s)
	{
		if (c < '0' || c > '9') continue;
		r = bigAdd(bigMulU32(r, 10u), BigUint::fromU64(static_cast<uint64_t>(c - '0')));
	}
	return r;
}

// ---------- Rat: exact rational magnitude, value = num / den, den >= 1 ----------
struct Rat
{
	BigUint num;
	BigUint den = BigUint::fromU64(1);
	bool isZero() const { return num.isZero(); }
};

// Exact decimal expansion of a Rat whose denominator has the form
// 2^a * 5^b (true of every decoder in this file: binary formats give
// 2^k, the UDEC formats give 10^k, integers give 1). Returned as a
// plain decimal string UDecimalExact::fromDecimal accepts.
inline std::string ratToDecimalString(const Rat& v)
{
	if (v.num.isZero()) return "0";
	BigUint den = v.den;
	unsigned a = 0, b = 0;
	for (;;)
	{
		uint32_t rem = 0;
		BigUint q = bigDivmodU32(den, 2u, rem);
		if (rem) break;
		den = q; ++a;
		if (den.isZero()) break;
	}
	while (!(den.w.size() == 1 && den.w[0] == 1))
	{
		uint32_t rem = 0;
		BigUint q = bigDivmodU32(den, 5u, rem);
		if (rem) break;
		den = q; ++b;
	}
	// den must now be 1; every Rat built by this file satisfies it.
	const unsigned m = a > b ? a : b;
	BigUint scaled = v.num;
	for (unsigned i = a; i < m; ++i) scaled = bigMulU32(scaled, 2u);
	for (unsigned i = b; i < m; ++i) scaled = bigMulU32(scaled, 5u);
	std::string digits = bigToDecimal(scaled);
	if (m == 0) return digits;
	if (digits.size() <= m) digits = std::string(m - digits.size() + 1, '0') + digits;
	return digits.substr(0, digits.size() - m) + "." + digits.substr(digits.size() - m);
}

// Parse a UDecimalExact::toString() result ("-p", "p", "-p/q", "p/q")
// into sign and magnitude Rat.
inline void ratFromExactString(const std::string& s, bool& neg, Rat& out)
{
	neg = !s.empty() && s[0] == '-';
	const size_t slash = s.find('/');
	if (slash == std::string::npos)
	{
		out.num = bigFromDecimal(s);
		out.den = BigUint::fromU64(1);
	}
	else
	{
		out.num = bigFromDecimal(s.substr(0, slash));
		out.den = bigFromDecimal(s.substr(slash + 1));
	}
	if (out.num.isZero()) neg = false;
}

// Rounds num / den to the nearest integer, ties to even. Sets
// discarded=true when a nonzero remainder was dropped.
inline BigUint ratRoundRNE(const BigUint& num, const BigUint& den, bool& discarded)
{
	BigUint q, r;
	bigDivmod(num, den, q, r);
	discarded = !r.isZero();
	if (discarded)
	{
		const int half = bigCmp(bigShl(r, 1), den);
		if (half > 0 || (half == 0 && !q.isEven()))
			q = bigAdd(q, BigUint::fromU64(1));
	}
	return q;
}

// Compares num / den against 2^e (e may be negative): -1, 0, 1.
inline int ratCmpPow2(const BigUint& num, const BigUint& den, int e)
{
	if (e >= 0) return bigCmp(num, bigShl(den, static_cast<size_t>(e)));
	return bigCmp(bigShl(num, static_cast<size_t>(-e)), den);
}

// floor(log2(num / den)) for a positive rational.
inline int ratFloorLog2(const BigUint& num, const BigUint& den)
{
	int e = static_cast<int>(num.bitLength()) - static_cast<int>(den.bitLength());
	if (ratCmpPow2(num, den, e) < 0) --e;
	return e;
}

} // namespace uconv_detail

namespace uconv {

// ---------- The hub value ----------
enum class Kind
{
	Finite,
	Infinite,
	NaN
};

// The hub currency. `value` is the finite MAGNITUDE (always >= 0);
// `negative` carries the sign for every kind, including finite zero
// (so signed zero survives the hub) and infinities. NaN payloads are
// not preserved; `negative` on a NaN is the decoded sign bit, kept so
// encoders can reproduce a signed canonical NaN where formats have one.
struct ExactValue
{
	Kind kind = Kind::Finite;
	bool negative = false;
	UDecimalExact value;

	static ExactValue finite(const UDecimalExact& magnitude, bool neg)
	{
		ExactValue v;
		v.kind = Kind::Finite;
		v.value = magnitude.getSign() ? -magnitude : magnitude;
		v.negative = neg;
		return v;
	}
	static ExactValue zero(bool neg)
	{
		ExactValue v;
		v.kind = Kind::Finite;
		v.negative = neg;
		return v;
	}
	static ExactValue inf(bool neg)
	{
		ExactValue v;
		v.kind = Kind::Infinite;
		v.negative = neg;
		return v;
	}
	static ExactValue nan(bool neg)
	{
		ExactValue v;
		v.kind = Kind::NaN;
		v.negative = neg;
		return v;
	}
	bool isZero() const { return kind == Kind::Finite && value.isZero(); }
};

using Status = UDecimalQuantizationStatus;

namespace detail {
	using namespace uconv_detail;

	inline ExactValue exactFromRat(const Rat& mag, bool neg)
	{
		ExactValue v;
		v.kind = Kind::Finite;
		v.negative = neg;
		v.value = UDecimalExact::fromDecimal(ratToDecimalString(mag));
		return v;
	}

	inline void ratFromExact(const ExactValue& v, Rat& mag)
	{
		bool neg = false;
		ratFromExactString(v.value.toString(), neg, mag);
	}

	// ---------- Generic IEEE-style binary float codec ----------
	// Sign-magnitude formats described by field widths. Two special
	// value conventions are covered:
	//   hasInf: exponent field all ones with zero fraction is Inf,
	//     nonzero fraction is NaN (FP64/32/16, BF16, TF32, E5M2, E3M2).
	//   nanAtTopMantissa: no Inf; at the all-ones exponent field the
	//     all-ones fraction is NaN and every other fraction is a finite
	//     normal (E4M3, E2M3). emaxField is then the all-ones field.
	// Neither flag: every pattern is a finite number (E2M1).
	struct FpSpec
	{
		int expBits;
		int mantBits;
		int bias;
		int emaxField;
		bool hasInf;
		bool nanAtTopMantissa;
		bool hasNaN;
	};

	inline uint64_t fpMaxFiniteCode(const FpSpec& s)
	{
		const uint64_t expMask = (uint64_t{1} << s.expBits) - 1;
		const uint64_t fracMask = (uint64_t{1} << s.mantBits) - 1;
		if (s.hasInf) return ((expMask - 1) << s.mantBits) | fracMask;
		if (s.nanAtTopMantissa) return (expMask << s.mantBits) | (fracMask - 1);
		return (expMask << s.mantBits) | fracMask;
	}

	inline ExactValue fpDecode(const FpSpec& s, uint64_t bits)
	{
		const int total = 1 + s.expBits + s.mantBits;
		const bool neg = (bits >> (total - 1)) & 1u;
		const uint64_t expMask = (uint64_t{1} << s.expBits) - 1;
		const uint64_t fracMask = (uint64_t{1} << s.mantBits) - 1;
		const uint64_t expField = (bits >> s.mantBits) & expMask;
		const uint64_t frac = bits & fracMask;

		if (expField == expMask)
		{
			if (s.hasInf)
			{
				if (frac == 0) return ExactValue::inf(neg);
				return ExactValue::nan(neg);
			}
			if (s.nanAtTopMantissa && frac == fracMask) return ExactValue::nan(neg);
			if (!s.hasInf && !s.nanAtTopMantissa && s.hasNaN) return ExactValue::nan(neg);
		}
		Rat mag;
		if (expField == 0)
		{
			// Subnormal or zero: value = frac * 2^(1 - bias - mantBits).
			const int e = (1 - s.bias) - s.mantBits;
			mag.num = BigUint::fromU64(frac);
			if (e >= 0) { mag.num = bigShl(mag.num, static_cast<size_t>(e)); mag.den = BigUint::fromU64(1); }
			else { mag.den = bigShl(BigUint::fromU64(1), static_cast<size_t>(-e)); }
		}
		else
		{
			const int e = static_cast<int>(expField) - s.bias - s.mantBits;
			mag.num = BigUint::fromU64((uint64_t{1} << s.mantBits) | frac);
			if (e >= 0) { mag.num = bigShl(mag.num, static_cast<size_t>(e)); mag.den = BigUint::fromU64(1); }
			else { mag.den = bigShl(BigUint::fromU64(1), static_cast<size_t>(-e)); }
		}
		if (mag.isZero()) return ExactValue::zero(neg);
		return exactFromRat(mag, neg);
	}

	inline uint64_t fpEncode(const FpSpec& s, const ExactValue& v, Status& status)
	{
		status = Status{};
		const int total = 1 + s.expBits + s.mantBits;
		const uint64_t signBit = v.negative ? (uint64_t{1} << (total - 1)) : 0;
		const uint64_t expMask = (uint64_t{1} << s.expBits) - 1;
		const uint64_t fracMask = (uint64_t{1} << s.mantBits) - 1;

		if (v.kind == Kind::NaN)
		{
			status.invalid = true;
			if (s.hasInf)
				return signBit | (expMask << s.mantBits) | (uint64_t{1} << (s.mantBits - 1));
			if (s.nanAtTopMantissa)
				return signBit | (expMask << s.mantBits) | fracMask;
			// No NaN encoding exists (E2M1): pinned baseline choice,
			// flagged in the report: saturate to max magnitude.
			status.saturated = true;
			return signBit | fpMaxFiniteCode(s);
		}
		if (v.kind == Kind::Infinite)
		{
			if (s.hasInf) return signBit | (expMask << s.mantBits);
			status.saturated = true;
			return signBit | fpMaxFiniteCode(s);
		}
		if (v.isZero()) return signBit;

		Rat mag;
		ratFromExact(v, mag);
		const int emin = 1 - s.bias;
		const int emax = s.emaxField - s.bias;
		int e = ratFloorLog2(mag.num, mag.den);
		bool discarded = false;
		BigUint q;
		if (e >= emin)
		{
			// Round the significand at precision mantBits + 1.
			const int shift = e - s.mantBits;
			if (shift >= 0)
				q = ratRoundRNE(mag.num, bigShl(mag.den, static_cast<size_t>(shift)), discarded);
			else
				q = ratRoundRNE(bigShl(mag.num, static_cast<size_t>(-shift)), mag.den, discarded);
			if (q.bitLength() > static_cast<size_t>(s.mantBits + 1))
			{
				// Rounded up to 2^(mantBits+1): renormalize.
				q = bigShl(BigUint::fromU64(1), static_cast<size_t>(s.mantBits));
				++e;
			}
		}
		else
		{
			// Subnormal territory: fixed quantum 2^(emin - mantBits).
			const int shift = emin - s.mantBits;
			if (shift >= 0)
				q = ratRoundRNE(mag.num, bigShl(mag.den, static_cast<size_t>(shift)), discarded);
			else
				q = ratRoundRNE(bigShl(mag.num, static_cast<size_t>(-shift)), mag.den, discarded);
			if (q.isZero())
			{
				status.rounded = discarded;
				status.underflow = true;
				return signBit;
			}
			if (q.bitLength() > static_cast<size_t>(s.mantBits))
			{
				// Rounded up to the smallest normal.
				status.rounded = discarded;
				return signBit | (uint64_t{1} << s.mantBits);
			}
			status.rounded = discarded;
			return signBit | bigToU64(q);
		}
		status.rounded = discarded;
		if (e > emax)
		{
			status.saturated = true;
			status.rounded = true;
			if (s.hasInf) return signBit | (expMask << s.mantBits);
			return signBit | fpMaxFiniteCode(s);
		}
		const uint64_t frac = bigToU64(q) - (uint64_t{1} << s.mantBits);
		uint64_t code = signBit | (static_cast<uint64_t>(e + s.bias) << s.mantBits) | frac;
		if ((code & ~signBit) > fpMaxFiniteCode(s) && !s.hasInf)
		{
			// The E4M3 / E2M3 corner: rounding produced the reserved
			// top pattern (the NaN code). Saturate to max finite.
			code = signBit | fpMaxFiniteCode(s);
			status.saturated = true;
			status.rounded = true;
		}
		return code;
	}

	inline const FpSpec& specFp64() { static const FpSpec s{11, 52, 1023, 2046, true, false, true}; return s; }
	inline const FpSpec& specFp32() { static const FpSpec s{8, 23, 127, 254, true, false, true}; return s; }
	inline const FpSpec& specFp16() { static const FpSpec s{5, 10, 15, 30, true, false, true}; return s; }
	inline const FpSpec& specBf16() { static const FpSpec s{8, 7, 127, 254, true, false, true}; return s; }
	inline const FpSpec& specTf32() { static const FpSpec s{8, 10, 127, 254, true, false, true}; return s; }
	inline const FpSpec& specE5M2() { static const FpSpec s{5, 2, 15, 30, true, false, true}; return s; }
	inline const FpSpec& specE4M3() { static const FpSpec s{4, 3, 7, 15, false, true, true}; return s; }
	inline const FpSpec& specE3M2() { static const FpSpec s{3, 2, 3, 7, false, false, false}; return s; }
	inline const FpSpec& specE2M3() { static const FpSpec s{2, 3, 1, 3, false, false, false}; return s; }
	inline const FpSpec& specE2M1() { static const FpSpec s{2, 1, 1, 3, false, false, false}; return s; }

} // namespace detail

// ---------- Hub doors: UDecimal <-> ExactValue ----------

// The exact value of a fixed-width UDecimal, through the hub.
template <size_t L, size_t R>
inline ExactValue fromUDecimal(const UDecimal<L, R>& v)
{
	UDecimalExact e = v.exact();
	ExactValue out;
	out.kind = Kind::Finite;
	out.negative = e.getSign();
	out.value = out.negative ? -e : e;
	if (out.value.isZero()) out.negative = e.getSign();
	return out;
}

// Quantize a hub value into a fixed-width UDecimal through the
// library's own proven path (UDecimal::quantizeExact, RNE), with the
// special values handled the way fromDouble handles them: NaN becomes
// canonical zero with invalid set; an infinity saturates to the
// format's max magnitude with saturated set.
template <size_t L, size_t R>
inline UDecimal<L, R> toUDecimal(const ExactValue& v, Status& status)
{
	status = Status{};
	if (v.kind == Kind::NaN)
	{
		status.invalid = true;
		return UDecimal<L, R>{};
	}
	if (v.kind == Kind::Infinite)
	{
		// An over-range exact value quantizes to max magnitude with
		// saturated set; feed quantizeExact a value past the cap.
		std::string big(2 * (L + R) + 2, '9');
		UDecimalExact mag = UDecimalExact::fromDecimal(big);
		UDecimal<L, R> out = UDecimal<L, R>::quantizeExact(v.negative ? -mag : mag, status);
		status.saturated = true;
		status.rounded = false;
		return out;
	}
	UDecimalExact e = v.negative ? -v.value : v.value;
	return UDecimal<L, R>::quantizeExact(e, status);
}

// A hub value from a plain decimal string (exact).
inline ExactValue exactFromDecimal(const std::string& s)
{
	UDecimalExact e = UDecimalExact::fromDecimal(s);
	ExactValue out;
	out.kind = Kind::Finite;
	out.negative = e.getSign();
	out.value = out.negative ? -e : e;
	return out;
}

// ---------- Binary floating point formats ----------
// Decode is exact for every pattern. Encode is round to nearest,
// ties to even, with subnormals; overflow and special values follow
// each format's own convention (see the FpSpec notes in detail::).

inline ExactValue fp64ToExact(uint64_t bits) { return detail::fpDecode(detail::specFp64(), bits); }
inline uint64_t exactToFp64(const ExactValue& v, Status& status) { return detail::fpEncode(detail::specFp64(), v, status); }

inline ExactValue fp32ToExact(uint32_t bits) { return detail::fpDecode(detail::specFp32(), bits); }
inline uint32_t exactToFp32(const ExactValue& v, Status& status)
{
	return static_cast<uint32_t>(detail::fpEncode(detail::specFp32(), v, status));
}

inline ExactValue fp16ToExact(uint16_t bits) { return detail::fpDecode(detail::specFp16(), bits); }
inline uint16_t exactToFp16(const ExactValue& v, Status& status)
{
	return static_cast<uint16_t>(detail::fpEncode(detail::specFp16(), v, status));
}

inline ExactValue bf16ToExact(uint16_t bits) { return detail::fpDecode(detail::specBf16(), bits); }
inline uint16_t exactToBf16(const ExactValue& v, Status& status)
{
	return static_cast<uint16_t>(detail::fpEncode(detail::specBf16(), v, status));
}

// TF32 storage convention (pinned for the baseline): a TF32 value is
// carried in 32 bits with the FP32 layout, the low 13 mantissa bits
// always zero. Decode masks the low 13 bits off (hardware reads TF32
// operands from FP32 registers the same way). Encode rounds the FP32
// precision significand to 11 bits (1 hidden + 10 stored), RNE, and
// returns the FP32-layout pattern with the low 13 bits zero.
inline ExactValue tf32ToExact(uint32_t bits)
{
	return detail::fpDecode(detail::specTf32(), (bits >> 13) & 0x7FFFFu);
}
inline uint32_t exactToTf32(const ExactValue& v, Status& status)
{
	return static_cast<uint32_t>(detail::fpEncode(detail::specTf32(), v, status)) << 13;
}

// FP8, OCP definitions. E4M3: bias 7, no infinity; the all-ones
// exponent with all-ones mantissa is NaN; max finite is 448; finite
// overflow saturates to max finite (the OCP SATFINITE behavior).
// E5M2: bias 15, IEEE-style infinities and NaNs.
inline ExactValue fp8E4M3ToExact(uint8_t bits) { return detail::fpDecode(detail::specE4M3(), bits); }
inline uint8_t exactToFp8E4M3(const ExactValue& v, Status& status)
{
	return static_cast<uint8_t>(detail::fpEncode(detail::specE4M3(), v, status));
}
inline ExactValue fp8E5M2ToExact(uint8_t bits) { return detail::fpDecode(detail::specE5M2(), bits); }
inline uint8_t exactToFp8E5M2(const ExactValue& v, Status& status)
{
	return static_cast<uint8_t>(detail::fpEncode(detail::specE5M2(), v, status));
}

// ---------- Integer formats ----------
// Signed two's complement (INT8, INT4) and unsigned (UINT8, UINT4).
// Decode is exact. Encode rounds the hub value to the nearest integer
// (ties to even) and saturates to the format's range; `rounded` is set
// when a fractional remainder was discarded, `saturated` when the
// rounded integer fell outside the range. NaN converts to zero with
// invalid set; an infinity saturates with saturated set. INT4 values
// travel in an int; decode reads the low 4 bits as the pattern.

namespace detail {
	inline ExactValue intToExact(int64_t x)
	{
		ExactValue v;
		v.kind = Kind::Finite;
		v.negative = x < 0;
		const uint64_t mag = x < 0 ? ~static_cast<uint64_t>(x) + 1 : static_cast<uint64_t>(x);
		v.value = UDecimalExact::fromDecimal(std::to_string(mag));
		return v;
	}

	inline int64_t exactToInt(const ExactValue& v, int64_t lo, int64_t hi, Status& status)
	{
		status = Status{};
		if (v.kind == Kind::NaN)
		{
			status.invalid = true;
			return 0;
		}
		if (v.kind == Kind::Infinite)
		{
			status.saturated = true;
			return v.negative ? lo : hi;
		}
		Rat mag;
		ratFromExact(v, mag);
		bool discarded = false;
		BigUint q = ratRoundRNE(mag.num, mag.den, discarded);
		status.rounded = discarded;
		// Compare against the range in BigUint space, then narrow.
		const bool neg = v.negative && !q.isZero();
		if (neg)
		{
			const uint64_t limit = static_cast<uint64_t>(-(lo + 1)) + 1; // |lo|, lo < 0
			if (bigCmp(q, BigUint::fromU64(limit)) > 0)
			{
				status.saturated = true;
				return lo;
			}
			const uint64_t m = q.isZero() ? 0 : q.w[0] | (static_cast<uint64_t>(q.w.size() > 1 ? q.w[1] : 0) << 32);
			return -static_cast<int64_t>(m);
		}
		if (bigCmp(q, BigUint::fromU64(static_cast<uint64_t>(hi))) > 0)
		{
			status.saturated = true;
			return hi;
		}
		const uint64_t m = q.isZero() ? 0 : q.w[0] | (static_cast<uint64_t>(q.w.size() > 1 ? q.w[1] : 0) << 32);
		return static_cast<int64_t>(m);
	}
} // namespace detail

inline ExactValue int8ToExact(int v) { return detail::intToExact(static_cast<int8_t>(v)); }
inline int exactToInt8(const ExactValue& v, Status& status)
{
	return static_cast<int>(detail::exactToInt(v, -128, 127, status));
}
inline ExactValue uint8ToExact(unsigned v) { return detail::intToExact(static_cast<uint8_t>(v)); }
inline unsigned exactToUint8(const ExactValue& v, Status& status)
{
	return static_cast<unsigned>(detail::exactToInt(v, 0, 255, status));
}
inline ExactValue int4ToExact(int v)
{
	int x = v & 0xF;
	if (x >= 8) x -= 16;
	return detail::intToExact(x);
}
inline int exactToInt4(const ExactValue& v, Status& status)
{
	const int64_t r = detail::exactToInt(v, -8, 7, status);
	return static_cast<int>(r) & 0xF;
}
inline ExactValue uint4ToExact(unsigned v) { return detail::intToExact(v & 0xFu); }
inline unsigned exactToUint4(const ExactValue& v, Status& status)
{
	return static_cast<unsigned>(detail::exactToInt(v, 0, 15, status)) & 0xFu;
}

// ---------- UDEC16: UDecimal<1,6>, the Carl / NTSE working standard ----------
// UDEC16 values ARE hub values at width <1,6>: decode is the exact
// widening, encode is quantizeExact at <1,6>. (Naming note for the
// record: the Carl GNCK2 checkpoint scheme in gen_udec16.h is a grouped
// quantization that also carries the name UDEC16. The charter's
// definition governs here: UDEC16 is the UDecimal<1,6> scalar.)
using UDec16 = UDecimal<1, 6>;

inline ExactValue udec16ToExact(const UDec16& v) { return fromUDecimal<1, 6>(v); }
inline UDec16 exactToUdec16(const ExactValue& v, Status& status) { return toUDecimal<1, 6>(v, status); }

// ---------- UDEC32 / UDEC64: JD's wide decimal scalars ----------
// Definitions pinned to the NTSE tree (tools/plusone/u_dec_wide.h,
// byte-symmetric ruling 2026-12-26; spec research/docs/UDEC-WIDE-FORMAT.md
// in that tree):
//   UDEC32: 32 stored bytes; value = (-1)^s * (I + F * 10^-38),
//     I and F unsigned binary fields of 16 bytes each, sign in the top
//     bit of the integer field, each field capped at 10^38 - 1;
//     count N in units of 10^-38, |N| <= 10^76 - 1.
//   UDEC64: 64 stored bytes; value = (-1)^s * (I + F * 10^-77),
//     fields of 32 bytes, I capped at 10^76 - 1, F at 10^77 - 1;
//     count N in units of 10^-77, |N| <= 10^153 - 1.
// Stored bytes are the u_dec_wide store form: uint64 limbs in order,
// each little-endian, integer field first. There are no NaN or
// infinity encodings; zero is the all-zero pattern and is positive.
// Decode applies the NTSE load clamping (over-cap fields are clamped
// to their caps, and a sign bit on a zero value is dropped). Encode
// rounds the count with RNE and saturates at the cap. The NTSE native
// narrowing conversions default to stochastic rounding with _rne
// variants kept separate; UConvert's baseline is the RNE variant, per
// the charter's correctly rounded rule.

namespace detail {
	struct UDecWideSpec
	{
		unsigned places;     // P: fraction decimal places
		unsigned fieldLimbs; // uint64 limbs per field
		const char* intCap;  // decimal string of the integer field cap
		const char* fracCap; // decimal string of the fraction field cap
		const char* countCap;// decimal string of the total count cap
	};

	inline const UDecWideSpec& specUdec32()
	{
		static const UDecWideSpec s{38, 2,
			"99999999999999999999999999999999999999",
			"99999999999999999999999999999999999999",
			"9999999999999999999999999999999999999999999999999999999999999999999999999999"};
		return s;
	}
	inline const UDecWideSpec& specUdec64()
	{
		static const UDecWideSpec s{77, 4,
			"9999999999999999999999999999999999999999999999999999999999999999999999999999",
			"99999999999999999999999999999999999999999999999999999999999999999999999999999",
			"999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999"};
		return s;
	}

	inline void bytesToLimbs(const uint8_t* bytes, uint64_t* limbs, unsigned n)
	{
		for (unsigned i = 0; i < n; ++i)
		{
			uint64_t v = 0;
			for (int j = 7; j >= 0; --j) v = (v << 8) | bytes[i * 8 + j];
			limbs[i] = v;
		}
	}
	inline void limbsToBytes(const uint64_t* limbs, uint8_t* bytes, unsigned n)
	{
		for (unsigned i = 0; i < n; ++i)
			for (unsigned j = 0; j < 8; ++j)
				bytes[i * 8 + j] = static_cast<uint8_t>(limbs[i] >> (8 * j));
	}
	inline BigUint limbsToBig(const uint64_t* limbs, unsigned n)
	{
		BigUint r;
		for (unsigned i = n; i-- > 0;)
		{
			r = bigAdd(bigShl(r, 64), BigUint::fromU64(limbs[i]));
		}
		return r;
	}
	inline void bigToLimbs(const BigUint& v, uint64_t* limbs, unsigned n)
	{
		for (unsigned i = 0; i < n; ++i)
		{
			uint64_t lo = 0, hi = 0;
			if (2 * i < v.w.size()) lo = v.w[2 * i];
			if (2 * i + 1 < v.w.size()) hi = v.w[2 * i + 1];
			limbs[i] = lo | (hi << 32);
		}
	}

	inline ExactValue udecWideDecode(const UDecWideSpec& s, const uint8_t* bytes, Status* status = nullptr)
	{
		if (status) *status = Status{};
		const unsigned fl = s.fieldLimbs;
		std::vector<uint64_t> limbs(2 * fl, 0);
		bytesToLimbs(bytes, limbs.data(), 2 * fl);
		const bool neg = (limbs[fl - 1] >> 63) != 0;
		limbs[fl - 1] &= 0x7fffffffffffffffull;
		BigUint iPart = limbsToBig(limbs.data(), fl);
		BigUint fPart = limbsToBig(limbs.data() + fl, fl);
		const BigUint iCap = bigFromDecimal(s.intCap);
		const BigUint fCap = bigFromDecimal(s.fracCap);
		if (bigCmp(iPart, iCap) > 0) { iPart = iCap; if (status) { status->invalid = true; status->saturated = true; } }
		if (bigCmp(fPart, fCap) > 0) { fPart = fCap; if (status) { status->invalid = true; status->saturated = true; } }
		const BigUint scale = bigPow10(s.places);
		Rat mag;
		mag.num = bigAdd(bigMul(iPart, scale), fPart);
		mag.den = scale;
		if (mag.isZero()) return ExactValue::zero(false);
		return exactFromRat(mag, neg);
	}

	inline void udecWideEncode(const UDecWideSpec& s, const ExactValue& v, Status& status, uint8_t* bytes)
	{
		status = Status{};
		const unsigned fl = s.fieldLimbs;
		std::vector<uint64_t> limbs(2 * fl, 0);
		if (v.kind == Kind::NaN)
		{
			status.invalid = true;
			limbsToBytes(limbs.data(), bytes, 2 * fl);
			return;
		}
		const BigUint cap = bigFromDecimal(s.countCap);
		const BigUint scale = bigPow10(s.places);
		BigUint count;
		if (v.kind == Kind::Infinite)
		{
			status.saturated = true;
			count = cap;
		}
		else
		{
			Rat mag;
			ratFromExact(v, mag);
			bool discarded = false;
			count = ratRoundRNE(bigMul(mag.num, scale), mag.den, discarded);
			status.rounded = discarded;
			if (!v.isZero() && count.isZero()) status.underflow = true;
			if (bigCmp(count, cap) > 0)
			{
				count = cap;
				status.saturated = true;
			}
		}
		BigUint iPart, fPart;
		bigDivmod(count, scale, iPart, fPart);
		bigToLimbs(iPart, limbs.data(), fl);
		bigToLimbs(fPart, limbs.data() + fl, fl);
		if (v.negative && !count.isZero()) limbs[fl - 1] |= 0x8000000000000000ull;
		limbsToBytes(limbs.data(), bytes, 2 * fl);
	}
} // namespace detail

inline ExactValue udec32ToExact(const uint8_t bytes[32], Status* status = nullptr)
{
	return detail::udecWideDecode(detail::specUdec32(), bytes, status);
}
inline void exactToUdec32(const ExactValue& v, Status& status, uint8_t bytes[32])
{
	detail::udecWideEncode(detail::specUdec32(), v, status, bytes);
}
inline ExactValue udec64ToExact(const uint8_t bytes[64], Status* status = nullptr)
{
	return detail::udecWideDecode(detail::specUdec64(), bytes, status);
}
inline void exactToUdec64(const ExactValue& v, Status& status, uint8_t bytes[64])
{
	detail::udecWideEncode(detail::specUdec64(), v, status, bytes);
}

// ---------- MX formats: OCP microscaling, scalar block conversion ----------
// Pinned scheme (OCP MX Specification v1.0, as implemented here):
//   A block is 32 elements sharing one 8-bit scale byte. The scale is
//   E8M0: byte b in 0..254 means 2^(b - 127); byte 255 is NaN.
//   Element formats: MXFP8 with E4M3 or E5M2 elements; MXFP6 with
//   E3M2 or E2M3 elements; MXFP4 with E2M1 elements packed two per
//   byte, the even-indexed element in the low nibble.
//   Element value = scale * element code value; a NaN scale makes
//   every element NaN at the hub level.
// Encode scale selection (the reference conversion procedure):
//   1. If any lane is NaN and the element format has a NaN encoding:
//      scale byte 255, every element the canonical NaN, invalid set.
//      (For E2M1, which has no NaN encoding: the scale is chosen from
//      the finite lanes as usual, NaN lanes saturate to max magnitude
//      with invalid set. Flagged in the report.)
//   2. Infinities in formats that have them are encoded as infinity
//      elements and do not take part in scale selection. In formats
//      without infinity, an infinite lane saturates its element to
//      max magnitude and does not take part in scale selection.
//   3. Let amax be the largest finite lane magnitude. If amax is zero
//      (or there are no finite lanes), the scale byte is 0.
//   4. Otherwise the shared exponent starts at
//      floor(log2(amax)) - EMAXE, where EMAXE is the unbiased exponent
//      of the element format's top binade (E4M3: 8, E5M2: 15,
//      E3M2: 3, E2M3: 2, E2M1: 2), clamped to [-127, 127]. If any
//      finite lane then rounds past the element format's max finite,
//      the shared exponent is incremented and the block re-encoded,
//      until no lane saturates from the scale choice or the exponent
//      reaches 127 (lanes then saturate, with saturated set).
//   5. Each element is its lane scaled by 2^-sharedExp, encoded with
//      the element codec (RNE, subnormals, per-format saturation).
// Decode of a block with scale byte 255 yields 32 hub NaNs for the
// NaN-capable formats; for E2M1 it also yields hub NaNs (the hub can
// carry what the element format cannot encode).

enum class MxKind
{
	Fp8E4M3,
	Fp8E5M2,
	Fp6E3M2,
	Fp6E2M3,
	Fp4E2M1
};

namespace detail {
	struct MxSpec
	{
		const FpSpec* elem;
		int elemBits;
		int emaxExp; // unbiased exponent of the element top binade
	};

	inline const MxSpec& mxSpec(MxKind k)
	{
		static const MxSpec s8a{&specE4M3(), 8, 8};
		static const MxSpec s8b{&specE5M2(), 8, 15};
		static const MxSpec s6a{&specE3M2(), 6, 4};
		static const MxSpec s6b{&specE2M3(), 6, 2};
		static const MxSpec s4{&specE2M1(), 4, 2};
		switch (k)
		{
		case MxKind::Fp8E4M3: return s8a;
		case MxKind::Fp8E5M2: return s8b;
		case MxKind::Fp6E3M2: return s6a;
		case MxKind::Fp6E2M3: return s6b;
		case MxKind::Fp4E2M1: return s4;
		}
		throw std::invalid_argument("uconv::mxSpec: invalid MxKind");
	}

	inline unsigned mxPackedBytes(MxKind k)
	{
		return mxSpec(k).elemBits == 4 ? 16u : 32u;
	}

	inline uint64_t mxElemCode(const uint8_t* packed, MxKind k, unsigned i)
	{
		if (mxSpec(k).elemBits == 4)
		{
			const uint8_t b = packed[i / 2];
			return (i % 2 == 0) ? (b & 0xFu) : (b >> 4);
		}
		return packed[i];
	}

	inline void mxSetElemCode(uint8_t* packed, MxKind k, unsigned i, uint64_t code)
	{
		if (mxSpec(k).elemBits == 4)
		{
			uint8_t& b = packed[i / 2];
			if (i % 2 == 0) b = static_cast<uint8_t>((b & 0xF0u) | (code & 0xFu));
			else b = static_cast<uint8_t>((b & 0x0Fu) | ((code & 0xFu) << 4));
			return;
		}
		packed[i] = static_cast<uint8_t>(code);
	}
} // namespace detail

// Decodes one MX block. `packed` holds 32 element bytes, or 16 bytes
// for MXFP4. Results land in out[32].
inline void mxDecodeBlock(MxKind k, uint8_t scaleByte, const uint8_t* packed, ExactValue out[32])
{
	const detail::MxSpec& s = detail::mxSpec(k);
	if (scaleByte == 255)
	{
		for (unsigned i = 0; i < 32; ++i) out[i] = ExactValue::nan(false);
		return;
	}
	const int scaleExp = static_cast<int>(scaleByte) - 127;
	for (unsigned i = 0; i < 32; ++i)
	{
		ExactValue e = detail::fpDecode(*s.elem, detail::mxElemCode(packed, k, i));
		if (e.kind != Kind::Finite || e.isZero()) { out[i] = e; continue; }
		uconv_detail::Rat mag;
		detail::ratFromExact(e, mag);
		if (scaleExp >= 0) mag.num = uconv_detail::bigShl(mag.num, static_cast<size_t>(scaleExp));
		else mag.den = uconv_detail::bigShl(mag.den, static_cast<size_t>(-scaleExp));
		out[i] = detail::exactFromRat(mag, e.negative);
	}
}

// Encodes one MX block of 32 hub values. Writes the scale byte and
// the packed element bytes (32, or 16 for MXFP4). The returned status
// aggregates the block: rounded / saturated / underflow / invalid are
// set when any lane set them.
inline void mxEncodeBlock(MxKind k, const ExactValue in[32], Status& status, uint8_t& scaleByte, uint8_t* packed)
{
	const detail::MxSpec& s = detail::mxSpec(k);
	status = Status{};
	const bool elemHasNaN = s.elem->hasNaN || s.elem->nanAtTopMantissa;

	bool anyNaN = false;
	for (unsigned i = 0; i < 32; ++i) anyNaN = anyNaN || in[i].kind == Kind::NaN;
	if (anyNaN && elemHasNaN)
	{
		status.invalid = true;
		scaleByte = 255;
		Status laneStatus;
		const uint64_t nanCode = detail::fpEncode(*s.elem, ExactValue::nan(false), laneStatus);
		for (unsigned i = 0; i < 32; ++i) detail::mxSetElemCode(packed, k, i, nanCode);
		return;
	}

	// Largest finite magnitude, as an exact rational.
	uconv_detail::Rat amax;
	bool haveFinite = false;
	for (unsigned i = 0; i < 32; ++i)
	{
		if (in[i].kind != Kind::Finite || in[i].isZero()) continue;
		uconv_detail::Rat mag;
		detail::ratFromExact(in[i], mag);
		if (!haveFinite || uconv_detail::bigCmp(uconv_detail::bigMul(mag.num, amax.den),
			uconv_detail::bigMul(amax.num, mag.den)) > 0)
			amax = mag;
		haveFinite = true;
	}

	int sharedExp = -127;
	if (haveFinite)
	{
		sharedExp = uconv_detail::ratFloorLog2(amax.num, amax.den) - s.emaxExp;
		if (sharedExp < -127) sharedExp = -127;
		if (sharedExp > 127) sharedExp = 127;
	}

	for (;;)
	{
		Status attemptStatus{};
		bool scaleSaturated = false;
		for (unsigned i = 0; i < 32; ++i)
		{
			const ExactValue& v = in[i];
			uint64_t code = 0;
			if (v.kind == Kind::NaN)
			{
				// Reachable for finite-only formats (E3M2, E2M3, E2M1): no NaN
				// encoding exists, so the pinned choice saturates the lane.
				Status ls;
				code = detail::fpEncode(*s.elem, v, ls);
				attemptStatus.invalid = true;
				attemptStatus.saturated = true;
			}
			else if (v.kind == Kind::Infinite && s.elem->hasInf)
			{
				Status ls;
				code = detail::fpEncode(*s.elem, v, ls);
			}
			else if (v.kind == Kind::Finite && v.isZero())
			{
				code = v.negative ? (uint64_t{1} << (s.elemBits - 1)) : 0;
			}
			else
			{
				// Scale the lane by 2^-sharedExp and encode.
				ExactValue scaled = v;
				if (v.kind == Kind::Finite)
				{
					uconv_detail::Rat mag;
					detail::ratFromExact(v, mag);
					if (sharedExp >= 0) mag.den = uconv_detail::bigShl(mag.den, static_cast<size_t>(sharedExp));
					else mag.num = uconv_detail::bigShl(mag.num, static_cast<size_t>(-sharedExp));
					scaled = detail::exactFromRat(mag, v.negative);
				}
				Status ls;
				code = detail::fpEncode(*s.elem, scaled, ls);
				if (ls.rounded) attemptStatus.rounded = true;
				if (ls.underflow) attemptStatus.underflow = true;
				if (ls.invalid) attemptStatus.invalid = true;
				if (ls.saturated)
				{
					if (v.kind == Kind::Finite) scaleSaturated = true;
					else attemptStatus.saturated = true;
				}
			}
			detail::mxSetElemCode(packed, k, i, code);
		}
		if (!scaleSaturated || sharedExp >= 127)
		{
			if (scaleSaturated) attemptStatus.saturated = true;
			status = attemptStatus;
			break;
		}
		++sharedExp;
	}
	scaleByte = static_cast<uint8_t>(sharedExp + 127);
}

} // namespace uconv

#endif // UDECIMAL_INCLUDE_UCONVERT_H_
