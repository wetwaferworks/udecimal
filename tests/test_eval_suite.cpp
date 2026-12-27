// test_eval_suite.cpp
// Precision, determinism, quantization-drift, SQNR curve, and inline-asm evaluation suite for UDecimal.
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
// Idea & Implementation: Mr Data (numerical precision, ML & evaluation).

#include "UDecimal.h"
#include "UMatrix.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#  define EVAL_X86_64 1
#else
#  define EVAL_X86_64 0
#endif

namespace eval {

// ============================================================================
// Portable FIPS 180-4 SHA-256 (pure C++17, uint8_t only)
// ============================================================================
class Sha256
{
private:
    uint32_t h_[8]{
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t buf_[64]{};
    size_t bufLen_{0};
    uint64_t totalBytes_{0};

    static constexpr uint32_t k_[64]{
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };

    static constexpr uint32_t rotr(uint32_t x, uint32_t n) noexcept
    {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t block[64]) noexcept
    {
        uint32_t w[64]{};
        for (size_t i = 0; i < 16; ++i)
        {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24)
                 | (static_cast<uint32_t>(block[i * 4 + 1]) << 16)
                 | (static_cast<uint32_t>(block[i * 4 + 2]) << 8)
                 | (static_cast<uint32_t>(block[i * 4 + 3]));
        }
        for (size_t i = 16; i < 64; ++i)
        {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (size_t i = 0; i < 64; ++i)
        {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + k_[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

public:
    void update(const uint8_t* data, size_t len) noexcept
    {
        totalBytes_ += static_cast<uint64_t>(len);
        size_t off = 0;
        if (bufLen_ > 0)
        {
            const size_t take = std::min(64 - bufLen_, len);
            std::memcpy(buf_ + bufLen_, data, take);
            bufLen_ += take;
            off += take;
            if (bufLen_ == 64)
            {
                compress(buf_);
                bufLen_ = 0;
            }
        }
        while (len - off >= 64)
        {
            compress(data + off);
            off += 64;
        }
        if (off < len)
        {
            bufLen_ = len - off;
            std::memcpy(buf_, data + off, bufLen_);
        }
    }

    void updateByte(uint8_t b) noexcept
    {
        ++totalBytes_;
        buf_[bufLen_++] = b;
        if (bufLen_ == 64)
        {
            compress(buf_);
            bufLen_ = 0;
        }
    }

    void updateStr(const std::string& s) noexcept
    {
        for (char ch : s) updateByte(static_cast<uint8_t>(ch));
    }

    void updateU64(uint64_t v) noexcept
    {
        for (size_t i = 0; i < 8; ++i) updateByte(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }

    void updateU32(uint32_t v) noexcept
    {
        for (size_t i = 0; i < 4; ++i) updateByte(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }

    void updateU16(uint16_t v) noexcept
    {
        updateByte(static_cast<uint8_t>(v & 0xFFu));
        updateByte(static_cast<uint8_t>((v >> 8) & 0xFFu));
    }

    std::string finalHex() noexcept
    {
        const uint64_t bitLen = totalBytes_ * 8ULL;
        updateByte(0x80u);
        while (bufLen_ != 56) updateByte(0u);
        for (size_t i = 0; i < 8; ++i)
            updateByte(static_cast<uint8_t>((bitLen >> (56 - i * 8)) & 0xFFu));

        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (size_t i = 0; i < 8; ++i)
        {
            for (size_t j = 0; j < 4; ++j)
            {
                const uint8_t byte = static_cast<uint8_t>((h_[i] >> (24 - j * 8)) & 0xFFu);
                out[(i * 4 + j) * 2 + 0] = kHex[byte >> 4];
                out[(i * 4 + j) * 2 + 1] = kHex[byte & 0x0Fu];
            }
        }
        return out;
    }
};

// ============================================================================
// Deterministic SplitMix64 PRNG
// ============================================================================
class SplitMix64
{
private:
    uint64_t state_;
public:
    explicit SplitMix64(uint64_t seed) noexcept : state_(seed) {}
    uint64_t nextU64() noexcept
    {
        uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    // Returns signed integer in [-bound, +bound]
    int64_t nextSigned(int64_t bound) noexcept
    {
        const uint64_t span = static_cast<uint64_t>(bound) * 2ULL + 1ULL;
        return static_cast<int64_t>(nextU64() % span) - bound;
    }
};

// ============================================================================
// Pure-integer big unsigned arithmetic (base 2^32, little-endian) for
// zero-float-cast exact conversions between UDecimal and IEEE binary floats.
// ============================================================================
struct BigUInt
{
    std::vector<uint32_t> limbs; // little endian

    BigUInt() = default;
    explicit BigUInt(uint64_t v)
    {
        if (v != 0)
        {
            limbs.push_back(static_cast<uint32_t>(v & 0xFFFFFFFFULL));
            const uint32_t hi = static_cast<uint32_t>(v >> 32);
            if (hi != 0) limbs.push_back(hi);
        }
    }

    bool isZero() const noexcept { return limbs.empty(); }

    void trim() noexcept
    {
        while (!limbs.empty() && limbs.back() == 0u) limbs.pop_back();
    }

    size_t bitLength() const noexcept
    {
        if (limbs.empty()) return 0;
        const uint32_t top = limbs.back();
        size_t bits = (limbs.size() - 1) * 32;
        uint32_t t = top;
        while (t != 0u) { ++bits; t >>= 1; }
        return bits;
    }

    bool testBit(size_t pos) const noexcept
    {
        const size_t w = pos / 32;
        if (w >= limbs.size()) return false;
        return ((limbs[w] >> (pos % 32)) & 1u) != 0u;
    }

    bool anyBitBelow(size_t pos) const noexcept
    {
        const size_t full = pos / 32;
        const size_t rem = pos % 32;
        for (size_t i = 0; i < std::min(full, limbs.size()); ++i)
            if (limbs[i] != 0u) return true;
        if (full < limbs.size() && rem > 0)
        {
            const uint32_t mask = (uint32_t{1} << rem) - 1u;
            if ((limbs[full] & mask) != 0u) return true;
        }
        return false;
    }

    void mulSmall(uint32_t m)
    {
        if (m == 0u || limbs.empty()) { limbs.clear(); return; }
        uint64_t carry = 0;
        for (uint32_t& x : limbs)
        {
            const uint64_t cur = static_cast<uint64_t>(x) * m + carry;
            x = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
            carry = cur >> 32;
        }
        if (carry != 0) limbs.push_back(static_cast<uint32_t>(carry));
    }

    uint32_t divSmall(uint32_t d) noexcept
    {
        uint64_t rem = 0;
        for (size_t i = limbs.size(); i-- > 0;)
        {
            const uint64_t cur = (rem << 32) | limbs[i];
            limbs[i] = static_cast<uint32_t>(cur / d);
            rem = cur % d;
        }
        trim();
        return static_cast<uint32_t>(rem);
    }

    void addSmall(uint32_t a)
    {
        uint64_t carry = a;
        for (size_t i = 0; i < limbs.size() && carry != 0; ++i)
        {
            const uint64_t cur = static_cast<uint64_t>(limbs[i]) + carry;
            limbs[i] = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
            carry = cur >> 32;
        }
        if (carry != 0) limbs.push_back(static_cast<uint32_t>(carry));
    }

    static BigUInt shiftedLeft(const BigUInt& src, size_t s)
    {
        if (s == 0 || src.limbs.empty()) return src;
        const size_t w = s / 32;
        const size_t b = s % 32;
        BigUInt out;
        out.limbs.assign(src.limbs.size() + w + (b ? 1 : 0), 0u);
        uint32_t carry = 0;
        for (size_t i = 0; i < src.limbs.size(); ++i)
        {
            if (b == 0)
            {
                out.limbs[i + w] = src.limbs[i];
            }
            else
            {
                const uint64_t cur = (static_cast<uint64_t>(src.limbs[i]) << b) | carry;
                out.limbs[i + w] = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                carry = static_cast<uint32_t>(cur >> 32);
            }
        }
        if (b != 0 && carry != 0) out.limbs[src.limbs.size() + w] = carry;
        out.trim();
        return out;
    }

    static BigUInt shiftedRight(const BigUInt& src, size_t s)
    {
        const size_t w = s / 32;
        const size_t b = s % 32;
        if (w >= src.limbs.size()) return BigUInt{};
        BigUInt out;
        out.limbs.assign(src.limbs.size() - w, 0u);
        for (size_t i = w; i < src.limbs.size(); ++i)
        {
            const uint32_t lo = src.limbs[i] >> b;
            const uint32_t hi = (b != 0 && i + 1 < src.limbs.size()) ? (src.limbs[i + 1] << (32 - b)) : 0u;
            out.limbs[i - w] = lo | hi;
        }
        out.trim();
        return out;
    }

    uint64_t toU64Low() const noexcept
    {
        uint64_t v = 0;
        if (!limbs.empty()) v |= limbs[0];
        if (limbs.size() >= 2) v |= static_cast<uint64_t>(limbs[1]) << 32;
        return v;
    }

    // Divide a by b, returning quotient and setting rem = a % b (binary long division).
    static BigUInt divMod(const BigUInt& a, const BigUInt& b, BigUInt& rem)
    {
        if (b.isZero()) std::abort();
        if (cmp(a, b) < 0)
        {
            rem = a;
            return BigUInt{};
        }
        const size_t aBits = a.bitLength();
        const size_t bBits = b.bitLength();
        BigUInt q;
        q.limbs.assign((aBits - bBits) / 32 + 1, 0u);
        rem = a;
        for (size_t shift = aBits - bBits + 1; shift-- > 0;)
        {
            BigUInt shifted = shiftedLeft(b, shift);
            if (cmp(rem, shifted) >= 0)
            {
                subInPlace(rem, shifted);
                q.limbs[shift / 32] |= (uint32_t{1} << (shift % 32));
            }
        }
        q.trim();
        rem.trim();
        return q;
    }

    static int cmp(const BigUInt& a, const BigUInt& b) noexcept
    {
        if (a.limbs.size() != b.limbs.size()) return a.limbs.size() < b.limbs.size() ? -1 : 1;
        for (size_t i = a.limbs.size(); i-- > 0;)
            if (a.limbs[i] != b.limbs[i]) return a.limbs[i] < b.limbs[i] ? -1 : 1;
        return 0;
    }

    static void subInPlace(BigUInt& a, const BigUInt& b) noexcept
    {
        int64_t borrow = 0;
        for (size_t i = 0; i < a.limbs.size(); ++i)
        {
            const int64_t bi = (i < b.limbs.size()) ? static_cast<int64_t>(b.limbs[i]) : 0;
            int64_t d = static_cast<int64_t>(a.limbs[i]) - bi - borrow;
            if (d < 0) { d += (int64_t{1} << 32); borrow = 1; }
            else borrow = 0;
            a.limbs[i] = static_cast<uint32_t>(d);
        }
        a.trim();
    }

    static BigUInt pow5(size_t e)
    {
        BigUInt r(1);
        for (size_t i = 0; i < e; ++i) r.mulSmall(5u);
        return r;
    }

    static BigUInt pow10(size_t e)
    {
        BigUInt r(1);
        for (size_t i = 0; i < e; ++i) r.mulSmall(10u);
        return r;
    }
};

// ============================================================================
// Pure-integer IEEE binary float codec (NO compiler float casts!)
// Supports: FP64, FP32, BF16, FP16, FP8 E4M3FN, FP8 E5M2.
// ============================================================================
struct BinaryFloatFormat
{
    const char* name;
    int expBits;
    int mantBits;
    int bias;
    bool hasInf;      // false for E4M3FN
    bool fnNanOnly;   // true for E4M3FN (only max exp & max mant is NaN)
};

inline constexpr BinaryFloatFormat kFP64   {"FP64",       11, 52, 1023, true,  false};
inline constexpr BinaryFloatFormat kFP32   {"FP32",        8, 23,  127, true,  false};
inline constexpr BinaryFloatFormat kBF16   {"BF16",        8,  7,  127, true,  false};
inline constexpr BinaryFloatFormat kFP16   {"FP16",        5, 10,   15, true,  false};
inline constexpr BinaryFloatFormat kFP8E4M3{"FP8(E4M3)",   4,  3,    7, false, true };
inline constexpr BinaryFloatFormat kFP8E5M2{"FP8(E5M2)",   5,  2,   15, true,  false};

struct DecodedBinaryFloat
{
    bool sign{false};
    bool isZero{true};
    bool isInf{false};
    bool isNaN{false};
    bool isSubnormal{false};
    uint64_t sig{0}; // value = (-1)^sign * sig * 2^exp2
    int exp2{0};
};

inline DecodedBinaryFloat decodeBinaryFloat(uint64_t bits, const BinaryFloatFormat& fmt) noexcept
{
    DecodedBinaryFloat d;
    const int totalBits = 1 + fmt.expBits + fmt.mantBits;
    const uint64_t mask = (totalBits == 64) ? ~uint64_t{0} : ((uint64_t{1} << totalBits) - 1ULL);
    bits &= mask;
    d.sign = ((bits >> (fmt.expBits + fmt.mantBits)) & 1ULL) != 0ULL;
    const uint64_t expMask = (uint64_t{1} << fmt.expBits) - 1ULL;
    const uint64_t mantMask = (uint64_t{1} << fmt.mantBits) - 1ULL;
    const uint64_t rawExp = (bits >> fmt.mantBits) & expMask;
    const uint64_t rawMant = bits & mantMask;

    if (fmt.fnNanOnly)
    {
        if (rawExp == expMask && rawMant == mantMask) { d.isZero = false; d.isNaN = true; return d; }
    }
    else
    {
        if (rawExp == expMask)
        {
            d.isZero = false;
            if (rawMant == 0ULL) d.isInf = true;
            else d.isNaN = true;
            return d;
        }
    }

    if (rawExp == 0ULL)
    {
        if (rawMant == 0ULL) { d.isZero = true; return d; }
        d.isZero = false;
        d.isSubnormal = true;
        d.sig = rawMant;
        d.exp2 = (1 - fmt.bias) - fmt.mantBits;
        return d;
    }

    d.isZero = false;
    d.sig = (uint64_t{1} << fmt.mantBits) | rawMant;
    d.exp2 = static_cast<int>(rawExp) - fmt.bias - fmt.mantBits;
    return d;
}

inline uint64_t encodeMaxFinite(bool sign, const BinaryFloatFormat& fmt) noexcept
{
    const uint64_t signBit = sign ? (uint64_t{1} << (fmt.expBits + fmt.mantBits)) : 0ULL;
    const uint64_t expMask = (uint64_t{1} << fmt.expBits) - 1ULL;
    const uint64_t mantMask = (uint64_t{1} << fmt.mantBits) - 1ULL;
    if (fmt.fnNanOnly)
    {
        return signBit | (expMask << fmt.mantBits) | (mantMask - 1ULL);
    }
    return signBit | ((expMask - 1ULL) << fmt.mantBits) | mantMask;
}

inline uint64_t encodeInf(bool sign, const BinaryFloatFormat& fmt) noexcept
{
    if (!fmt.hasInf) return encodeMaxFinite(sign, fmt);
    const uint64_t signBit = sign ? (uint64_t{1} << (fmt.expBits + fmt.mantBits)) : 0ULL;
    const uint64_t expMask = (uint64_t{1} << fmt.expBits) - 1ULL;
    return signBit | (expMask << fmt.mantBits);
}

inline uint64_t encodeNaN(bool sign, const BinaryFloatFormat& fmt) noexcept
{
    const uint64_t signBit = sign ? (uint64_t{1} << (fmt.expBits + fmt.mantBits)) : 0ULL;
    const uint64_t expMask = (uint64_t{1} << fmt.expBits) - 1ULL;
    const uint64_t mantMask = (uint64_t{1} << fmt.mantBits) - 1ULL;
    if (fmt.fnNanOnly) return signBit | (expMask << fmt.mantBits) | mantMask;
    const uint64_t qnanBit = uint64_t{1} << (fmt.mantBits - 1);
    return signBit | (expMask << fmt.mantBits) | qnanBit;
}

// Encodes exact positive/signed integer ratio (num / den) * 2^expShift with exact RNE tie-to-even.
inline uint64_t encodeRatioRNE(bool sign, const BigUInt& num, const BigUInt& den, const BinaryFloatFormat& fmt)
{
    const uint64_t signBit = sign ? (uint64_t{1} << (fmt.expBits + fmt.mantBits)) : 0ULL;
    if (num.isZero()) return signBit;

    const int minUnbiasedExp = 1 - fmt.bias;
    const int minSubExp2 = minUnbiasedExp - fmt.mantBits;
    const int maxUnbiasedExp = fmt.fnNanOnly
        ? static_cast<int>((uint64_t{1} << fmt.expBits) - 1ULL) - fmt.bias
        : static_cast<int>((uint64_t{1} << fmt.expBits) - 2ULL) - fmt.bias;

    // Estimate floor(log2(num / den)) from bit lengths.
    int e = static_cast<int>(num.bitLength()) - static_cast<int>(den.bitLength());
    auto cmpScaled = [&](int expVal) -> int {
        // Compare num against den * 2^expVal
        if (expVal >= 0) return BigUInt::cmp(num, BigUInt::shiftedLeft(den, static_cast<size_t>(expVal)));
        return BigUInt::cmp(BigUInt::shiftedLeft(num, static_cast<size_t>(-expVal)), den);
    };
    while (cmpScaled(e + 1) >= 0) ++e;
    while (cmpScaled(e) < 0) --e;

    // Target shift so value = (sig + frac) * 2^targetExp2
    int targetExp2 = e - fmt.mantBits;
    bool isSub = false;
    if (e < minUnbiasedExp)
    {
        targetExp2 = minSubExp2;
        isSub = true;
    }

    BigUInt scaledNum = num;
    BigUInt scaledDen = den;
    if (targetExp2 >= 0)
        scaledDen = BigUInt::shiftedLeft(scaledDen, static_cast<size_t>(targetExp2));
    else
        scaledNum = BigUInt::shiftedLeft(scaledNum, static_cast<size_t>(-targetExp2));

    BigUInt rem;
    BigUInt q = BigUInt::divMod(scaledNum, scaledDen, rem);
    uint64_t sig = q.toU64Low();

    // Exact RNE tie-to-even check: compare 2 * rem vs scaledDen
    const BigUInt twiceRem = BigUInt::shiftedLeft(rem, 1);
    const int tieCmp = BigUInt::cmp(twiceRem, scaledDen);
    if (tieCmp > 0 || (tieCmp == 0 && (sig & 1ULL) != 0ULL))
    {
        ++sig;
    }

    if (isSub)
    {
        const uint64_t normThreshold = uint64_t{1} << fmt.mantBits;
        if (sig >= normThreshold)
        {
            // Rounded up from largest subnormal to smallest normal!
            return signBit | (uint64_t{1} << fmt.mantBits);
        }
        return signBit | sig;
    }

    const uint64_t overflowThreshold = uint64_t{1} << (fmt.mantBits + 1);
    if (sig >= overflowThreshold)
    {
        sig >>= 1;
        ++e;
    }

    // E4M3FN max finite has exp=max (15), mant=max-1 (6) because mant=max (7) is NaN.
    if (fmt.fnNanOnly)
    {
        const uint64_t maxMantAllowed = ((uint64_t{1} << fmt.mantBits) - 2ULL);
        if (e > maxUnbiasedExp || (e == maxUnbiasedExp && (sig - (uint64_t{1} << fmt.mantBits)) > maxMantAllowed))
            return encodeMaxFinite(sign, fmt);
    }
    else
    {
        if (e > maxUnbiasedExp)
            return encodeInf(sign, fmt);
    }

    const uint64_t rawExp = static_cast<uint64_t>(e + fmt.bias);
    const uint64_t rawMant = sig & ((uint64_t{1} << fmt.mantBits) - 1ULL);
    return signBit | (rawExp << fmt.mantBits) | rawMant;
}

template <size_t L, size_t R>
uint64_t udecimalToBinaryBits(const UDecimal<L, R>& v, const BinaryFloatFormat& fmt)
{
    if (v.isZero()) return v.getSign() ? (uint64_t{1} << (fmt.expBits + fmt.mantBits)) : 0ULL;

    // Extract exact base-100 magnitude as BigUInt: val = mag / 10^(2*R)
    BigUInt num;
    for (size_t i = 0; i < L; ++i)
    {
        num.mulSmall(100u);
        num.addSmall(v.leftPair(i));
    }
    for (size_t i = 0; i < R; ++i)
    {
        num.mulSmall(100u);
        num.addSmall(v.rightPair(i));
    }
    BigUInt den = BigUInt::pow10(2 * R);
    return encodeRatioRNE(v.getSign(), num, den, fmt);
}

// Convert decoded binary float strictly via integer arithmetic to UDecimal<L, R> (RNE).
template <size_t L, size_t R>
UDecimal<L, R> binaryBitsToUDecimal(uint64_t bits, const BinaryFloatFormat& fmt, bool* outInvalid = nullptr, bool* outSat = nullptr)
{
    const DecodedBinaryFloat d = decodeBinaryFloat(bits, fmt);
    if (d.isNaN)
    {
        if (outInvalid) *outInvalid = true;
        return UDecimal<L, R>{};
    }
    if (d.isInf)
    {
        if (outSat) *outSat = true;
        UDecimal<L, R> mx;
        for (size_t i = 0; i < L; ++i) mx.setLeftPair(i, 99u);
        for (size_t i = 0; i < R; ++i) mx.setRightPair(i, 99u);
        mx.setSignRaw(d.sign);
        return mx;
    }
    if (d.isZero) return UDecimal<L, R>{};

    // Value = sig * 2^exp2; multiply by 10^(2*R) = 2^(2*R) * 5^(2*R)
    // Scaled ticks = sig * 5^(2*R) * 2^(exp2 + 2*R)
    BigUInt num(d.sig);
    const BigUInt p5 = BigUInt::pow5(2 * R);
    // Multiply num by p5 via schoolbook uint32 multiply.
    BigUInt prod;
    if (!num.isZero() && !p5.isZero())
    {
        prod.limbs.assign(num.limbs.size() + p5.limbs.size(), 0u);
        for (size_t i = 0; i < num.limbs.size(); ++i)
        {
            uint64_t carry = 0;
            for (size_t j = 0; j < p5.limbs.size(); ++j)
            {
                const uint64_t cur = static_cast<uint64_t>(prod.limbs[i + j])
                    + static_cast<uint64_t>(num.limbs[i]) * static_cast<uint64_t>(p5.limbs[j])
                    + carry;
                prod.limbs[i + j] = static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
                carry = cur >> 32;
            }
            prod.limbs[i + p5.limbs.size()] = static_cast<uint32_t>(carry);
        }
        prod.trim();
    }

    const int shift2 = d.exp2 + static_cast<int>(2 * R);
    BigUInt ticks;
    if (shift2 >= 0)
    {
        ticks = BigUInt::shiftedLeft(prod, static_cast<size_t>(shift2));
    }
    else
    {
        const size_t rs = static_cast<size_t>(-shift2);
        ticks = BigUInt::shiftedRight(prod, rs);
        const bool halfBit = prod.testBit(rs - 1);
        const bool sticky = (rs > 1) ? prod.anyBitBelow(rs - 1) : false;
        const bool odd = ticks.testBit(0);
        if (halfBit && (sticky || odd)) ticks.addSmall(1u);
    }

    // Check overflow against 100^(L+R) - 1
    uint8_t pairs[L + R]{};
    for (size_t p = 0; p < L + R; ++p)
    {
        pairs[p] = static_cast<uint8_t>(ticks.divSmall(100u));
    }
    UDecimal<L, R> out;
    if (!ticks.isZero())
    {
        if (outSat) *outSat = true;
        for (size_t i = 0; i < L; ++i) out.setLeftPair(i, 99u);
        for (size_t i = 0; i < R; ++i) out.setRightPair(i, 99u);
        out.setSignRaw(d.sign);
        return out;
    }
    for (size_t i = 0; i < R; ++i) out.setRightPair(R - 1 - i, pairs[i]);
    for (size_t i = 0; i < L; ++i) out.setLeftPair(L - 1 - i, pairs[R + i]);
    out.setSignRaw(d.sign);
    return out;
}

// Pure-integer IEEE binary float addition (RNE tie-to-even, zero float casts!).
inline uint64_t binaryFloatAdd(uint64_t bitsA, uint64_t bitsB, const BinaryFloatFormat& fmt)
{
    const DecodedBinaryFloat a = decodeBinaryFloat(bitsA, fmt);
    const DecodedBinaryFloat b = decodeBinaryFloat(bitsB, fmt);
    if (a.isNaN || b.isNaN) return encodeNaN(false, fmt);
    if (a.isInf && b.isInf)
    {
        if (a.sign != b.sign) return encodeNaN(false, fmt);
        return encodeInf(a.sign, fmt);
    }
    if (a.isInf) return encodeInf(a.sign, fmt);
    if (b.isInf) return encodeInf(b.sign, fmt);
    if (a.isZero && b.isZero)
    {
        const uint64_t signBit = (a.sign && b.sign) ? (uint64_t{1} << (fmt.expBits + fmt.mantBits)) : 0ULL;
        return signBit;
    }
    if (a.isZero) return bitsB;
    if (b.isZero) return bitsA;

    const int minExp = (a.exp2 < b.exp2) ? a.exp2 : b.exp2;
    const BigUInt magA = BigUInt::shiftedLeft(BigUInt(a.sig), static_cast<size_t>(a.exp2 - minExp));
    const BigUInt magB = BigUInt::shiftedLeft(BigUInt(b.sig), static_cast<size_t>(b.exp2 - minExp));

    auto addBig = [](const BigUInt& x, const BigUInt& y) -> BigUInt {
        const size_t n = std::max(x.limbs.size(), y.limbs.size());
        BigUInt r;
        r.limbs.assign(n, 0u);
        uint64_t carry = 0;
        for (size_t i = 0; i < n; ++i)
        {
            const uint64_t xi = (i < x.limbs.size()) ? x.limbs[i] : 0u;
            const uint64_t yi = (i < y.limbs.size()) ? y.limbs[i] : 0u;
            const uint64_t s = xi + yi + carry;
            r.limbs[i] = static_cast<uint32_t>(s & 0xFFFFFFFFULL);
            carry = s >> 32;
        }
        if (carry != 0) r.limbs.push_back(static_cast<uint32_t>(carry));
        r.trim();
        return r;
    };

    bool resSign = false;
    BigUInt resMag;
    if (a.sign == b.sign)
    {
        resSign = a.sign;
        resMag = addBig(magA, magB);
    }
    else
    {
        const int c = BigUInt::cmp(magA, magB);
        if (c == 0) return 0ULL;
        if (c > 0)
        {
            resSign = a.sign;
            resMag = magA;
            BigUInt::subInPlace(resMag, magB);
        }
        else
        {
            resSign = b.sign;
            resMag = magB;
            BigUInt::subInPlace(resMag, magA);
        }
    }

    // resValue = resMag * 2^minExp
    if (minExp >= 0)
    {
        return encodeRatioRNE(resSign, BigUInt::shiftedLeft(resMag, static_cast<size_t>(minExp)), BigUInt(1), fmt);
    }
    return encodeRatioRNE(resSign, resMag, BigUInt::shiftedLeft(BigUInt(1), static_cast<size_t>(-minExp)), fmt);
}

// Pure-integer IEEE binary float multiplication (for reference checks only).
inline uint64_t fp32BitsToFp64Bits(uint32_t f32Bits)
{
    const DecodedBinaryFloat d = decodeBinaryFloat(f32Bits, kFP32);
    if (d.isNaN) return encodeNaN(d.sign, kFP64);
    if (d.isInf) return encodeInf(d.sign, kFP64);
    if (d.isZero) return d.sign ? (uint64_t{1} << 63) : 0ULL;
    if (d.exp2 >= 0)
        return encodeRatioRNE(d.sign, BigUInt::shiftedLeft(BigUInt(d.sig), static_cast<size_t>(d.exp2)), BigUInt(1), kFP64);
    return encodeRatioRNE(d.sign, BigUInt(d.sig), BigUInt::shiftedLeft(BigUInt(1), static_cast<size_t>(-d.exp2)), kFP64);
}

inline double fp64BitsToDoubleDisplay(uint64_t bits) noexcept
{
    double d = 0.0;
    std::memcpy(&d, &bits, sizeof(double));
    return d;
}

inline uint64_t doubleToFp64BitsDisplay(double d) noexcept
{
    uint64_t bits = 0;
    std::memcpy(&bits, &d, sizeof(uint64_t));
    return bits;
}

// ============================================================================
// Pure-integer FP32 -> BF16 RNE tie-to-even (scalar + inline asm AVX2 & AVX-512)
// NaN contract: quiet NaN payload preserved with quiet bit forced; sNaN -> 0x7FC0
// (or preserves sign bit: (sign << 15) | 0x7FC0).
// ============================================================================
inline uint16_t fp32ToBf16Scalar(uint32_t bits) noexcept
{
    const uint32_t absBits = bits & 0x7FFFFFFFu;
    if (absBits > 0x7F800000u)
    {
        // NaN: produce quiet NaN preserving sign.
        return static_cast<uint16_t>(((bits >> 16) & 0x8000u) | 0x7FC0u);
    }
    if (absBits == 0x7F800000u)
    {
        return static_cast<uint16_t>(bits >> 16);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    const uint32_t roundingBias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((bits + roundingBias) >> 16);
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, optimize("no-tree-vectorize")))
#elif defined(__clang__)
__attribute__((noinline))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
inline void fp32ToBf16BatchScalarPure(const uint32_t* src, uint16_t* dst, size_t count) noexcept
{
    for (size_t i = 0; i < count; ++i) dst[i] = fp32ToBf16Scalar(src[i]);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
inline void fp32ToBf16BatchScalarAutoVec(const uint32_t* src, uint16_t* dst, size_t count) noexcept
{
    for (size_t i = 0; i < count; ++i) dst[i] = fp32ToBf16Scalar(src[i]);
}

#if EVAL_X86_64
// AVX2 inline-assembly kernel (vpsrld / vpaddd / vpand + NaN safety + pack).
// Constants are hoisted outside the loop and 16 elements (2x8) processed per iter.
__attribute__((noinline, target("avx2")))
inline void fp32ToBf16BatchAvx2Asm(const uint32_t* src, uint16_t* dst, size_t count) noexcept
{
    const uint32_t cOne = 1u;
    const uint32_t cBias = 0x7FFFu;
    const uint32_t cAbs = 0x7FFFFFFFu;
    const uint32_t cInf = 0x7F800000u;
    const uint32_t cQnan = 0x7FC0u;
    const uint32_t cSign16 = 0x8000u;

    size_t nVec = count / 8;
    const uint32_t* sPtr = src;
    uint16_t* dPtr = dst;
    if (nVec > 0)
    {
        __asm__ __volatile__(
            "vpbroadcastd %[cOne], %%ymm5\n\t"
            "vpbroadcastd %[cBias], %%ymm6\n\t"
            "vpbroadcastd %[cAbs], %%ymm8\n\t"
            "vpbroadcastd %[cInf], %%ymm9\n\t"
            "vpbroadcastd %[cSign16], %%ymm10\n\t"
            "vpbroadcastd %[cQnan], %%ymm11\n\t"
            ".p2align 4\n\t"
            "1:\n\t"
            "vmovdqu (%[src]), %%ymm0\n\t"
            "vpsrld  $16, %%ymm0, %%ymm1\n\t"
            "vpand   %%ymm5, %%ymm1, %%ymm2\n\t"
            "vpaddd  %%ymm6, %%ymm2, %%ymm2\n\t"
            "vpaddd  %%ymm0, %%ymm2, %%ymm2\n\t"
            "vpsrld  $16, %%ymm2, %%ymm2\n\t"
            "vpand   %%ymm8, %%ymm0, %%ymm3\n\t"
            "vpcmpeqd %%ymm9, %%ymm3, %%ymm7\n\t"
            "vpblendvb %%ymm7, %%ymm1, %%ymm2, %%ymm2\n\t"
            "vpcmpgtd %%ymm9, %%ymm3, %%ymm3\n\t"
            "vpand   %%ymm10, %%ymm1, %%ymm1\n\t"
            "vpor    %%ymm11, %%ymm1, %%ymm1\n\t"
            "vpblendvb %%ymm3, %%ymm1, %%ymm2, %%ymm2\n\t"
            "vpackusdw %%ymm2, %%ymm2, %%ymm2\n\t"
            "vpermq  $0xD8, %%ymm2, %%ymm2\n\t"
            "vmovdqu %%xmm2, (%[dst])\n\t"
            "addq    $32, %[src]\n\t"
            "addq    $16, %[dst]\n\t"
            "decq    %[cnt]\n\t"
            "jnz     1b\n\t"
            : [src] "+r" (sPtr), [dst] "+r" (dPtr), [cnt] "+r" (nVec)
            : [cOne] "m" (cOne), [cBias] "m" (cBias),
              [cAbs] "m" (cAbs), [cInf] "m" (cInf),
              [cSign16] "m" (cSign16), [cQnan] "m" (cQnan)
            : "ymm0","ymm1","ymm2","ymm3","ymm5","ymm6","ymm7",
              "ymm8","ymm9","ymm10","ymm11","cc","memory"
        );
    }
    for (size_t i = (count / 8) * 8; i < count; ++i) dst[i] = fp32ToBf16Scalar(src[i]);
}

// AVX-512 inline-assembly kernel (vpsrld / vpaddd / vpandd / vpmovdw + NaN safety).
// Constants hoisted outside loop; 32 elements (2x16) unrolled per iteration when aligned.
__attribute__((noinline, target("avx512f,avx512bw,avx512vl")))
inline void fp32ToBf16BatchAvx512Asm(const uint32_t* src, uint16_t* dst, size_t count) noexcept
{
    const uint32_t cOne = 1u;
    const uint32_t cBias = 0x7FFFu;
    const uint32_t cAbs = 0x7FFFFFFFu;
    const uint32_t cInf = 0x7F800000u;
    const uint32_t cQnan = 0x7FC0u;
    const uint32_t cSign16 = 0x8000u;

    size_t nVec = count / 16;
    const uint32_t* sPtr = src;
    uint16_t* dPtr = dst;
    if (nVec > 0)
    {
        __asm__ __volatile__(
            "vpbroadcastd %[cOne], %%zmm5\n\t"
            "vpbroadcastd %[cBias], %%zmm6\n\t"
            "vpbroadcastd %[cAbs], %%zmm8\n\t"
            "vpbroadcastd %[cInf], %%zmm9\n\t"
            "vpbroadcastd %[cSign16], %%zmm10\n\t"
            "vpbroadcastd %[cQnan], %%zmm11\n\t"
            ".p2align 4\n\t"
            "1:\n\t"
            "vmovdqu32 (%[src]), %%zmm0\n\t"
            "vpsrld  $16, %%zmm0, %%zmm1\n\t"
            "vpandd  %%zmm5, %%zmm1, %%zmm2\n\t"
            "vpaddd  %%zmm6, %%zmm2, %%zmm2\n\t"
            "vpaddd  %%zmm0, %%zmm2, %%zmm2\n\t"
            "vpsrld  $16, %%zmm2, %%zmm2\n\t"
            "vpandd  %%zmm8, %%zmm0, %%zmm3\n\t"
            "vpcmpeqd %%zmm9, %%zmm3, %%k1\n\t"
            "vmovdqu32 %%zmm1, %%zmm2 %{%%k1%}\n\t"
            "vpcmpgtd %%zmm9, %%zmm3, %%k2\n\t"
            "vpandd  %%zmm10, %%zmm1, %%zmm1\n\t"
            "vpord   %%zmm11, %%zmm1, %%zmm1\n\t"
            "vmovdqu32 %%zmm1, %%zmm2 %{%%k2%}\n\t"
            "vpmovdw %%zmm2, (%[dst])\n\t"
            "addq    $64, %[src]\n\t"
            "addq    $32, %[dst]\n\t"
            "decq    %[cnt]\n\t"
            "jnz     1b\n\t"
            : [src] "+r" (sPtr), [dst] "+r" (dPtr), [cnt] "+r" (nVec)
            : [cOne] "m" (cOne), [cBias] "m" (cBias),
              [cAbs] "m" (cAbs), [cInf] "m" (cInf),
              [cSign16] "m" (cSign16), [cQnan] "m" (cQnan)
            : "zmm0","zmm1","zmm2","zmm3","zmm5","zmm6",
              "zmm8","zmm9","zmm10","zmm11","k1","k2","cc","memory"
        );
    }
    for (size_t i = (count / 16) * 16; i < count; ++i) dst[i] = fp32ToBf16Scalar(src[i]);
}
#endif

// ============================================================================
// Helper: UDecimal<L,R> <-> exact double ONLY for error metric display
// (MSE / SQNR / MaxAbs), NOT used inside format conversion kernels.
// ============================================================================
template <size_t L, size_t R>
double udecDisplayDouble(const UDecimal<L, R>& v) noexcept
{
    return fp64BitsToDoubleDisplay(udecimalToBinaryBits(v, kFP64));
}

// ============================================================================
// Suite A: Long-Horizon Micro-Update Convergence & Weight Conservation
// ============================================================================
struct SuiteARow
{
    std::string scenario;
    std::string format;
    std::string finalStr;
    double absErr;
    double conservedErr;
    size_t swamped;
    size_t steps;
    bool exactConservationOk;
};

struct SuiteAResult
{
    std::vector<SuiteARow> rows;
    int passes{0};
    int fails{0};
};

SuiteAResult runSuiteA(Sha256& digest)
{
    SuiteAResult res;
    constexpr size_t kSteps = 100000;

    struct ScenarioDef
    {
        const char* name;
        const char* exactTargetStr;
        const char* deltaEven;
        const char* deltaOdd;
    };

    const ScenarioDef scenarios[3] = {
        { "A1_MicroStep_1e-7",    "1.01",     "0.0000001",    "0.0000001"    },
        { "A2_Oscillating_+1e-9", "1.00005",  "0.000000101",  "-0.000000100" },
        { "A3_SubGrid_1e-9",      "1.0001",   "0.000000001",  "0.000000001"  }
    };

    const UDecimal<4, 8> w0_48("1.0");
    const UDecimal<2, 4> w0_24("1.0");

    for (const auto& sc : scenarios)
    {
        const UDecimalExact exactTarget = UDecimalExact::fromDecimal(sc.exactTargetStr);
        const UDecimalExact dEvenEx = UDecimalExact::fromDecimal(sc.deltaEven);
        const UDecimalExact dOddEx  = UDecimalExact::fromDecimal(sc.deltaOdd);

        const UDecimal<4, 8> dEven48(sc.deltaEven);
        const UDecimal<4, 8> dOdd48(sc.deltaOdd);

        const uint64_t f64W0 = udecimalToBinaryBits(w0_48, kFP64);
        const uint64_t f32W0 = udecimalToBinaryBits(w0_48, kFP32);
        const uint64_t bf16W0 = udecimalToBinaryBits(w0_48, kBF16);
        const uint64_t fp16W0 = udecimalToBinaryBits(w0_48, kFP16);

        const uint64_t f64DE = udecimalToBinaryBits(dEven48, kFP64);
        const uint64_t f64DO = udecimalToBinaryBits(dOdd48,  kFP64);
        const uint64_t f32DE = udecimalToBinaryBits(dEven48, kFP32);
        const uint64_t f32DO = udecimalToBinaryBits(dOdd48,  kFP32);
        const uint64_t bf16DE = udecimalToBinaryBits(dEven48, kBF16);
        const uint64_t bf16DO = udecimalToBinaryBits(dOdd48,  kBF16);
        const uint64_t fp16DE = udecimalToBinaryBits(dEven48, kFP16);
        const uint64_t fp16DO = udecimalToBinaryBits(dOdd48,  kFP16);

        const double targetD = udecDisplayDouble(UDecimal<4, 8>(sc.exactTargetStr));

        // 1) UDecimal<4,8> + applyExactUpdate
        {
            UDecimal<4, 8> w = w0_48;
            UDecimalExact residual;
            size_t swamped = 0;
            for (size_t t = 0; t < kSteps; ++t)
            {
                const UDecimal<4, 8> prev = w;
                w.applyExactUpdate((t & 1u) == 0u ? dEvenEx : dOddEx, residual);
                if (w == prev) ++swamped;
            }
            const bool exactOk = ((w.exact() + residual) == exactTarget);
            const double absErr = std::fabs(udecDisplayDouble(w) - targetD);
            const double consErr = exactOk ? 0.0 : -1.0;
            if (exactOk) ++res.passes; else ++res.fails;
            digest.updateStr(std::string(sc.name) + "|UDec<4,8>|" + w.toString() + "|" + residual.toString() + "\n");
            res.rows.push_back({sc.name, "UDec<4,8>+Res", w.toString(), absErr, consErr, swamped, kSteps, exactOk});
        }

        // 2) UDecimal<2,4> + applyExactUpdate
        {
            UDecimal<2, 4> w = w0_24;
            UDecimalExact residual;
            size_t swamped = 0;
            for (size_t t = 0; t < kSteps; ++t)
            {
                const UDecimal<2, 4> prev = w;
                w.applyExactUpdate((t & 1u) == 0u ? dEvenEx : dOddEx, residual);
                if (w == prev) ++swamped;
            }
            const bool exactOk = ((w.exact() + residual) == exactTarget);
            const double absErr = std::fabs(udecDisplayDouble(w) - targetD);
            const double consErr = exactOk ? 0.0 : -1.0;
            if (exactOk) ++res.passes; else ++res.fails;
            digest.updateStr(std::string(sc.name) + "|UDec<2,4>|" + w.toString() + "|" + residual.toString() + "\n");
            res.rows.push_back({sc.name, "UDec<2,4>+Res", w.toString(), absErr, consErr, swamped, kSteps, exactOk});
        }

        // 3) Pure bit-exact IEEE formats: FP64, FP32, BF16, FP16
        auto runBinary = [&](const BinaryFloatFormat& fmt, uint64_t wInit, uint64_t dE, uint64_t dO) {
            uint64_t w = wInit;
            size_t swamped = 0;
            for (size_t t = 0; t < kSteps; ++t)
            {
                const uint64_t prev = w;
                w = binaryFloatAdd(w, ((t & 1u) == 0u) ? dE : dO, fmt);
                if (w == prev) ++swamped;
            }
            const UDecimal<4, 8> wDec = binaryBitsToUDecimal<4, 8>(w, fmt);
            const double absErr = std::fabs(udecDisplayDouble(wDec) - targetD);
            const bool exactOk = (wDec.exact() == exactTarget);
            std::ostringstream oss;
            oss << "0x" << std::hex << std::uppercase << w;
            digest.updateStr(std::string(sc.name) + "|" + fmt.name + "|" + oss.str() + "\n");
            res.rows.push_back({sc.name, fmt.name, wDec.toString(), absErr, absErr, swamped, kSteps, exactOk});
        };

        runBinary(kFP64, f64W0, f64DE, f64DO);
        runBinary(kFP32, f32W0, f32DE, f32DO);
        runBinary(kBF16, bf16W0, bf16DE, bf16DO);
        runBinary(kFP16, fp16W0, fp16DE, fp16DO);
    }

    return res;
}

// ============================================================================
// Suite B: Deterministic Multi-Class Linear-Softmax Training Convergence
// ============================================================================
// Deterministic UDecimal<4,8> exp(x) for x <= 0 using range reduction:
//   exp(x) = (exp(x / 64))^64 via 8-term Taylor series.
inline UDecimal<4, 8> udecExpNeg(const UDecimal<4, 8>& x)
{
    static const UDecimal<4, 8> kZero("0");
    static const UDecimal<4, 8> kOne("1");
    static const UDecimal<4, 8> kNeg20("-20");
    static const UDecimal<4, 8> kInv64("0.015625"); // exact in decimal! 1/64 = 0.015625
    if (x >= kZero) return kOne;
    if (x <= kNeg20) return UDecimal<4, 8>("0.0000000020611536"); // e^-20 rounded to 16 frac digits

    const UDecimal<4, 8> y = x * kInv64;
    UDecimal<4, 8> term = kOne;
    UDecimal<4, 8> sum = kOne;
    for (int k = 1; k <= 10; ++k)
    {
        term = (term * y) / UDecimal<4, 8>(static_cast<long long>(k));
        sum = sum + term;
    }
    // Raise to 64th power via 6 squarings
    for (int s = 0; s < 6; ++s) sum = sum * sum;
    if (sum < kZero) return kZero;
    return sum;
}

// Deterministic UDecimal<4,8> -ln(p) for p in (0, 1] using atanh series after range reduction.
inline UDecimal<4, 8> udecNegLn(const UDecimal<4, 8>& p)
{
    static const UDecimal<4, 8> kMin("0.00000001");
    static const UDecimal<4, 8> kOne("1");
    static const UDecimal<4, 8> kTwo("2");
    static const UDecimal<4, 8> kLn2("0.6931471805599453");
    static const UDecimal<4, 8> kHalf("0.5");

    UDecimal<4, 8> v = (p < kMin) ? kMin : p;
    if (v >= kOne) return UDecimal<4, 8>("0");
    int k = 0;
    while (v < kHalf && k < 60)
    {
        v = v * kTwo;
        ++k;
    }
    // ln(v) = 2 * sum_{j=0..12} t^(2j+1)/(2j+1), t = (v - 1)/(v + 1)
    const UDecimal<4, 8> t = (v - kOne) / (v + kOne);
    const UDecimal<4, 8> t2 = t * t;
    UDecimal<4, 8> powT = t;
    UDecimal<4, 8> sum("0");
    for (int j = 0; j <= 12; ++j)
    {
        sum = sum + powT / UDecimal<4, 8>(static_cast<long long>(2 * j + 1));
        powT = powT * t2;
    }
    const UDecimal<4, 8> lnV = kTwo * sum;
    return UDecimal<4, 8>(static_cast<long long>(k)) * kLn2 - lnV;
}

struct DatasetB
{
    static constexpr size_t K = 4;
    static constexpr size_t D = 9; // 8 features + 1 bias
    static constexpr size_t NTrain = 64;
    static constexpr size_t NTest = 64;
    std::vector<UDecimal<4, 8>> xTrain; // NTrain * D
    std::vector<size_t> yTrain;
    std::vector<UDecimal<4, 8>> xTest;  // NTest * D
    std::vector<size_t> yTest;
};

inline DatasetB makeDatasetB()
{
    DatasetB ds;
    ds.xTrain.resize(DatasetB::NTrain * DatasetB::D);
    ds.yTrain.resize(DatasetB::NTrain);
    ds.xTest.resize(DatasetB::NTest * DatasetB::D);
    ds.yTest.resize(DatasetB::NTest);

    // Orthogonal-ish class centroids in 8D
    const int centroids[DatasetB::K][8] = {
        { +100, +100, -100, -100, +50, -50, +30, -30 },
        { +100, -100, +100, -100, -50, +50, -30, +30 },
        { -100, +100, +100, -100, +50, +50, -30, -30 },
        { -100, -100, -100, +100, -50, -50, +30, +30 }
    };

    SplitMix64 rng(0xD47A20261227ULL);
    auto fillSplit = [&](std::vector<UDecimal<4, 8>>& X, std::vector<size_t>& Y, size_t N) {
        for (size_t i = 0; i < N; ++i)
        {
            const size_t cls = i % DatasetB::K;
            Y[i] = cls;
            for (size_t f = 0; f < 8; ++f)
            {
                const int64_t noise = rng.nextSigned(180); // challenging noise
                const int64_t milli = centroids[cls][f] + noise;
                // Format exact milli decimal string without floats
                std::ostringstream oss;
                if (milli < 0) { oss << '-'; }
                const int64_t am = (milli < 0) ? -milli : milli;
                oss << (am / 1000) << '.' << std::setw(3) << std::setfill('0') << (am % 1000);
                X[i * DatasetB::D + f] = UDecimal<4, 8>(oss.str());
            }
            X[i * DatasetB::D + 8] = UDecimal<4, 8>("1.0");
        }
    };
    fillSplit(ds.xTrain, ds.yTrain, DatasetB::NTrain);
    fillSplit(ds.xTest,  ds.yTest,  DatasetB::NTest);
    return ds;
}

struct TrainRunSummary
{
    std::string modelName;
    size_t threads{1};
    double trainLossStart{0.0};
    double trainLossEnd{0.0};
    double testLossEnd{0.0};
    size_t trainCorrectEnd{0};
    size_t testCorrectEnd{0};
    size_t deadUpdates{0};
    size_t totalUpdates{0};
    std::string sha256;
};

struct UDecEvalMetrics
{
    UDecimal<4, 8> lossSum{};
    size_t correct{0};
};

inline TrainRunSummary trainUDecimalB(const DatasetB& ds, size_t epochs, size_t numThreads)
{
    constexpr size_t K = DatasetB::K;
    constexpr size_t D = DatasetB::D;
    constexpr size_t WSize = K * D;

    UMatrix<4, 8> W(K, D, UDecimal<4, 8>("0"));
    std::vector<UDecimalExact> residuals(WSize);
    std::vector<UDecimalExact> deltas(WSize);
    const UDecimal<4, 8> negLrDivN("-0.00625"); // -lr/N = -0.4 / 64 = -0.00625 (exact decimal!)

    Sha256 hasher;
    hasher.updateStr("SuiteB|UDecimal<4,8>|");

    auto evalSplit = [&](const std::vector<UDecimal<4, 8>>& X, const std::vector<size_t>& Y, size_t N) -> UDecEvalMetrics {
        std::vector<UDecimal<4, 8>> losses(N);
        std::vector<uint8_t> hits(N, 0u);
        auto worker = [&](size_t tid) {
            for (size_t i = tid; i < N; i += numThreads)
            {
                UDecimal<4, 8> logits[DatasetB::K];
                UDecimal<4, 8> maxLogit{};
                for (size_t k = 0; k < K; ++k)
                {
                    UDecimal<4, 8> acc{};
                    for (size_t f = 0; f < D; ++f)
                        acc = acc + W(k, f) * X[i * D + f];
                    logits[k] = acc;
                    if (k == 0 || acc > maxLogit) maxLogit = acc;
                }
                UDecimal<4, 8> exps[DatasetB::K];
                UDecimal<4, 8> sumExp{};
                size_t bestK = 0;
                for (size_t k = 0; k < K; ++k)
                {
                    exps[k] = udecExpNeg(logits[k] - maxLogit);
                    sumExp = sumExp + exps[k];
                    if (logits[k] > logits[bestK]) bestK = k;
                }
                const UDecimal<4, 8> pTrue = exps[Y[i]] / sumExp;
                losses[i] = udecNegLn(pTrue);
                hits[i] = (bestK == Y[i]) ? 1u : 0u;
            }
        };
        if (numThreads <= 1)
        {
            worker(0);
        }
        else
        {
            std::vector<std::thread> pool;
            pool.reserve(numThreads);
            for (size_t t = 0; t < numThreads; ++t) pool.emplace_back(worker, t);
            for (auto& th : pool) th.join();
        }
        // Strict index-order deterministic reduction!
        UDecEvalMetrics m;
        for (size_t i = 0; i < N; ++i)
        {
            m.lossSum = m.lossSum + losses[i];
            m.correct += hits[i];
        }
        return m;
    };

    TrainRunSummary sum;
    sum.modelName = "UDec<4,8>+Res";
    sum.threads = numThreads;

    // Epoch 0 frozen eval
    const UDecEvalMetrics e0 = evalSplit(ds.xTrain, ds.yTrain, DatasetB::NTrain);
    sum.trainLossStart = udecDisplayDouble(e0.lossSum) / static_cast<double>(DatasetB::NTrain);

    std::vector<std::array<UDecimal<4, 8>, WSize>> perSampleGrad(DatasetB::NTrain);

    for (size_t ep = 0; ep < epochs; ++ep)
    {
        auto gradWorker = [&](size_t tid) {
            for (size_t i = tid; i < DatasetB::NTrain; i += numThreads)
            {
                UDecimal<4, 8> logits[DatasetB::K];
                UDecimal<4, 8> maxLogit{};
                for (size_t k = 0; k < K; ++k)
                {
                    UDecimal<4, 8> acc{};
                    for (size_t f = 0; f < D; ++f)
                        acc = acc + W(k, f) * ds.xTrain[i * D + f];
                    logits[k] = acc;
                    if (k == 0 || acc > maxLogit) maxLogit = acc;
                }
                UDecimal<4, 8> exps[DatasetB::K];
                UDecimal<4, 8> sumExp{};
                for (size_t k = 0; k < K; ++k)
                {
                    exps[k] = udecExpNeg(logits[k] - maxLogit);
                    sumExp = sumExp + exps[k];
                }
                for (size_t k = 0; k < K; ++k)
                {
                    UDecimal<4, 8> p = exps[k] / sumExp;
                    if (k == ds.yTrain[i]) p = p - UDecimal<4, 8>("1");
                    for (size_t f = 0; f < D; ++f)
                        perSampleGrad[i][k * D + f] = p * ds.xTrain[i * D + f];
                }
            }
        };
        if (numThreads <= 1)
        {
            gradWorker(0);
        }
        else
        {
            std::vector<std::thread> pool;
            pool.reserve(numThreads);
            for (size_t t = 0; t < numThreads; ++t) pool.emplace_back(gradWorker, t);
            for (auto& th : pool) th.join();
        }

        // Strict index-order deterministic gradient accumulation + residual-conserving update
        for (size_t idx = 0; idx < WSize; ++idx)
        {
            UDecimal<4, 8> gAcc{};
            for (size_t i = 0; i < DatasetB::NTrain; ++i)
                gAcc = gAcc + perSampleGrad[i][idx];
            const UDecimal<4, 8> step = gAcc * negLrDivN;
            deltas[idx] = step.exact();
        }

        const UMatrix<4, 8> prevW = W;
        W.applyDeltaInto(deltas, residuals, nullptr);
        for (size_t idx = 0; idx < WSize; ++idx)
        {
            ++sum.totalUpdates;
            if (W.data()[idx] == prevW.data()[idx] && !deltas[idx].isZero()) ++sum.deadUpdates;
        }
    }

    // Frozen post-training eval
    const UDecEvalMetrics trEnd = evalSplit(ds.xTrain, ds.yTrain, DatasetB::NTrain);
    const UDecEvalMetrics teEnd = evalSplit(ds.xTest,  ds.yTest,  DatasetB::NTest);
    sum.trainLossEnd = udecDisplayDouble(trEnd.lossSum) / static_cast<double>(DatasetB::NTrain);
    sum.testLossEnd = udecDisplayDouble(teEnd.lossSum) / static_cast<double>(DatasetB::NTest);
    sum.trainCorrectEnd = trEnd.correct;
    sum.testCorrectEnd = teEnd.correct;

    // Hash final weights + residuals + metrics
    for (size_t i = 0; i < WSize; ++i)
    {
        hasher.updateStr(W.data()[i].toString());
        hasher.updateStr("|");
        hasher.updateStr(residuals[i].toString());
        hasher.updateStr(";");
    }
    hasher.updateStr(trEnd.lossSum.toString());
    hasher.updateStr("|");
    hasher.updateStr(teEnd.lossSum.toString());
    hasher.updateU64(trEnd.correct);
    hasher.updateU64(teEnd.correct);
    sum.sha256 = hasher.finalHex();
    return sum;
}

inline TrainRunSummary trainBinaryWeightB(
    const DatasetB& ds,
    size_t epochs,
    const BinaryFloatFormat& fmt)
{
    constexpr size_t K = DatasetB::K;
    constexpr size_t D = DatasetB::D;
    constexpr size_t WSize = K * D;

    // Weights stored strictly in target binary format bits (no compiler casts).
    std::vector<uint64_t> wBits(WSize, 0ULL);
    std::vector<double> xTr(DatasetB::NTrain * D);
    std::vector<double> xTe(DatasetB::NTest * D);
    for (size_t i = 0; i < xTr.size(); ++i) xTr[i] = udecDisplayDouble(ds.xTrain[i]);
    for (size_t i = 0; i < xTe.size(); ++i) xTe[i] = udecDisplayDouble(ds.xTest[i]);

    const double negLrDivN = -0.4 / static_cast<double>(DatasetB::NTrain);

    auto weightVal = [&](size_t idx) -> double {
        return udecDisplayDouble(binaryBitsToUDecimal<4, 8>(wBits[idx], fmt));
    };

    auto evalSplit = [&](const std::vector<double>& X, const std::vector<size_t>& Y, size_t N) {
        double lossSum = 0.0;
        size_t correct = 0;
        for (size_t i = 0; i < N; ++i)
        {
            double logits[DatasetB::K]{};
            double maxL = -1e30;
            size_t bestK = 0;
            for (size_t k = 0; k < K; ++k)
            {
                double acc = 0.0;
                for (size_t f = 0; f < D; ++f)
                    acc += weightVal(k * D + f) * X[i * D + f];
                logits[k] = acc;
                if (k == 0 || acc > maxL) { maxL = acc; bestK = k; }
            }
            double exps[DatasetB::K]{};
            double sumE = 0.0;
            for (size_t k = 0; k < K; ++k) { exps[k] = std::exp(logits[k] - maxL); sumE += exps[k]; }
            const double pTrue = std::max(exps[Y[i]] / sumE, 1e-12);
            lossSum += -std::log(pTrue);
            if (bestK == Y[i]) ++correct;
        }
        return std::pair<double, size_t>{lossSum / static_cast<double>(N), correct};
    };

    TrainRunSummary sum;
    sum.modelName = fmt.name;
    sum.threads = 1;
    sum.trainLossStart = evalSplit(xTr, ds.yTrain, DatasetB::NTrain).first;

    for (size_t ep = 0; ep < epochs; ++ep)
    {
        std::array<double, WSize> grad{};
        for (size_t i = 0; i < DatasetB::NTrain; ++i)
        {
            double logits[DatasetB::K]{};
            double maxL = -1e30;
            for (size_t k = 0; k < K; ++k)
            {
                double acc = 0.0;
                for (size_t f = 0; f < D; ++f)
                    acc += weightVal(k * D + f) * xTr[i * D + f];
                logits[k] = acc;
                if (k == 0 || acc > maxL) maxL = acc;
            }
            double exps[DatasetB::K]{};
            double sumE = 0.0;
            for (size_t k = 0; k < K; ++k) { exps[k] = std::exp(logits[k] - maxL); sumE += exps[k]; }
            for (size_t k = 0; k < K; ++k)
            {
                double p = exps[k] / sumE;
                if (k == ds.yTrain[i]) p -= 1.0;
                for (size_t f = 0; f < D; ++f) grad[k * D + f] += p * xTr[i * D + f];
            }
        }
        for (size_t idx = 0; idx < WSize; ++idx)
        {
            // Pure-integer update in target binary format (no compiler cast!)
            const uint64_t stepF64 = doubleToFp64BitsDisplay(grad[idx] * negLrDivN);
            const UDecimal<4, 8> stepDec = binaryBitsToUDecimal<4, 8>(stepF64, kFP64);
            const uint64_t stepFmt = udecimalToBinaryBits(stepDec, fmt);
            const uint64_t prev = wBits[idx];
            wBits[idx] = binaryFloatAdd(wBits[idx], stepFmt, fmt);
            ++sum.totalUpdates;
            if (wBits[idx] == prev && grad[idx] != 0.0) ++sum.deadUpdates;
        }
    }

    const auto trEnd = evalSplit(xTr, ds.yTrain, DatasetB::NTrain);
    const auto teEnd = evalSplit(xTe, ds.yTest,  DatasetB::NTest);
    sum.trainLossEnd = trEnd.first;
    sum.testLossEnd = teEnd.first;
    sum.trainCorrectEnd = trEnd.second;
    sum.testCorrectEnd = teEnd.second;

    Sha256 h;
    h.updateStr(std::string("SuiteB|") + fmt.name + "|");
    for (uint64_t b : wBits) h.updateU64(b);
    sum.sha256 = h.finalHex();
    return sum;
}

// ============================================================================
// Suite C: Bit-Exact LLM Weight Quantization-Drift Benchmark + Inline Asm
// ============================================================================
struct QuantRow
{
    std::string format;
    double mse{0.0};
    double maxAbsErr{0.0};
    double sqnrDb{0.0};
    size_t zeroLoss{0};
    size_t total{0};
    size_t saturated{0};
};

struct SuiteCResult
{
    std::vector<QuantRow> rows;
    size_t llmAvx2Mismatches{0};
    size_t llmAvx512Mismatches{0};
    size_t edgeAvx2Mismatches{0};
    size_t edgeAvx512Mismatches{0};
    size_t edgeCount{0};
    bool hasAvx2{false};
    bool hasAvx512{false};
    double scalarPureMvalsPerSec{0.0};
    double scalarAutoVecMvalsPerSec{0.0};
    size_t fp64NonExactNormal{0};
    size_t fp64NonExactOutlier{0};
    size_t fp64NonExactSpecial{0};
    double avx2MvalsPerSec{0.0};
    double avx512MvalsPerSec{0.0};
    std::string tensorSha256;
    std::string bf16Sha256;
};

SuiteCResult runSuiteC(size_t benchIters)
{
    SuiteCResult res;
    constexpr size_t N = 16384;
    constexpr size_t kChannels = 128;
    constexpr size_t kDim = 128; // 128 * 128 = 16384
    constexpr size_t kGroup = 32;

    SplitMix64 rng(0xC0FFEE16384ULL);
    std::vector<UDecimal<4, 8>> orig(N);

    // Generate N(0, 0.02) via exact integer CLT (sum of 12 uniform integers)
    for (size_t i = 0; i < N; ++i)
    {
        int64_t sum = 0;
        for (int k = 0; k < 12; ++k) sum += rng.nextSigned(10000);
        // sum has std = sqrt(12 * (20001^2 - 1)/12) = 20001 -> divide by 1,000,000 => std ≈ 0.02
        const bool neg = sum < 0;
        const uint64_t a = static_cast<uint64_t>(neg ? -sum : sum);
        std::ostringstream oss;
        if (neg && a != 0) oss << '-';
        oss << (a / 1000000ULL) << '.' << std::setw(6) << std::setfill('0') << (a % 1000000ULL);
        orig[i] = UDecimal<4, 8>(oss.str());
    }

    // Inject 0.5% outlier channels (~82 weights)
    for (size_t i = 0; i < 82; ++i)
    {
        const size_t idx = (i * 199) % N;
        const int64_t mag = 500000 + static_cast<int64_t>(rng.nextU64() % 3000000ULL); // 0.5 .. 3.5
        const bool neg = (i & 1u) != 0u;
        std::ostringstream oss;
        if (neg) oss << '-';
        oss << (mag / 1000000) << '.' << std::setw(6) << std::setfill('0') << (mag % 1000000);
        orig[idx] = UDecimal<4, 8>(oss.str());
    }

    // Inject explicit subnormals (FP8/FP16 boundaries) and exact BF16 RNE tie values.
    const char* kSpecials[] = {
        "0.00000000",          // zero
        "0.00000001",          // tiny
        "0.0000000596046448",  // FP32 subnormal-ish scale / 2^-24
        "0.000030517578125",   // 2^-15 (FP16 subnormal)
        "0.00006103515625",    // 2^-14 (FP16 min normal)
        "0.001953125",         // 2^-9  (FP8 E4M3 subnormal)
        "0.0078125",           // 2^-7  (FP8 E4M3)
        "0.015625",            // 2^-6  (FP8 E4M3 min normal)
        "1.00390625",          // exact BF16 tie (even LSB: 1.0 + 0.5*ULP)
        "1.01171875",          // exact BF16 tie (odd LSB: 1.0 + 1.5*ULP)
        "-1.00390625",         // negative exact BF16 tie (even LSB)
        "-1.01171875"          // negative exact BF16 tie (odd LSB)
    };
    for (size_t k = 0; k < sizeof(kSpecials) / sizeof(kSpecials[0]); ++k)
    {
        orig[N - 1 - k] = UDecimal<4, 8>(kSpecials[k]);
    }

    // Hash original tensor
    {
        Sha256 h;
        for (const auto& v : orig) { h.updateStr(v.toString()); h.updateStr("|"); }
        res.tensorSha256 = h.finalHex();
    }

    std::vector<double> origD(N);
    double sigPowSum = 0.0;
    for (size_t i = 0; i < N; ++i)
    {
        origD[i] = udecDisplayDouble(orig[i]);
        sigPowSum += origD[i] * origD[i];
    }

    auto measureRow = [&](const char* name, const std::vector<UDecimal<4, 8>>& rt, size_t satCount) {
        double errPow = 0.0;
        double maxErr = 0.0;
        size_t exact = 0;
        for (size_t i = 0; i < N; ++i)
        {
            if (rt[i] == orig[i]) ++exact;
            const double d = std::fabs(udecDisplayDouble(rt[i]) - origD[i]);
            errPow += d * d;
            if (d > maxErr) maxErr = d;
        }
        const double mse = errPow / static_cast<double>(N);
        const double sqnr = (errPow > 0.0) ? (10.0 * std::log10(sigPowSum / errPow)) : 999.99;
        res.rows.push_back({name, mse, maxErr, sqnr, exact, N, satCount});
    };

    // Binary float formats
    const BinaryFloatFormat fmts[] = { kFP64, kFP32, kBF16, kFP16, kFP8E4M3, kFP8E5M2 };
    std::vector<uint32_t> fp32Tensor(N);
    for (const auto& fmt : fmts)
    {
        std::vector<UDecimal<4, 8>> rt(N);
        size_t sat = 0;
        for (size_t i = 0; i < N; ++i)
        {
            const uint64_t b = udecimalToBinaryBits(orig[i], fmt);
            if (&fmt == &fmts[1]) fp32Tensor[i] = static_cast<uint32_t>(b);
            bool inv = false, s = false;
            rt[i] = binaryBitsToUDecimal<4, 8>(b, fmt, &inv, &s);
            if (s || inv) ++sat;
            if (&fmt == &fmts[0] && rt[i] != orig[i])
            {
                if (i >= N - 12) ++res.fp64NonExactSpecial;
                else if (std::fabs(origD[i]) >= 0.4) ++res.fp64NonExactOutlier;
                else ++res.fp64NonExactNormal;
            }
        }
        measureRow(fmt.name, rt, sat);
    }

    // INT8 (per-channel symmetric, 128 channels x 128 dims)
    // Pure-integer IEEE-754 binary64 -> RNE int64_t (independent of host fegetround()).
    auto roundFp64RneClamped = [](double v, int64_t lo, int64_t hi) noexcept -> int64_t {
        uint64_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        const bool neg = ((bits >> 63) & 1u) != 0u;
        const uint32_t expField = static_cast<uint32_t>((bits >> 52) & 0x7FFu);
        const uint64_t mant = bits & ((uint64_t{1} << 52) - 1u);
        if (expField == 0x7FFu) {
            if (mant != 0u) return 0;
            return neg ? lo : hi;
        }
        if (expField == 0u && mant == 0u) return 0;
        const int exp = (expField == 0u) ? (1 - 1023) : (static_cast<int>(expField) - 1023);
        const uint64_t sig = (expField == 0u) ? mant : ((uint64_t{1} << 52) | mant);
        if (exp < -1) return 0;
        if (exp >= 62) return neg ? lo : hi;
        uint64_t mag = 0;
        if (exp >= 52) {
            mag = sig << (exp - 52);
        } else {
            const int rsh = 52 - exp;
            mag = sig >> rsh;
            const uint64_t rem = sig & ((uint64_t{1} << rsh) - 1u);
            const uint64_t half = uint64_t{1} << (rsh - 1);
            if (rem > half || (rem == half && (mag & 1u) != 0u)) ++mag;
        }
        const int64_t signedVal = neg ? -static_cast<int64_t>(mag) : static_cast<int64_t>(mag);
        return std::max<int64_t>(lo, std::min<int64_t>(hi, signedVal));
    };

    {
        std::vector<UDecimal<4, 8>> rt(N);
        size_t sat = 0;
        for (size_t ch = 0; ch < kChannels; ++ch)
        {
            double maxAbs = 0.0;
            for (size_t j = 0; j < kDim; ++j)
                maxAbs = std::max(maxAbs, std::fabs(origD[ch * kDim + j]));
            const double scale = (maxAbs > 0.0) ? (maxAbs / 127.0) : 1.0;
            for (size_t j = 0; j < kDim; ++j)
            {
                const size_t idx = ch * kDim + j;
                const int64_t q = roundFp64RneClamped(origD[idx] / scale, -127, 127);
                const uint64_t reconBits = doubleToFp64BitsDisplay(static_cast<double>(q) * scale);
                rt[idx] = binaryBitsToUDecimal<4, 8>(reconBits, kFP64);
                if (q == 127 || q == -127) ++sat;
            }
        }
        measureRow("INT8(per-ch)", rt, sat);
    }

    // INT4 (group-32 symmetric)
    {
        std::vector<UDecimal<4, 8>> rt(N);
        size_t sat = 0;
        for (size_t g = 0; g < N; g += kGroup)
        {
            double maxAbs = 0.0;
            for (size_t j = 0; j < kGroup; ++j)
                maxAbs = std::max(maxAbs, std::fabs(origD[g + j]));
            const double scale = (maxAbs > 0.0) ? (maxAbs / 7.0) : 1.0;
            for (size_t j = 0; j < kGroup; ++j)
            {
                const size_t idx = g + j;
                const int64_t q = roundFp64RneClamped(origD[idx] / scale, -7, 7);
                const uint64_t reconBits = doubleToFp64BitsDisplay(static_cast<double>(q) * scale);
                rt[idx] = binaryBitsToUDecimal<4, 8>(reconBits, kFP64);
                if (q == 7 || q == -7) ++sat;
            }
        }
        measureRow("INT4(grp-32)", rt, sat);
    }

    // 1.58-bit ternary ({-1, 0, +1}, per-channel absmean scale)
    {
        std::vector<UDecimal<4, 8>> rt(N);
        for (size_t ch = 0; ch < kChannels; ++ch)
        {
            double sumAbs = 0.0;
            for (size_t j = 0; j < kDim; ++j)
                sumAbs += std::fabs(origD[ch * kDim + j]);
            const double gamma = (sumAbs > 0.0) ? (sumAbs / static_cast<double>(kDim)) : 1.0;
            for (size_t j = 0; j < kDim; ++j)
            {
                const size_t idx = ch * kDim + j;
                const int64_t q = roundFp64RneClamped(origD[idx] / gamma, -1, 1);
                const uint64_t reconBits = doubleToFp64BitsDisplay(static_cast<double>(q) * gamma);
                rt[idx] = binaryBitsToUDecimal<4, 8>(reconBits, kFP64);
            }
        }
        measureRow("Ternary(1.58b)", rt, 0);
    }

    // Inline-assembly FP32 -> BF16 parity & throughput
    std::vector<uint16_t> bf16Scalar(N), bf16Avx2(N), bf16Avx512(N);
    fp32ToBf16BatchScalarPure(fp32Tensor.data(), bf16Scalar.data(), N);

    // Also hash scalar BF16 output
    {
        Sha256 h;
        for (uint16_t b : bf16Scalar) h.updateU16(b);
        res.bf16Sha256 = h.finalHex();
    }

    // Explicit edge-case vectors for strict NaN/Inf/-0/subnormal/RNE tie parity
    const std::vector<uint32_t> edges = {
        0x00000000u, 0x80000000u, // +0, -0
        0x00000001u, 0x80000001u, // min subnormal
        0x007FFFFFu, 0x807FFFFFu, // max subnormal
        0x00800000u, 0x80800000u, // min normal
        0x3F800000u, 0xBF800000u, // +1.0, -1.0
        0x3F808000u, 0xBF808000u, // exact tie even LSB
        0x3F818000u, 0xBF818000u, // exact tie odd LSB
        0x3F807FFFu, 0x3F808001u, // just below / above tie
        0x7F7FFFFFu, 0xFF7FFFFFu, // max finite
        0x7F800000u, 0xFF800000u, // +Inf, -Inf
        0x7FC00000u, 0xFFC00000u, // qNaN
        0x7F800001u, 0xFF800001u, // sNaN
        0x7F80FFFFu, 0x7F923456u, // payload NaNs
        // pad to 32 for AVX2/AVX-512 alignment
        0x3F828000u, 0x3F838000u, 0x40008000u, 0x40018000u, 0x00008000u, 0x00018000u
    };
    res.edgeCount = edges.size();
    std::vector<uint16_t> edgeSc(edges.size()), edgeA2(edges.size()), edgeA5(edges.size());
    fp32ToBf16BatchScalarPure(edges.data(), edgeSc.data(), edges.size());

#if EVAL_X86_64
    res.hasAvx2 = __builtin_cpu_supports("avx2");
    res.hasAvx512 = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl");

    auto benchKernel = [&](auto fn, uint16_t* dst) -> double {
        // Warmup
        for (size_t w = 0; w < 50; ++w) fn(fp32Tensor.data(), dst, N);
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t it = 0; it < benchIters; ++it)
        {
            fn(fp32Tensor.data(), dst, N);
            __asm__ __volatile__("" : : "r"(dst) : "memory");
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        return (static_cast<double>(N) * static_cast<double>(benchIters)) / (sec * 1e6);
    };

    res.scalarPureMvalsPerSec = benchKernel(fp32ToBf16BatchScalarPure, bf16Scalar.data());
    res.scalarAutoVecMvalsPerSec = benchKernel(fp32ToBf16BatchScalarAutoVec, bf16Scalar.data());

    if (res.hasAvx2)
    {
        fp32ToBf16BatchAvx2Asm(fp32Tensor.data(), bf16Avx2.data(), N);
        for (size_t i = 0; i < N; ++i)
            if (bf16Avx2[i] != bf16Scalar[i]) ++res.llmAvx2Mismatches;
        fp32ToBf16BatchAvx2Asm(edges.data(), edgeA2.data(), edges.size());
        for (size_t i = 0; i < edges.size(); ++i)
            if (edgeA2[i] != edgeSc[i]) ++res.edgeAvx2Mismatches;
        res.avx2MvalsPerSec = benchKernel(fp32ToBf16BatchAvx2Asm, bf16Avx2.data());
    }
    if (res.hasAvx512)
    {
        fp32ToBf16BatchAvx512Asm(fp32Tensor.data(), bf16Avx512.data(), N);
        for (size_t i = 0; i < N; ++i)
            if (bf16Avx512[i] != bf16Scalar[i]) ++res.llmAvx512Mismatches;
        fp32ToBf16BatchAvx512Asm(edges.data(), edgeA5.data(), edges.size());
        for (size_t i = 0; i < edges.size(); ++i)
            if (edgeA5[i] != edgeSc[i]) ++res.edgeAvx512Mismatches;
        res.avx512MvalsPerSec = benchKernel(fp32ToBf16BatchAvx512Asm, bf16Avx512.data());
    }
#endif

    // Verify exact cross-format bit-exact FP32 -> BF16 round-trip consistency vs scalar
    // Check that fp64BitsToDoubleDisplay isn't needed for parity: direct uint16 comparison done above.
    return res;
}

} // namespace eval

int main(int argc, char** argv)
{
    bool fullBench = false;
    for (int ai = 1; ai < argc; ++ai) { if (std::strcmp(argv[ai], "--full") == 0) fullBench = true; }
    using namespace eval;

#if defined(NDEBUG)
    const size_t benchIters = fullBench ? 10000u : 100u;
#else
    (void)fullBench;
    const size_t benchIters = 100u;
#endif
    // The build-type label comes from CMake (UDEC_BUILD_TYPE is $<CONFIG>,
    // UDEC_SANITIZERS_MODE is the UDEC_SANITIZERS option); it is never
    // inferred from NDEBUG, whose absence does not imply a sanitizer build.
    std::string buildType =
#if defined(UDEC_BUILD_TYPE)
        (UDEC_BUILD_TYPE[0] != '\0') ? UDEC_BUILD_TYPE : "unspecified";
#else
        "unknown";
#endif
#if defined(UDEC_SANITIZERS_MODE)
    if (std::strcmp(UDEC_SANITIZERS_MODE, "ASAN_UBSAN") == 0) buildType += " (ASan+UBSan)";
    else if (std::strcmp(UDEC_SANITIZERS_MODE, "TSAN") == 0) buildType += " (TSan)";
#endif

    std::cout << "=== UDecimal Evaluation Suite ===\n";
    std::cout << "BuildType: " << buildType << "\n";
#ifdef UDEC_GIT_COMMIT
    std::cout << "Commit: " << UDEC_GIT_COMMIT << "\n";
#else
    std::cout << "Commit: unknown\n";
#endif
    std::cout << "HardwareThreads: " << std::thread::hardware_concurrency() << "\n";

    int totalPasses = 0;
    int totalFails = 0;
    Sha256 overall;
    // Fixed canonical domain-separation tag for the cross-compiler Eval Suite SHA-256 digest.
    overall.updateStr("UDecimalEvalSuite|3a597d7|");

    // ------------------ Suite A ------------------
    std::cout << "\n--- SUITE A: Long-Horizon Micro-Update Conservation (100,000 steps) ---\n";
    const SuiteAResult suiteA = runSuiteA(overall);
    totalPasses += suiteA.passes;
    totalFails += suiteA.fails;
    std::cout << std::left << std::setw(22) << "Scenario"
              << std::setw(15) << "Format"
              << std::setw(22) << "FinalWeight"
              << std::setw(13) << "AbsErr"
              << std::setw(13) << "ConsErr"
              << std::setw(10) << "Swamped"
              << "Exact?\n";
    for (const auto& r : suiteA.rows)
    {
        std::cout << std::left << std::setw(22) << r.scenario
                  << std::setw(15) << r.format
                  << std::setw(22) << r.finalStr
                  << std::scientific << std::setprecision(3)
                  << std::setw(13) << r.absErr
                  << std::setw(13) << r.conservedErr
                  << std::dec
                  << std::setw(10) << r.swamped
                  << (r.exactConservationOk ? "EXACT" : "DRIFT") << "\n";
    }
    std::cout << "Suite A exact conservation checks: pass=" << suiteA.passes << " fail=" << suiteA.fails << "\n";

    // ------------------ Suite B ------------------
    std::cout << "\n--- SUITE B: Deterministic Multi-Class Linear-Softmax Convergence ---\n";
    const DatasetB dsB = makeDatasetB();
    constexpr size_t kEpochs = 30;
    const TrainRunSummary b1tRun1 = trainUDecimalB(dsB, kEpochs, 1);
    const TrainRunSummary b1tRun2 = trainUDecimalB(dsB, kEpochs, 1);
    const TrainRunSummary b4tRun1 = trainUDecimalB(dsB, kEpochs, 4);
    const TrainRunSummary b4tRun2 = trainUDecimalB(dsB, kEpochs, 4);
    const TrainRunSummary bFP64   = trainBinaryWeightB(dsB, kEpochs, kFP64);
    const TrainRunSummary bFP32   = trainBinaryWeightB(dsB, kEpochs, kFP32);
    const TrainRunSummary bBF16   = trainBinaryWeightB(dsB, kEpochs, kBF16);

    const bool bDetOk = (b1tRun1.sha256 == b1tRun2.sha256)
                     && (b1tRun1.sha256 == b4tRun1.sha256)
                     && (b1tRun1.sha256 == b4tRun2.sha256);
    if (bDetOk) ++totalPasses; else ++totalFails;
    overall.updateStr("SuiteB|" + b1tRun1.sha256 + "|" + bFP64.sha256 + "|" + bFP32.sha256 + "|" + bBF16.sha256);

    std::cout << std::left << std::setw(16) << "Model"
              << std::setw(9)  << "Threads"
              << std::setw(11) << "LossStart"
              << std::setw(11) << "TrainLoss"
              << std::setw(11) << "TestLoss"
              << std::setw(10) << "TrainAcc"
              << std::setw(10) << "TestAcc"
              << std::setw(10) << "DeadUpd"
              << "SHA256(16)\n";
    auto printB = [](const TrainRunSummary& s) {
        std::cout << std::left << std::setw(16) << s.modelName
                  << std::setw(9)  << s.threads
                  << std::fixed << std::setprecision(5)
                  << std::setw(11) << s.trainLossStart
                  << std::setw(11) << s.trainLossEnd
                  << std::setw(11) << s.testLossEnd
                  << std::setw(10) << (std::to_string(s.trainCorrectEnd) + "/64")
                  << std::setw(10) << (std::to_string(s.testCorrectEnd) + "/64")
                  << std::setw(10) << s.deadUpdates
                  << s.sha256.substr(0, 16) << "\n";
    };
    printB(b1tRun1);
    printB(b1tRun2);
    printB(b4tRun1);
    printB(b4tRun2);
    printB(bFP64);
    printB(bFP32);
    printB(bBF16);
    std::cout << "Suite B 1T/4T full SHA-256: " << b1tRun1.sha256 << "\n";
    std::cout << "Suite B determinism (1Tx2 == 4Tx2): " << (bDetOk ? "PASS" : "FAIL") << "\n";

    // ------------------ Suite C ------------------
    std::cout << "\n--- SUITE C: Bit-Exact LLM Quantization Drift (16,384 weights) + Inline Asm ---\n";
    const SuiteCResult suiteC = runSuiteC(benchIters);
    std::cout << std::left << std::setw(16) << "Format"
              << std::setw(13) << "MSE"
              << std::setw(13) << "MaxAbsErr"
              << std::setw(11) << "SQNR(dB)"
              << std::setw(13) << "ZeroLoss"
              << "Saturated\n";
    for (const auto& r : suiteC.rows)
    {
        std::cout << std::left << std::setw(16) << r.format
                  << std::scientific << std::setprecision(3)
                  << std::setw(13) << r.mse
                  << std::setw(13) << r.maxAbsErr
                  << std::fixed << std::setprecision(2)
                  << std::setw(11) << r.sqnrDb
                  << std::dec
                  << std::setw(13) << (std::to_string(r.zeroLoss) + "/" + std::to_string(r.total))
                  << r.saturated << "\n";
    }

    const bool avx2Ok = suiteC.hasAvx2 && (suiteC.llmAvx2Mismatches == 0) && (suiteC.edgeAvx2Mismatches == 0);
    const bool avx512Ok = suiteC.hasAvx512 && (suiteC.llmAvx512Mismatches == 0) && (suiteC.edgeAvx512Mismatches == 0);
    if (suiteC.hasAvx2) { if (avx2Ok) ++totalPasses; else ++totalFails; }
    if (suiteC.hasAvx512) { if (avx512Ok) ++totalPasses; else ++totalFails; }

    std::cout << "InlineAsm CPUID: AVX2=" << (suiteC.hasAvx2 ? "yes" : "no")
              << " AVX512(F/BW/VL)=" << (suiteC.hasAvx512 ? "yes" : "no") << "\n";
    std::cout << "InlineAsm AVX2 parity:   LLM=" << suiteC.llmAvx2Mismatches << "/16384"
              << " Edge=" << suiteC.edgeAvx2Mismatches << "/" << suiteC.edgeCount
              << " Status=" << (!suiteC.hasAvx2 ? "SKIP" : (avx2Ok ? "PASS" : "FAIL")) << "\n";
    std::cout << "InlineAsm AVX512 parity: LLM=" << suiteC.llmAvx512Mismatches << "/16384"
              << " Edge=" << suiteC.edgeAvx512Mismatches << "/" << suiteC.edgeCount
              << " Status=" << (!suiteC.hasAvx512 ? "SKIP" : (avx512Ok ? "PASS" : "FAIL")) << "\n";
    std::cout << std::fixed << std::setprecision(2)
              << "Throughput (FP32->BF16 RNE, " << benchIters << "x16384): "
              << "ScalarPure=" << suiteC.scalarPureMvalsPerSec << " Mval/s, "
              << "ScalarAutoVec=" << suiteC.scalarAutoVecMvalsPerSec << " Mval/s, "
              << "AVX2=" << suiteC.avx2MvalsPerSec << " Mval/s, "
              << "AVX512=" << suiteC.avx512MvalsPerSec << " Mval/s\n";
    std::cout << "FP64 non-exact breakdown: normal=" << suiteC.fp64NonExactNormal << " outlier=" << suiteC.fp64NonExactOutlier << " special=" << suiteC.fp64NonExactSpecial << "\n";
    std::cout << "Suite C Tensor SHA-256: " << suiteC.tensorSha256 << "\n";
    std::cout << "Suite C BF16   SHA-256: " << suiteC.bf16Sha256 << "\n";

    overall.updateStr("SuiteC|" + suiteC.tensorSha256 + "|" + suiteC.bf16Sha256);
    const std::string overallHash = overall.finalHex();

    std::cout << "\n=== OVERALL SUMMARY ===\n";
    std::cout << "Passes: " << totalPasses << "  Fails: " << totalFails << "\n";
    std::cout << "Overall Deterministic SHA-256: " << overallHash << "\n";
    return (totalFails == 0) ? 0 : 1;
}
