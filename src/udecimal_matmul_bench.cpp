// udecimal_matmul_bench.cpp
// Head-to-head benchmark + SHA-256 parity harness for UMatrix<2,2>::matMulWideInto
// (unfrozen UMatrix<2,2> generic path vs UMatrixTick32 pre-packed contiguous tick panels).

#include "UMatrix.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// Minimal SHA-256 (FIPS 180-4) for output matrix verification.
struct Sha256
{
    uint32_t h[8]{
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t buf[64]{};
    size_t bufLen{0};
    uint64_t totalBits{0};

    static uint32_t rotr(uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32 - n)); }

    void compress(const uint8_t block[64]) noexcept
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
        uint32_t w[64]{};
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(block[i * 4]) << 24) | (uint32_t(block[i * 4 + 1]) << 16) |
                   (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
        for (int i = 16; i < 64; ++i)
        {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a=h[0], b=h[1], c=h[2], d=h[3], e=h[4], f=h[5], g=h[6], hh=h[7];
        for (int i = 0; i < 64; ++i)
        {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    }

    void update(const void* data, size_t len) noexcept
    {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        totalBits += uint64_t(len) * 8ULL;
        while (len > 0)
        {
            const size_t take = std::min(len, 64 - bufLen);
            std::memcpy(buf + bufLen, p, take);
            bufLen += take;
            p += take;
            len -= take;
            if (bufLen == 64) { compress(buf); bufLen = 0; }
        }
    }

    std::string digestHex() noexcept
    {
        uint8_t pad[72]{};
        pad[0] = 0x80u;
        const size_t padLen = (bufLen < 56) ? (56 - bufLen) : (120 - bufLen);
        update(pad, padLen);
        totalBits -= uint64_t(padLen) * 8ULL;
        uint8_t lenBytes[8]{};
        for (int i = 0; i < 8; ++i) lenBytes[7 - i] = uint8_t(totalBits >> (i * 8));
        for (size_t i = 0; i < 8; ++i) buf[bufLen++] = lenBytes[i];
        compress(buf);
        char out[65]{};
        for (int i = 0; i < 8; ++i) std::snprintf(out + i * 8, 9, "%08x", h[i]);
        return std::string(out);
    }
};

static uint64_t xorshift64(uint64_t& s) noexcept
{
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

static UDecimal<2, 2> randUdec(uint64_t& s) noexcept
{
    const uint64_t r = xorshift64(s);
    const uint8_t l0 = uint8_t((r >> 0) % 100);
    const uint8_t l1 = uint8_t((r >> 8) % 100);
    const uint8_t r0 = uint8_t((r >> 16) % 100);
    const uint8_t r1 = uint8_t((r >> 24) % 100);
    const bool zero = (l0 == 0 && l1 == 0 && r0 == 0 && r1 == 0);
    const bool neg = !zero && ((r >> 32) & 1ULL);
    UDecimal<2, 2> v;
    v.setLeftPair(0, l0);
    v.setLeftPair(1, l1);
    v.setRightPair(0, r0);
    v.setRightPair(1, r1);
    v.setSignRaw(neg);
    return v;
}

static std::string hashWideMatrix(const UMatrix<2, 2>::WideMatrix& m)
{
    Sha256 sha;
    const size_t n = m.size();
    const auto* d = m.data();
    std::vector<uint8_t> bytes(n * 11);
    for (size_t i = 0; i < n; ++i)
    {
        uint8_t* p = bytes.data() + i * 11;
        for (size_t j = 0; j < 6; ++j) p[j] = d[i].leftPair(j);
        for (size_t j = 0; j < 4; ++j) p[6 + j] = d[i].rightPair(j);
        p[10] = d[i].getSign() ? 1u : 0u;
    }
    sha.update(bytes.data(), bytes.size());
    return sha.digestHex();
}

static void runCase(const char* label, size_t M, size_t K, size_t N, UDecBackend backend, int runs)
{
    udec_set_backend(backend);
    uint64_t seed = 0xD0B61A5123456789ULL ^ (uint64_t(M) << 32) ^ (uint64_t(K) << 16) ^ uint64_t(N);
    UMatrix<2, 2> A(M, K), B(K, N);
    for (size_t i = 0; i < M * K; ++i) A.data()[i] = randUdec(seed);
    for (size_t i = 0; i < K * N; ++i) B.data()[i] = randUdec(seed);
    UMatrix<2, 2>::WideMatrix C(M, N);

    // Warmup
    A.matMulWideInto(B, C);

    std::vector<double> ms;
    ms.reserve(size_t(runs));
    for (int r = 0; r < runs; ++r)
    {
        const auto t0 = std::chrono::steady_clock::now();
        A.matMulWideInto(B, C);
        const auto t1 = std::chrono::steady_clock::now();
        ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    const double medianMs = ms[ms.size() / 2];
    const std::string sha = hashWideMatrix(C);

    // Frozen UMatrixTick32 (freeze once, reuse pre-packed panels)
    UMatrixTick32 tA = A.freeze(false);
    UMatrixTick32 tB = B.freeze(true);
    UMatrix<2, 2>::WideMatrix Cfrozen(M, N);
    UMatrixTick32::matMulWideInto(tA, tB, Cfrozen);
    std::vector<double> fms;
    fms.reserve(size_t(runs));
    for (int r = 0; r < runs; ++r)
    {
        const auto t0 = std::chrono::steady_clock::now();
        UMatrixTick32::matMulWideInto(tA, tB, Cfrozen);
        const auto t1 = std::chrono::steady_clock::now();
        fms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(fms.begin(), fms.end());
    const double frozenMs = fms[fms.size() / 2];
    const std::string fsha = hashWideMatrix(Cfrozen);
    const double speedup = (frozenMs > 0.0) ? (medianMs / frozenMs) : 0.0;
    const bool shaMatch = (sha == fsha);
    std::printf("%-14s %-6s %4zux%4zux%4zu  unfrozen=%8.3f ms  frozen=%8.3f ms  speedup=%5.2fx  sha=%s (%s)\n",
        label, udec_backend_name(udec_effective_backend()), M, K, N,
        medianMs, frozenMs, speedup, sha.c_str(), shaMatch ? "MATCH" : "MISMATCH");
}

static void runExtremeCancel(UDecBackend backend)
{
    udec_set_backend(backend);
    // K = 10,001 terms: 5000 pairs of (+9999.9999 * +9999.9999) + (-9999.9999 * +9999.9999) + one tail term.
    const size_t K = 10001;
    UMatrix<2, 2> A(4, K), B(K, 17);
    UDecimal<2, 2> maxPos, maxNeg, tail;
    maxPos.setLeftPair(0, 99); maxPos.setLeftPair(1, 99); maxPos.setRightPair(0, 99); maxPos.setRightPair(1, 99);
    maxNeg = maxPos; maxNeg.setSignRaw(true);
    tail.setRightPair(1, 1);  // 0.0001
    for (size_t i = 0; i < 4; ++i)
    {
        for (size_t k = 0; k < 5000; ++k)
        {
            A(i, 2 * k) = maxPos;
            A(i, 2 * k + 1) = maxNeg;
        }
        A(i, K - 1) = tail;
    }
    for (size_t k = 0; k < K; ++k)
        for (size_t j = 0; j < 17; ++j)
            B(k, j) = (k == K - 1) ? tail : maxPos;
    // Wait: (0.0001 * 0.0001) = 0.00000001 = 1 tick in UDecimal<6,4>!
    UMatrix<2, 2>::WideMatrix C(4, 17);
    A.matMulWideInto(B, C);
    const std::string sha = hashWideMatrix(C);
    bool ok = true;
    for (size_t i = 0; i < 4; ++i)
        for (size_t j = 0; j < 17; ++j)
        {
            const auto& v = C(i, j);
            if (v.getSign() || v.rightPair(3) != 1 || v.rightPair(2) != 0 ||
                v.rightPair(1) != 0 || v.rightPair(0) != 0 || v.leftPair(0) != 0 || v.leftPair(1) != 0 ||
                v.leftPair(2) != 0 || v.leftPair(3) != 0 || v.leftPair(4) != 0 || v.leftPair(5) != 0)
                ok = false;
        }
    std::printf("%-18s %-6s K=%zu extreme_cancel=%s sha256=%s\n",
        "cancel10001", udec_backend_name(udec_effective_backend()), K, ok ? "PASS" : "FAIL", sha.c_str());
}

int main(int argc, char** argv)
{
    const char* tag = (argc > 1) ? argv[1] : "run";
    const std::array<UDecBackend, 5> backends = {
        UDecBackend::Avx512, UDecBackend::Avx2, UDecBackend::Avx, UDecBackend::Sse42, UDecBackend::Scalar
    };
    for (UDecBackend b : backends)
    {
        udec_set_backend(b);
        if (b != UDecBackend::Scalar && udec_effective_backend() != b) continue;
        runCase(tag, 1, 1, 1, b, 3);
        runCase(tag, 3, 17, 19, b, 3);
        runCase(tag, 13, 513, 37, b, 3);
        runCase(tag, 4, 1025, 17, b, 3);
        runCase(tag, 128, 128, 128, b, 5);
        runCase(tag, 256, 256, 256, b, 5);
        runCase(tag, 512, 512, 512, b, 3);
        runCase(tag, 600, 1000, 64, b, 5);
        runExtremeCancel(b);
    }
    // Empty K=0 edge case
    {
        UMatrix<2, 2> A(4, 0), B(0, 7);
        UMatrix<2, 2>::WideMatrix C(4, 7);
        udec_set_backend(UDecBackend::Avx512);
        A.matMulWideInto(B, C);
        std::printf("%-18s K=0 sha256=%s\n", tag, hashWideMatrix(C).c_str());
    }
    return 0;
}
