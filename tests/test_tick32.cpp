// tests/test_tick32.cpp
// Regression and parity suite for UMatrixTick32 and UMatrix<2, 2>::freeze().
// Verifies 4-byte int32_t tick storage, 64-byte alignment, zeroed row padding,
// copy/move semantics, panel invalidation, runtime backend switching, and
// bit-exact parity vs UMatrix<2, 2>::matMulWideInto / matVecWideInto across
// Scalar, AVX2, and AVX-512 (including K = 20,002 extreme cancellation).
//
// SPDX-License-Identifier: Apache-2.0

#include "UMatrix.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

static int g_fails = 0;

static void check(bool cond, const char* msg)
{
    if (!cond)
    {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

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
    const uint8_t l0 = static_cast<uint8_t>((r >> 0) % 100u);
    const uint8_t l1 = static_cast<uint8_t>((r >> 8) % 100u);
    const uint8_t r0 = static_cast<uint8_t>((r >> 16) % 100u);
    const uint8_t r1 = static_cast<uint8_t>((r >> 24) % 100u);
    const bool zero = (l0 == 0 && l1 == 0 && r0 == 0 && r1 == 0);
    const bool neg = !zero && (((r >> 32) & 1ULL) != 0ULL);
    UDecimal<2, 2> v;
    v.setLeftPair(0, l0);
    v.setLeftPair(1, l1);
    v.setRightPair(0, r0);
    v.setRightPair(1, r1);
    v.setSignRaw(neg);
    return v;
}

static bool wideEqual(const UMatrix<6, 4>& a, const UMatrix<6, 4>& b)
{
    if (a.rows() != b.rows() || a.cols() != b.cols()) return false;
    const size_t n = a.size();
    for (size_t i = 0; i < n; ++i)
    {
        if (std::memcmp(&a.data()[i], &b.data()[i], sizeof(UDecimal<6, 4>)) != 0)
            return false;
    }
    return true;
}

static bool mat2Equal(const UMatrix<2, 2>& a, const UMatrix<2, 2>& b)
{
    if (a.rows() != b.rows() || a.cols() != b.cols()) return false;
    const size_t n = a.size();
    for (size_t i = 0; i < n; ++i)
    {
        if (std::memcmp(&a.data()[i], &b.data()[i], sizeof(UDecimal<2, 2>)) != 0)
            return false;
    }
    return true;
}

static void testLayoutAndAlignment()
{
    static_assert(sizeof(int32_t) == 4, "int32_t must be 4 bytes");
    static_assert(sizeof(UDecimal<2, 2>) == 5, "UDecimal<2, 2> must remain 5 bytes");
    static_assert(alignof(UMatrixTick32) == 64, "UMatrixTick32 must be 64-byte aligned");

    const std::array<size_t, 6> colCases = { 1, 5, 15, 16, 17, 33 };
    for (size_t cols : colCases)
    {
        UMatrix<2, 2> M(7, cols);
        uint64_t seed = 0x123456789ABCDEF0ULL ^ cols;
        for (size_t i = 0; i < M.size(); ++i) M.data()[i] = randUdec(seed);

        UMatrixTick32 T = M.freeze(true);
        check(T.rows() == 7 && T.cols() == cols, "freeze preserves shape");
        check((T.rowStride() % 16u) == 0u, "rowStride is multiple of 16 int32_t");
        check(T.rowStride() >= cols, "rowStride >= cols");
        for (size_t r = 0; r < T.rows(); ++r)
        {
            const uintptr_t addr = reinterpret_cast<uintptr_t>(T.rowPtr(r));
            check((addr & 63u) == 0u, "every rowPtr(r) is 64-byte aligned");
            for (size_t c = cols; c < T.rowStride(); ++c)
                check(T.rowPtr(r)[c] == 0, "trailing pad slots are zeroed");
        }
        UMatrix<2, 2> roundTrip = T.toMatrix();
        check(mat2Equal(M, roundTrip), "freeze -> toMatrix round-trip is bit-exact");
    }
}

static void testCopyMoveAndInvalidation()
{
    UMatrix<2, 2> src(4, 5);
    uint64_t seed = 0xCAFEBABE00112233ULL;
    for (size_t i = 0; i < src.size(); ++i) src.data()[i] = randUdec(seed);

    UMatrixTick32 a = src.freeze(true);
    const bool hadPanels = a.isPackedForRhs();
    UMatrixTick32 b(a);
    check(b.rows() == 4 && b.cols() == 5, "copy ctor preserves shape");
    check(b.isPackedForRhs() == hadPanels, "copy ctor preserves packed panels");
    check(mat2Equal(a.toMatrix(), b.toMatrix()), "copy ctor preserves values");

    UMatrixTick32 c;
    c = b;
    check(c.rows() == 4 && c.cols() == 5 && mat2Equal(a.toMatrix(), c.toMatrix()), "copy assign preserves values");

    // Self-copy and self-move safety
    UMatrixTick32* cPtr = &c;
    c = *cPtr;
    check(c.rows() == 4 && c.cols() == 5, "self-copy safe");
    c = std::move(*cPtr);
    check(c.rows() == 4 && c.cols() == 5, "self-move safe");

    // Move constructor resets source to 0 x 0
    UMatrixTick32 moved(std::move(c));
    check(c.rows() == 0 && c.cols() == 0 && c.rowStride() == 0 && c.empty(), "moved-from ctor is 0x0");
    check(!c.isPackedForRhs() && c.packedPanelWidth() == 0, "moved-from ctor has no panels");
    bool threw = false;
    try { (void)c.at(0, 0); } catch (const std::out_of_range&) { threw = true; }
    check(threw, "moved-from at(0, 0) throws std::out_of_range");
    check(moved.rows() == 4 && moved.cols() == 5 && mat2Equal(a.toMatrix(), moved.toMatrix()), "move target intact");

    // Move assignment resets source to 0 x 0
    UMatrixTick32 moved2;
    moved2 = std::move(moved);
    check(moved.rows() == 0 && moved.cols() == 0 && moved.empty(), "moved-from assign is 0x0");
    threw = false;
    try { (void)moved.at(0, 0); } catch (const std::out_of_range&) { threw = true; }
    check(threw, "moved-from assign at(0, 0) throws std::out_of_range");

    // setTick clamps and invalidates RHS panels
    moved2.setTick(0, 0, 200000000);
    check(moved2.at(0, 0) == 99999999, "setTick clamps +overflow");
    check(!moved2.isPackedForRhs() && moved2.packedPanelWidth() == 0, "setTick invalidates packed panels");
    moved2.setTick(0, 1, -200000000);
    check(moved2.at(0, 1) == -99999999, "setTick clamps -overflow");
    moved2.packForRhs();
    UDecimal<2, 2> d;
    d.setLeftPair(0, 12);
    d.setLeftPair(1, 34);
    d.setRightPair(0, 56);
    d.setRightPair(1, 78);
    d.setSignRaw(true);
    moved2.setDecimal(1, 2, d);
    check(!moved2.isPackedForRhs(), "setDecimal invalidates packed panels");
    check(moved2.at(1, 2) == -12345678, "setDecimal stores exact tick");
    const UDecimal<2, 2> got = moved2.getDecimal(1, 2);
    check(std::memcmp(&d, &got, sizeof(UDecimal<2, 2>)) == 0, "getDecimal matches setDecimal");
}

static void testMatMulAndMatVecParity()
{
    struct Shape { size_t M, K, N; };
    const std::array<Shape, 8> shapes = {{
        {0, 0, 0},
        {0, 5, 3},
        {4, 5, 0},
        {4, 0, 7},
        {1, 1, 1},
        {17, 19, 23},
        {9, 513, 33},
        {16, 64, 16}
    }};
    const std::array<UDecBackend, 5> backends = {
        UDecBackend::Scalar, UDecBackend::Sse42, UDecBackend::Avx, UDecBackend::Avx2, UDecBackend::Avx512
    };

    for (const Shape& sh : shapes)
    {
        uint64_t seed = 0x9E3779B97F4A7C15ULL ^ (sh.M * 131u) ^ (sh.K * 997u) ^ (sh.N * 37u);
        UMatrix<2, 2> A(sh.M, sh.K), B(sh.K, sh.N);
        for (size_t i = 0; i < A.size(); ++i) A.data()[i] = randUdec(seed);
        for (size_t i = 0; i < B.size(); ++i) B.data()[i] = randUdec(seed);

        udec_set_backend(UDecBackend::Scalar);
        UMatrix<6, 4> ref(sh.M, sh.N);
        A.matMulWideInto(B, ref);

        for (UDecBackend b : backends)
        {
            udec_set_backend(b);
            UMatrixTick32 tA = A.freeze(false);
            UMatrixTick32 tB = B.freeze(true);
            UMatrix<6, 4> outTT(sh.M, sh.N), outMT(sh.M, sh.N);
            UMatrixTick32::matMulWideInto(tA, tB, outTT);
            UMatrixTick32::matMulWideInto(A, tB, outMT);
            check(wideEqual(ref, outTT), "Tick32 x Tick32 matches UMatrix<2,2> reference");
            check(wideEqual(ref, outMT), "UMatrix<2,2> x Tick32 matches UMatrix<2,2> reference");
        }

        // Cross-backend switch safety: freeze under AVX-512, run under AVX2 & Scalar (and vice versa)
        udec_set_backend(UDecBackend::Avx512);
        UMatrixTick32 frozenA = A.freeze(false);
        UMatrixTick32 frozenB = B.freeze(true);
        for (UDecBackend b : backends)
        {
            udec_set_backend(b);
            UMatrix<6, 4> out(sh.M, sh.N);
            UMatrixTick32::matMulWideInto(frozenA, frozenB, out);
            check(wideEqual(ref, out), "cross-backend switch after AVX-512 freeze is bit-exact");
        }

        udec_set_backend(UDecBackend::Avx2);
        UMatrixTick32 frozenB2 = B.freeze(true);
        for (UDecBackend b : backends)
        {
            udec_set_backend(b);
            UMatrix<6, 4> out(sh.M, sh.N);
            UMatrixTick32::matMulWideInto(frozenA, frozenB2, out);
            check(wideEqual(ref, out), "cross-backend switch after AVX2 freeze is bit-exact");
        }
    }

    // matVecWideInto parity (including empty & non-aligned shapes)
    const std::array<std::pair<size_t, size_t>, 5> mvShapes = {{
        {0, 0}, {0, 5}, {5, 0}, {1, 1}, {23, 529}
    }};
    for (const auto& s : mvShapes)
    {
        const size_t M = s.first, K = s.second;
        uint64_t seed = 0x55AA55AA11223344ULL ^ (M * 17u + K);
        UMatrix<2, 2> A(M, K), X(K, 1);
        for (size_t i = 0; i < A.size(); ++i) A.data()[i] = randUdec(seed);
        for (size_t i = 0; i < X.size(); ++i) X.data()[i] = randUdec(seed);

        UMatrix<6, 4> ref(M, 1);
        A.matVecWideInto(X, ref);

        UMatrixTick32 tA = A.freeze(false);
        UMatrixTick32 tX = X.freeze(false);
        std::vector<int32_t> xVec(K);
        for (size_t c = 0; c < K; ++c) xVec[c] = tX.tickAt(c, 0);

        UMatrix<6, 4> outMat(M, 1), outPtr(M, 1);
        UMatrixTick32::matVecWideInto(tA, tX, outMat);
        UMatrixTick32::matVecWideInto(tA, xVec.empty() ? nullptr : xVec.data(), K, outPtr);
        check(wideEqual(ref, outMat), "matVecWideInto(Tick32, Tick32) matches reference");
        check(wideEqual(ref, outPtr), "matVecWideInto(Tick32, ptr) matches reference");
    }
}

static void testExtremeCancellation20002()
{
    const size_t K = 20002;
    UMatrix<2, 2> A(4, K), B(K, 17);
    UDecimal<2, 2> maxPos, maxNeg;
    maxPos.setLeftPair(0, 99); maxPos.setLeftPair(1, 99);
    maxPos.setRightPair(0, 99); maxPos.setRightPair(1, 99);
    maxNeg = maxPos; maxNeg.setSignRaw(true);

    // 10,001 positive max*max followed by 10,001 negative max*max -> exact 0
    for (size_t i = 0; i < 4; ++i)
    {
        for (size_t k = 0; k < K / 2; ++k) A(i, k) = maxPos;
        for (size_t k = K / 2; k < K; ++k) A(i, k) = maxNeg;
    }
    for (size_t k = 0; k < K; ++k)
        for (size_t j = 0; j < 17; ++j)
            B(k, j) = maxPos;

    const std::array<UDecBackend, 5> backends = {
        UDecBackend::Scalar, UDecBackend::Sse42, UDecBackend::Avx, UDecBackend::Avx2, UDecBackend::Avx512
    };
    const UDecimal<6, 4> zero{};
    for (UDecBackend b : backends)
    {
        udec_set_backend(b);
        UMatrixTick32 tA = A.freeze(false);
        UMatrixTick32 tB = B.freeze(true);
        UMatrix<6, 4> out(4, 17);
        UMatrixTick32::matMulWideInto(tA, tB, out);
        bool allZero = true;
        for (size_t idx = 0; idx < out.size(); ++idx)
        {
            if (std::memcmp(&out.data()[idx], &zero, sizeof(UDecimal<6, 4>)) != 0)
                allZero = false;
        }
        check(allZero, "K=20,002 cancellation produces exact 0");
    }

    // Also verify matVecWideInto K=20,002 cancellation
    UMatrix<2, 2> x(K, 1);
    for (size_t k = 0; k < K; ++k) x(k, 0) = maxPos;
    UMatrixTick32 tA = A.freeze(false);
    UMatrixTick32 tX = x.freeze(false);
    UMatrix<6, 4> mvOut(4, 1);
    UMatrixTick32::matVecWideInto(tA, tX, mvOut);
    bool mvZero = true;
    for (size_t r = 0; r < 4; ++r)
    {
        if (std::memcmp(&mvOut.data()[r], &zero, sizeof(UDecimal<6, 4>)) != 0)
            mvZero = false;
    }
    check(mvZero, "matVecWideInto K=20,002 cancellation produces exact 0");
}

// Round 5 regression: direct edits through mutable data() / rowPtr() must drop
// the pre-packed RHS panels so Scalar, AVX2, and AVX-512 all see the new weights.
static void testRound5StaleRhsCache()
{
    const size_t M = 3, K = 19, N = 17;
    uint64_t seed = 0x0DDBA11C0FFEE123ULL;
    UMatrix<2, 2> A(M, K), B(K, N);
    for (size_t i = 0; i < A.size(); ++i) A.data()[i] = randUdec(seed);
    for (size_t i = 0; i < B.size(); ++i) B.data()[i] = randUdec(seed);

    const std::array<UDecBackend, 5> backends = {
        UDecBackend::Scalar, UDecBackend::Sse42, UDecBackend::Avx, UDecBackend::Avx2, UDecBackend::Avx512
    };

    auto reference = [&](const UMatrix<2, 2>& rhs) {
        udec_set_backend(UDecBackend::Scalar);
        UMatrix<6, 4> ref(M, N);
        A.matMulWideInto(rhs, ref);
        return ref;
    };

    auto checkAllBackends = [&](const UMatrixTick32& tA, const UMatrixTick32& tB,
                                const UMatrix<6, 4>& ref, const char* msg) {
        for (UDecBackend b : backends)
        {
            udec_set_backend(b);
            UMatrix<6, 4> outTT(M, N), outMT(M, N);
            UMatrixTick32::matMulWideInto(tA, tB, outTT);
            UMatrixTick32::matMulWideInto(A, tB, outMT);
            check(wideEqual(ref, outTT), msg);
            check(wideEqual(ref, outMT), msg);
        }
    };

    UMatrixTick32 tA = A.freeze(false);
    UMatrixTick32 tB = B.freeze(true);

    // Packed baseline agrees with the reference on every backend.
    for (UDecBackend b : backends)
    {
        udec_set_backend(b);
        tB.packForRhs();
        checkAllBackends(tA, tB, reference(B), "Round 5: packed baseline matches reference");
    }

    // Const accessors must preserve the packed panels.
    for (UDecBackend b : backends)
    {
        udec_set_backend(b);
        tB.packForRhs();
        const bool packedBefore = tB.isPackedForRhs();
        const int32_t* cd = std::as_const(tB).data();
        const int32_t* cr = std::as_const(tB).rowPtr(0);
        check(cd != nullptr && cr != nullptr, "Round 5: const accessors return pointers");
        check(tB.isPackedForRhs() == packedBefore, "Round 5: const data()/rowPtr() keep packed panels");
    }

    // Edit through mutable data().
    int32_t dataEdit = 12345678;
    for (UDecBackend b : backends)
    {
        udec_set_backend(b);
        tB.packForRhs();
        const bool packedOnBackend = tB.isPackedForRhs();
        dataEdit += 1111111;  // a fresh value each round, so stale panels cannot coincide
        tB.data()[2 * tB.rowStride() + 3] = dataEdit;
        B(2, 3) = tB.getDecimal(2, 3);
        if (packedOnBackend)
            check(!tB.isPackedForRhs(), "Round 5: mutable data() invalidates packed panels");
        checkAllBackends(tA, tB, reference(B), "Round 5: edit via data() seen identically on every backend");
    }

    // Edit through mutable rowPtr(r).
    int32_t rowEdit = -87654321;
    for (UDecBackend b : backends)
    {
        udec_set_backend(b);
        tB.packForRhs();
        const bool packedOnBackend = tB.isPackedForRhs();
        rowEdit += 2222222;  // a fresh value each round, so stale panels cannot coincide
        tB.rowPtr(5)[9] = rowEdit;
        B(5, 9) = tB.getDecimal(5, 9);
        if (packedOnBackend)
            check(!tB.isPackedForRhs(), "Round 5: mutable rowPtr() invalidates packed panels");
        checkAllBackends(tA, tB, reference(B), "Round 5: edit via rowPtr() seen identically on every backend");
    }

    // Explicit invalidateRhsCache() and re-pack restore the fast path.
    udec_set_backend(UDecBackend::Avx512);
    tB.packForRhs();
    tB.invalidateRhsCache();
    check(!tB.isPackedForRhs() && tB.packedPanelWidth() == 0, "Round 5: invalidateRhsCache() drops panels");
    checkAllBackends(tA, tB, reference(B), "Round 5: result after invalidateRhsCache() matches reference");
    tB.packForRhs();
    checkAllBackends(tA, tB, reference(B), "Round 5: result after re-pack matches reference");
}

int main()
{
    testLayoutAndAlignment();
    testCopyMoveAndInvalidation();
    testMatMulAndMatVecParity();
    testExtremeCancellation20002();
    testRound5StaleRhsCache();
    udec_set_backend(UDecBackend::Auto);
    if (g_fails == 0)
    {
        std::printf("udecimal_test_tick32: ALL PASS (0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "udecimal_test_tick32: %d FAILURE(S)\n", g_fails);
    return 1;
}
