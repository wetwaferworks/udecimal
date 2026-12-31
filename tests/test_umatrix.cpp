// test_umatrix.cpp
// Dedicated CTest suite for include/UMatrix.h:
// construction, arithmetic, transpose, matVecWide/matMulWide, new exact
// wrappers matVecExact/matVecExactInto/matMulExact/matMulExactInto,
// quantizeInto, UMatrixTick32 freeze parity, and buffered unique-tmp
// saveBinary/loadBinary round-trips.
//
// SPDX-License-Identifier: Apache-2.0

#include "UMatrix.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
	++g_checks;
	if (!cond) {
		++g_fails;
		std::printf("  [FAIL] %s\n", msg);
	}
}

std::string portableTempPath(const char* name) {
	std::string dir;
#if defined(_WIN32)
#  if defined(_MSC_VER)
	char* buf = nullptr;
	size_t len = 0;
	if (_dupenv_s(&buf, &len, "TEMP") == 0 && buf != nullptr) {
		dir = buf;
		std::free(buf);
	}
#  else
	if (const char* p = std::getenv("TEMP")) dir = p;
#  endif
	if (dir.empty()) dir = ".";
	if (!dir.empty() && dir.back() != '\\' && dir.back() != '/') dir.push_back('\\');
#else
	if (const char* p = std::getenv("TMPDIR")) dir = p;
	if (dir.empty()) dir = "/tmp";
	if (!dir.empty() && dir.back() != '/') dir.push_back('/');
#endif
	return dir + name;
}

void test_basic_ops_and_transpose() {
	UMatrix<2, 2> a(2, 3);
	a(0, 0) = UDecimal<2, 2>("1.2500");
	a(0, 1) = UDecimal<2, 2>("-2.5000");
	a(0, 2) = UDecimal<2, 2>("3.0000");
	a(1, 0) = UDecimal<2, 2>("0.5000");
	a(1, 1) = UDecimal<2, 2>("4.0000");
	a(1, 2) = UDecimal<2, 2>("-1.7500");

	const UMatrix<2, 2> at = a.transpose();
	check(at.rows() == 3u && at.cols() == 2u, "transpose dimensions");
	check(at(0, 0) == a(0, 0) && at(2, 1) == a(1, 2) && at(1, 0) == a(0, 1), "transpose entries");

	const UMatrix<2, 2> sum = a + a;
	check(sum(0, 0) == UDecimal<2, 2>("2.5000") && sum(1, 2) == UDecimal<2, 2>("-3.5000"), "matrix addition");
	const UMatrix<2, 2> diff = sum - a;
	check(diff == a, "matrix subtraction round-trip");
}

void test_matvec_and_matmul_exact() {
	// 1) Cancellation beyond <2,2> max range (9999.9999):
	//    Row: [9000, 9000, -9000, -9000, 1.25] dot [1, 1, 1, 1, 1] = 1.25
	//    Naive matVec saturates at 9000 + 9000 = 9999.9999; matVecExact accumulates wide and gets exact 1.25!
	UMatrix<2, 2> a(1, 5);
	a(0, 0) = UDecimal<2, 2>("9000.0000");
	a(0, 1) = UDecimal<2, 2>("9000.0000");
	a(0, 2) = UDecimal<2, 2>("-9000.0000");
	a(0, 3) = UDecimal<2, 2>("-9000.0000");
	a(0, 4) = UDecimal<2, 2>("1.2500");
	UVector<UDecimal<2, 2>> x(5u, UDecimal<2, 2>("1.0000"));

	const UVector<UDecimal<2, 2>> yExact = a.matVecExact(x);
	check(yExact.size() == 1u && yExact[0] == UDecimal<2, 2>("1.2500"),
	      "matVecExact cancels large terms without intermediate saturation");

	// 2) Sub-tick products that would vanish individually:
	//    400 terms of 0.0050 * 0.0050 = 400 * 0.000025 = 0.0100 exact
	UMatrix<2, 2> smallA(2, 400);
	UVector<UDecimal<2, 2>> smallX(400u, UDecimal<2, 2>("0.0050"));
	for (size_t c = 0; c < 400u; ++c) {
		smallA(0, c) = UDecimal<2, 2>("0.0050");
		smallA(1, c) = UDecimal<2, 2>("-0.0050");
	}
	UVector<UDecimal<2, 2>> smallY(2u);
	smallA.matVecExactInto(smallX, smallY);
	check(smallY[0] == UDecimal<2, 2>("0.0100") && smallY[1] == UDecimal<2, 2>("-0.0100"),
	      "matVecExactInto preserves sub-tick product sum (0.0100)");

	// 3) matMulExact & matMulExactInto vs independent UDecimalExact reference
	UMatrix<2, 2> mA(3, 4), mB(4, 2);
	const char* aVals[12] = {
		"1.2500", "-0.5000", "3.0005", "0.0050",
		"9000.0000", "9000.0000", "-9000.0000", "-9000.0000",
		"-2.7500", "0.0001", "10.0000", "-4.1250"
	};
	const char* bVals[8] = {
		"1.0000", "0.5000",
		"1.0000", "-0.5000",
		"1.0000", "2.0000",
		"1.0000", "0.0050"
	};
	for (size_t r = 0; r < 3u; ++r)
		for (size_t c = 0; c < 4u; ++c)
			mA(r, c) = UDecimal<2, 2>(aVals[r * 4u + c]);
	for (size_t r = 0; r < 4u; ++r)
		for (size_t c = 0; c < 2u; ++c)
			mB(r, c) = UDecimal<2, 2>(bVals[r * 2u + c]);

	const UMatrix<2, 2> mExact = mA.matMulExact(mB);
	UMatrix<2, 2> mInto(3, 2);
	mA.matMulExactInto(mB, mInto);
	check(mExact == mInto, "matMulExact and matMulExactInto agree");

	bool refMatch = true;
	for (size_t r = 0; r < 3u; ++r) {
		for (size_t c = 0; c < 2u; ++c) {
			UDecimalExact acc;
			for (size_t k = 0; k < 4u; ++k) {
				acc = acc + (mA(r, k).exact() * mB(k, c).exact());
			}
			UDecimalQuantizationStatus qst{};
			const UDecimal<2, 2> ref = UDecimal<2, 2>::quantizeExact(acc, qst);
			if (mExact(r, c) != ref) refMatch = false;
		}
	}
	check(refMatch, "matMulExact matches independent UDecimalExact oracle");

	// 4) Generic <3, 2> instantiation
	UMatrix<3, 2> gA(2, 2), gB(2, 2);
	gA(0, 0) = UDecimal<3, 2>("100000.0000"); gA(0, 1) = UDecimal<3, 2>("-100000.0000");
	gA(1, 0) = UDecimal<3, 2>("1.5000");      gA(1, 1) = UDecimal<3, 2>("2.2500");
	gB(0, 0) = UDecimal<3, 2>("1.0000");      gB(0, 1) = UDecimal<3, 2>("2.0000");
	gB(1, 0) = UDecimal<3, 2>("1.0000");      gB(1, 1) = UDecimal<3, 2>("4.0000");
	const UMatrix<3, 2> gC = gA.matMulExact(gB);
	check(gC(0, 0) == UDecimal<3, 2>("0.0000") && gC(1, 1) == UDecimal<3, 2>("12.0000"),
	      "matMulExact generic <3,2> works");

	// 5) Alias and dimension-mismatch guards
	bool aliasVecThrew = false;
	try {
		UVector<UDecimal<2, 2>> sq(2u, UDecimal<2, 2>("1.0000"));
		UMatrix<2, 2> id(2, 2);
		id.matVecExactInto(sq, sq);
	} catch (const std::invalid_argument&) {
		aliasVecThrew = true;
	}
	check(aliasVecThrew, "matVecExactInto rejects output aliasing input");

	bool aliasMatThrew = false;
	try {
		UMatrix<2, 2> sqM(2, 2);
		sqM.matMulExactInto(sqM, sqM);
	} catch (const std::invalid_argument&) {
		aliasMatThrew = true;
	}
	check(aliasMatThrew, "matMulExactInto rejects output aliasing input");

	bool dimThrew = false;
	try {
		UVector<UDecimal<2, 2>> badX(3u);
		(void)a.matVecExact(badX);
	} catch (const std::invalid_argument&) {
		dimThrew = true;
	}
	check(dimThrew, "matVecExact rejects dimension mismatch");
}

void test_quantize_and_freeze() {
	UMatrix<2, 2> a(16, 20), b(20, 12);
	for (size_t r = 0; r < a.rows(); ++r)
		for (size_t c = 0; c < a.cols(); ++c)
			a(r, c) = UDecimal<2, 2>::fromDouble(static_cast<double>((static_cast<int>(r * 7 + c * 3) % 19) - 9) * 0.25);
	for (size_t r = 0; r < b.rows(); ++r)
		for (size_t c = 0; c < b.cols(); ++c)
			b(r, c) = UDecimal<2, 2>::fromDouble(static_cast<double>((static_cast<int>(r * 5 + c * 11) % 17) - 8) * 0.125);

	const UMatrix<6, 4> wideUnfrozen = a.matMulWide(b);
	const UMatrixTick32 frozenA = UMatrixTick32::fromMatrix(a);
	const UMatrixTick32 frozenB = UMatrixTick32::fromMatrix(b);
	UMatrix<6, 4> wideFrozen(16, 12);
	UMatrixTick32::matMulWideInto(frozenA, frozenB, wideFrozen);
	check(wideFrozen == wideUnfrozen, "UMatrixTick32 frozen matMulWideInto matches unfrozen bit-exact");

	UMatrix<2, 2> qOut(16, 12);
	UVector<UDecimalQuantizationStatus> statuses;
	wideUnfrozen.quantizeInto(qOut, &statuses);
	check(statuses.size() == 16u * 12u, "quantizeInto populates status vector");
	check(qOut == a.matMulExact(b), "quantizeInto(matMulWide) == matMulExact");
}

void test_binary_persistence() {
	// Exercise buffered multi-chunk serialization (> 64 KiB: 16000 elements * 5 bytes = 80000 bytes)
	UMatrix<2, 2> big(100, 160);
	for (size_t r = 0; r < big.rows(); ++r) {
		for (size_t c = 0; c < big.cols(); ++c) {
			const int32_t v = static_cast<int32_t>(((r * 131u + c * 17u) % 2001u)) - 1000;
			big(r, c) = UDecimal<2, 2>::fromDouble(static_cast<double>(v) * 0.01);
		}
	}
	const std::string path = portableTempPath("udec_test_umatrix_buffered.umat");
	std::remove(path.c_str());
	check(big.saveBinary(path.c_str()), "saveBinary succeeds for >64 KiB matrix");

	UMatrix<2, 2> loaded;
	check(loaded.loadBinary(path.c_str()), "loadBinary succeeds");
	check(loaded == big, "buffered saveBinary/loadBinary round-trip bit-exact");
	std::remove(path.c_str());
}

} // namespace

int main() {
	std::printf("=== UDecimal UMatrix Test Suite ===\n");
	test_basic_ops_and_transpose();
	test_matvec_and_matmul_exact();
	test_quantize_and_freeze();
	test_binary_persistence();
	std::printf("Summary: %d checks, %d failures\n", g_checks, g_fails);
	return g_fails == 0 ? 0 : 1;
}
