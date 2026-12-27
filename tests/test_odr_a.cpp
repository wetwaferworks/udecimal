// SPDX-License-Identifier: Apache-2.0
// Multi-TU ODR & header-hygiene test (translation unit A).
#include "UDecimal.h"
#include "UMatrix.h"

#include <cstdio>

extern int udec_odr_tu_b_check();

int main()
{
	const UDecimal<2, 2> a("12.3450");
	const UDecimal<2, 2> b("2.0000");
	const UDecimal<2, 2> c = UDecimal<2, 2>::fma(a, b, UDecimal<2, 2>("0.3100"));
	const UDecimal<2, 2> r = UDecimal<2, 2>("9.0000").sqrt();
	const UDecimal<4, 4> w = c.castTo<4, 4>();
	UMatrix<2, 2> m(2, 2);
	m(0, 0) = a; m(0, 1) = b;
	m(1, 0) = c; m(1, 1) = r;
	const bool okA = (c == UDecimal<2, 2>("25.0000")) &&
		(r == UDecimal<2, 2>("3.0000")) &&
		(w == UDecimal<4, 4>("25.0000")) &&
		(m(1, 1) == r);
	const int okB = udec_odr_tu_b_check();
	const bool allOk = okA && (okB == 0);
	std::printf("udecimal_test_odr: %s (tuA=%d tuB=%d)\n", allOk ? "PASS" : "FAIL", okA ? 1 : 0, okB == 0 ? 1 : 0);
	return allOk ? 0 : 1;
}
