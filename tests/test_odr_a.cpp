// SPDX-License-Identifier: Apache-2.0
// Multi-TU ODR & header-hygiene test (translation unit A).
#include "UDecimal.h"
#include "UMatrix.h"

#include <cstdio>

extern int udec_odr_tu_b_check();
extern const UDecCpuInfo* udec_odr_tu_b_cpu_info_ptr();
extern UDecBackend udec_odr_tu_b_get_backend();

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
	const bool ptrSame = (&udec_cpu_info() == udec_odr_tu_b_cpu_info_ptr());
	const UDecBackend prevB = udec_get_backend();
	udec_set_backend(UDecBackend::Scalar);
	const bool visScalar = (udec_odr_tu_b_get_backend() == UDecBackend::Scalar);
	udec_set_backend(UDecBackend::Auto);
	const bool visAuto = (udec_odr_tu_b_get_backend() == UDecBackend::Auto);
	udec_set_backend(prevB);
	const bool okXtu = ptrSame && visScalar && visAuto;
	const bool allOk = okA && (okB == 0) && okXtu;
	std::printf("udecimal_test_odr: %s (tuA=%d tuB=%d xtu=%d)\n", allOk ? "PASS" : "FAIL", okA ? 1 : 0, okB == 0 ? 1 : 0, okXtu ? 1 : 0);
	return allOk ? 0 : 1;
}
