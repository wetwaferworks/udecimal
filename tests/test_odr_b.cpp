// SPDX-License-Identifier: Apache-2.0
// Multi-TU ODR & header-hygiene test (translation unit B).
#include "UDecimal.h"
#include "UMatrix.h"

int udec_odr_tu_b_check()
{
	const UDecimal<2, 2> x = UDecimal<2, 2>::fromDouble(3.25);
	const UDecimal<2, 2> y = UDecimal<2, 2>::fromFloat(1.75f);
	const UDecimal<2, 2> z = (x + y).roundTo(1);
	const UDecimal<1, 2> narrow = x.castTo<1, 2>();
	UMatrix<2, 2> m(2, 2);
	m(0, 0) = x; m(0, 1) = y;
	m(1, 0) = z; m(1, 1) = UDecimal<2, 2>("0.50");
	const UMatrix<2, 2> doubled = 2 * m;
	const bool ok = (z == UDecimal<2, 2>("5.0000")) &&
		(narrow == UDecimal<1, 2>("3.2500")) &&
		(doubled(0, 0) == UDecimal<2, 2>("6.5000")) &&
		(udec_effective_backend() != static_cast<UDecBackend>(-1));
	return ok ? 0 : 1;
}

const UDecCpuInfo* udec_odr_tu_b_cpu_info_ptr()
{
	return &udec_cpu_info();
}

UDecBackend udec_odr_tu_b_get_backend()
{
	return udec_get_backend();
}
