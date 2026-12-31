// test_uconvert.cpp
// Dedicated CTest suite for include/UConvert.h:
// hub doors, exhaustive small FP formats (E2M1, OCP MX FP6 E3M2 & E2M3,
// FP8 E4M3 & E5M2), BF16/FP16/TF32/FP32/FP64 edges, integer converters,
// wide decimal UDEC32/UDEC64 underflow & clamp reporting, and MX block
// encode/decode across all 5 MxKind formats.
//
// SPDX-License-Identifier: Apache-2.0

#include "UConvert.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>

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

void test_hub_doors() {
	using namespace uconv;
	const UDecimal<2, 2> d("1234.5678");
	const ExactValue ev = fromUDecimal(d);
	check(ev.kind == Kind::Finite && !ev.negative, "fromUDecimal positive finite");

	Status st{};
	const UDecimal<2, 2> rt = toUDecimal<2, 2>(ev, st);
	check(rt == d && !st.rounded && !st.saturated && !st.underflow && !st.invalid,
	      "toUDecimal exact round-trip");

	// NaN -> zero + invalid
	const UDecimal<2, 2> nanOut = toUDecimal<2, 2>(ExactValue::nan(false), st);
	check(nanOut.isZero() && st.invalid, "toUDecimal(NaN) sets invalid");

	// +/-Inf -> saturate
	const UDecimal<2, 2> infOut = toUDecimal<2, 2>(ExactValue::inf(false), st);
	check(infOut == UDecimal<2, 2>("9999.9999") && st.saturated, "toUDecimal(+Inf) saturates");
	const UDecimal<2, 2> ninfOut = toUDecimal<2, 2>(ExactValue::inf(true), st);
	check(ninfOut == UDecimal<2, 2>("-9999.9999") && st.saturated, "toUDecimal(-Inf) saturates");

	// UDec16 hub door
	const UDec16 u16("12.345678901234");
	const ExactValue u16ev = udec16ToExact(u16);
	const UDec16 u16rt = exactToUdec16(u16ev, st);
	check(u16rt == u16 && !st.rounded && !st.saturated, "udec16 hub round-trip");
}

void test_exhaustive_small_fp() {
	using namespace uconv;

	// OCP MX FP6 E3M2: 64 codes, finite-only, max +/-28.0
	{
		bool allFinite = true;
		bool allRt = true;
		for (uint64_t code = 0; code < 64u; ++code) {
			const ExactValue ev = detail::fpDecode(detail::specE3M2(), code);
			if (ev.kind != Kind::Finite) allFinite = false;
			Status st{};
			const uint64_t enc = detail::fpEncode(detail::specE3M2(), ev, st);
			if (enc != code || st.rounded || st.saturated || st.invalid) allRt = false;
		}
		check(allFinite, "FP6 E3M2: all 64 codes are finite (OCP, no NaN/Inf)");
		check(allRt, "FP6 E3M2: all 64 codes round-trip bit-exact");

		const ExactValue maxPos = detail::fpDecode(detail::specE3M2(), 31u);
		const ExactValue maxNeg = detail::fpDecode(detail::specE3M2(), 63u);
		Status st{};
		check(toUDecimal<2, 2>(maxPos, st) == UDecimal<2, 2>("28.0000"), "FP6 E3M2 code 31 == +28.0");
		check(toUDecimal<2, 2>(maxNeg, st) == UDecimal<2, 2>("-28.0000"), "FP6 E3M2 code 63 == -28.0");

		// NaN / Inf saturate on finite-only E3M2
		const uint64_t nanCode = detail::fpEncode(detail::specE3M2(), ExactValue::nan(false), st);
		check(st.invalid && st.saturated && nanCode == 31u, "FP6 E3M2 NaN saturates with invalid");
		const uint64_t infCode = detail::fpEncode(detail::specE3M2(), ExactValue::inf(true), st);
		check(st.saturated && !st.invalid && infCode == 63u, "FP6 E3M2 -Inf saturates to -28");
	}

	// OCP MX FP6 E2M3: 64 codes, finite-only, max +/-7.5
	{
		bool allFinite = true;
		bool allRt = true;
		for (uint64_t code = 0; code < 64u; ++code) {
			const ExactValue ev = detail::fpDecode(detail::specE2M3(), code);
			if (ev.kind != Kind::Finite) allFinite = false;
			Status st{};
			const uint64_t enc = detail::fpEncode(detail::specE2M3(), ev, st);
			if (enc != code || st.rounded || st.saturated || st.invalid) allRt = false;
		}
		check(allFinite, "FP6 E2M3: all 64 codes are finite (OCP, no NaN/Inf)");
		check(allRt, "FP6 E2M3: all 64 codes round-trip bit-exact");

		const ExactValue maxPos = detail::fpDecode(detail::specE2M3(), 31u);
		const ExactValue maxNeg = detail::fpDecode(detail::specE2M3(), 63u);
		Status st{};
		check(toUDecimal<2, 2>(maxPos, st) == UDecimal<2, 2>("7.5000"), "FP6 E2M3 code 31 == +7.5");
		check(toUDecimal<2, 2>(maxNeg, st) == UDecimal<2, 2>("-7.5000"), "FP6 E2M3 code 63 == -7.5");
	}

	// OCP MX FP4 E2M1: 16 codes, finite-only, max +/-6.0
	{
		bool allFinite = true;
		bool allRt = true;
		for (uint64_t code = 0; code < 16u; ++code) {
			const ExactValue ev = detail::fpDecode(detail::specE2M1(), code);
			if (ev.kind != Kind::Finite) allFinite = false;
			Status st{};
			const uint64_t enc = detail::fpEncode(detail::specE2M1(), ev, st);
			if (enc != code || st.rounded || st.saturated || st.invalid) allRt = false;
		}
		check(allFinite, "FP4 E2M1: all 16 codes are finite");
		check(allRt, "FP4 E2M1: all 16 codes round-trip bit-exact");
		Status st{};
		check(toUDecimal<2, 2>(detail::fpDecode(detail::specE2M1(), 7u), st) == UDecimal<2, 2>("6.0000"),
		      "FP4 E2M1 code 7 == +6.0");
	}

	// FP8 E4M3: 256 codes (no Inf, NaN at 0x7F and 0xFF, max finite +/-448)
	{
		bool ok = true;
		for (uint32_t code = 0; code < 256u; ++code) {
			const ExactValue ev = fp8E4M3ToExact(static_cast<uint8_t>(code));
			Status st{};
			const uint8_t enc = exactToFp8E4M3(ev, st);
			if (code == 0x7Fu || code == 0xFFu) {
				if (ev.kind != Kind::NaN || enc != static_cast<uint8_t>(code)) ok = false;
			} else {
				if (ev.kind != Kind::Finite || enc != static_cast<uint8_t>(code) || st.rounded) ok = false;
			}
		}
		check(ok, "FP8 E4M3: all 256 codes round-trip");
		Status st{};
		check(toUDecimal<2, 2>(fp8E4M3ToExact(0x7Eu), st) == UDecimal<2, 2>("448.0000"), "FP8 E4M3 max == 448");
	}

	// FP8 E5M2: 256 codes (Inf at 0x7C/0xFC, NaN at 0x7D..0x7F and 0xFD..0xFF)
	{
		bool ok = true;
		for (uint32_t code = 0; code < 256u; ++code) {
			const ExactValue ev = fp8E5M2ToExact(static_cast<uint8_t>(code));
			Status st{};
			const uint8_t enc = exactToFp8E5M2(ev, st);
			const uint32_t mag = code & 0x7Fu;
			if (mag > 0x7Cu) {
				if (ev.kind != Kind::NaN || (enc & 0x7Fu) <= 0x7Cu) ok = false;
			} else if (mag == 0x7Cu) {
				if (ev.kind != Kind::Infinite || enc != static_cast<uint8_t>(code)) ok = false;
			} else {
				if (ev.kind != Kind::Finite || enc != static_cast<uint8_t>(code) || st.rounded) ok = false;
			}
		}
		check(ok, "FP8 E5M2: all 256 codes round-trip");
	}
}

void test_standard_fp_and_integers() {
	using namespace uconv;

	// FP16 edges
	const uint16_t fp16Cases[] = { 0x0000u, 0x8000u, 0x0001u, 0x03FFu, 0x0400u, 0x3C00u, 0x7BFFu, 0x7C00u, 0xFC00u };
	bool fp16Ok = true;
	for (uint16_t bits : fp16Cases) {
		Status st{};
		const uint16_t rt = exactToFp16(fp16ToExact(bits), st);
		if (rt != bits || st.rounded) fp16Ok = false;
	}
	check(fp16Ok, "FP16 boundary values round-trip bit-exact");

	// BF16 edges + ties-to-even
	const uint16_t bf16Cases[] = { 0x0000u, 0x8000u, 0x0001u, 0x0080u, 0x3F80u, 0x7F7Fu, 0x7F80u, 0xFF80u };
	bool bf16Ok = true;
	for (uint16_t bits : bf16Cases) {
		Status st{};
		const uint16_t rt = exactToBf16(bf16ToExact(bits), st);
		if (rt != bits || st.rounded) bf16Ok = false;
	}
	check(bf16Ok, "BF16 boundary values round-trip bit-exact");

	// TF32 round-trip
	{
		Status st{};
		const uint32_t tfOne = 0x3F800000u;
		const uint32_t rt = exactToTf32(tf32ToExact(tfOne), st);
		check(rt == tfOne && !st.rounded, "TF32 1.0 round-trip");
	}

	// FP32 & FP64 subnormal / max / special values
	{
		Status st{};
		const uint32_t f32MinSub = 0x00000001u;
		check(exactToFp32(fp32ToExact(f32MinSub), st) == f32MinSub && !st.rounded, "FP32 min subnormal round-trip");

		const uint64_t f64MinSub = 0x0000000000000001ULL;
		check(exactToFp64(fp64ToExact(f64MinSub), st) == f64MinSub && !st.rounded, "FP64 min subnormal round-trip");
		const uint64_t f64Max = 0x7FEFFFFFFFFFFFFFULL;
		check(exactToFp64(fp64ToExact(f64Max), st) == f64Max && !st.rounded, "FP64 max finite round-trip");

		// Underflow when converting FP64 min subnormal to FP32
		const uint32_t uflow = exactToFp32(fp64ToExact(f64MinSub), st);
		check(uflow == 0u && st.underflow && st.rounded, "FP64 min subnormal -> FP32 sets underflow & rounded");
	}

	// Integer converters (int8, uint8, int4, uint4)
	{
		Status st{};
		check(exactToInt8(int8ToExact(-128), st) == -128 && !st.saturated, "int8 -128 round-trip");
		check(exactToInt8(int8ToExact(127), st) == 127 && !st.saturated, "int8 127 round-trip");
		check(exactToInt8(exactFromDecimal("2.5"), st) == 2 && st.rounded, "int8 RNE tie 2.5 -> 2");
		check(exactToInt8(exactFromDecimal("3.5"), st) == 4 && st.rounded, "int8 RNE tie 3.5 -> 4");
		check(exactToInt8(exactFromDecimal("999"), st) == 127 && st.saturated, "int8 saturation");

		check(exactToUint8(uint8ToExact(255u), st) == 255u && !st.saturated, "uint8 255 round-trip");
		check(exactToUint8(exactFromDecimal("-5"), st) == 0u && st.saturated, "uint8 negative saturates to 0");

		bool int4Ok = true;
		for (int nibble = 0; nibble < 16; ++nibble) {
			const int rt = exactToInt4(int4ToExact(nibble), st);
			if (rt != nibble || st.saturated || st.rounded) int4Ok = false;
		}
		check(int4Ok, "int4 all 16 two's-complement nibbles round-trip");
		check(exactToInt4(exactFromDecimal("-8"), st) == 8 && !st.saturated, "int4 -8 encodes to 0x8");
		check(exactToInt4(exactFromDecimal("7"), st) == 7 && !st.saturated, "int4 7 encodes to 0x7");
		check(exactToUint4(uint4ToExact(15u), st) == 15u && !st.saturated, "uint4 15 round-trip");
	}
}

void test_wide_decimal() {
	using namespace uconv;

	// UDEC32 exact round-trip
	uint8_t buf32[32] = {};
	Status st{};
	const ExactValue ev = exactFromDecimal("-123456789012345.67890123456789");
	exactToUdec32(ev, st, buf32);
	check(!st.rounded && !st.saturated && !st.underflow && !st.invalid, "UDEC32 encode exact");
	Status decSt{};
	const ExactValue rt = udec32ToExact(buf32, &decSt);
	check(rt.kind == Kind::Finite && rt.negative && rt.value == ev.value && !decSt.invalid && !decSt.saturated,
	      "UDEC32 decode round-trip");

	// Tiny nonzero FP64 subnormal -> UDEC32 must set underflow=true AND rounded=true
	const ExactValue tinySub = fp64ToExact(0x0000000000000001ULL);
	exactToUdec32(tinySub, st, buf32);
	check(st.rounded && st.underflow && !st.saturated && !st.invalid,
	      "UDEC32 tiny nonzero sets underflow=true and rounded=true");

	// Out-of-range limb clamping in udec32ToExact reports invalid+saturated
	uint8_t bad32[32];
	std::memset(bad32, 0xFF, sizeof(bad32));
	(void)udec32ToExact(bad32, &decSt);
	check(decSt.invalid && decSt.saturated, "udec32ToExact reports clamping of out-of-range limbs");

	// UDEC64 exact round-trip + underflow check
	uint8_t buf64[64] = {};
	exactToUdec64(ev, st, buf64);
	check(!st.rounded && !st.saturated && !st.underflow && !st.invalid, "UDEC64 encode exact");
	const ExactValue rt64 = udec64ToExact(buf64, &decSt);
	check(rt64.kind == Kind::Finite && rt64.negative && rt64.value == ev.value && !decSt.invalid,
	      "UDEC64 decode round-trip");
	exactToUdec64(tinySub, st, buf64);
	check(st.rounded && st.underflow, "UDEC64 tiny nonzero sets underflow=true");
}

void test_mx_blocks() {
	using namespace uconv;

	const MxKind kinds[] = {
		MxKind::Fp8E4M3, MxKind::Fp8E5M2, MxKind::Fp6E3M2, MxKind::Fp6E2M3, MxKind::Fp4E2M1
	};

	for (MxKind k : kinds) {
		ExactValue in[32];
		for (unsigned i = 0; i < 32; ++i) {
			in[i] = exactFromDecimal((i % 2 == 0) ? "1.0" : "-0.5");
		}
		Status st{};
		uint8_t scaleByte = 0;
		uint8_t packed[32] = {};
		mxEncodeBlock(k, in, st, scaleByte, packed);
		check(!st.rounded && !st.saturated && !st.invalid, "MX block exact power-of-2 encode");

		ExactValue out[32];
		mxDecodeBlock(k, scaleByte, packed, out);
		bool rtOk = true;
		for (unsigned i = 0; i < 32; ++i) {
			if (out[i].kind != Kind::Finite || out[i].negative != in[i].negative || !(out[i].value == in[i].value))
				rtOk = false;
		}
		check(rtOk, "MX block decode round-trip");

		// scaleByte == 255 -> all NaN
		mxDecodeBlock(k, 255u, packed, out);
		bool allNaN = true;
		for (unsigned i = 0; i < 32; ++i) {
			if (out[i].kind != Kind::NaN) allNaN = false;
		}
		check(allNaN, "MX block scaleByte=255 decodes to all NaN");
	}

	// OCP MX FP6 E3M2 max value (28.0) in a block with scale=1.0 (scaleByte=127)
	{
		ExactValue in[32];
		for (unsigned i = 0; i < 32; ++i) in[i] = ExactValue::zero(false);
		in[0] = exactFromDecimal("28.0");
		in[1] = exactFromDecimal("-28.0");
		Status st{};
		uint8_t scaleByte = 0;
		uint8_t packed[32] = {};
		mxEncodeBlock(MxKind::Fp6E3M2, in, st, scaleByte, packed);
		check(scaleByte == 127u && !st.rounded && !st.saturated, "MX FP6 E3M2 encodes +/-28.0 at scale 1.0");
		ExactValue out[32];
		mxDecodeBlock(MxKind::Fp6E3M2, scaleByte, packed, out);
		Status cs{};
		check(toUDecimal<2, 2>(out[0], cs) == UDecimal<2, 2>("28.0000") &&
		      toUDecimal<2, 2>(out[1], cs) == UDecimal<2, 2>("-28.0000"),
		      "MX FP6 E3M2 decodes +/-28.0 exact");
	}

	// Scale retry must not leak stale status flags from discarded attempt:
	// Choose a block where lane 0 rounds up past max finite at initial sharedExp,
	// forcing ++sharedExp, while the final attempt at sharedExp+1 is exact (or has clean flags).
	{
		ExactValue in[32];
		for (unsigned i = 0; i < 32; ++i) in[i] = ExactValue::zero(false);
		// For FP4 E2M1 (emaxExp=2, max finite = 6.0):
		// amax = 7.0 -> floor(log2(7))=2 -> initial sharedExp = 2 - 2 = 0 -> 7.0 saturates E2M1 (max 6.0)!
		// Retry at sharedExp = 1 scales 7.0 -> 3.5 -> encodes cleanly as 4.0 (rounded=true, saturated=false, underflow=false).
		// Put a tiny lane that underflows at sharedExp=0? Actually if sharedExp increases, small lanes get smaller;
		// instead verify saturated does NOT leak from the discarded attempt!
		in[0] = exactFromDecimal("7.0");
		Status st{};
		uint8_t scaleByte = 0;
		uint8_t packed[16] = {};
		mxEncodeBlock(MxKind::Fp4E2M1, in, st, scaleByte, packed);
		check(scaleByte == 128u && !st.saturated && st.rounded,
		      "MX scale retry clears saturated flag from discarded attempt");
	}

	// Invalid MxKind throws std::invalid_argument
	{
		bool threw = false;
		try {
			ExactValue out[32];
			uint8_t packed[32] = {};
			mxDecodeBlock(static_cast<MxKind>(99), 127u, packed, out);
		} catch (const std::invalid_argument&) {
			threw = true;
		}
		check(threw, "invalid MxKind throws std::invalid_argument");
	}
}

} // namespace

int main() {
	std::printf("=== UDecimal UConvert Test Suite ===\n");
	test_hub_doors();
	test_exhaustive_small_fp();
	test_standard_fp_and_integers();
	test_wide_decimal();
	test_mx_blocks();
	std::printf("Summary: %d checks, %d failures\n", g_checks, g_fails);
	return g_fails == 0 ? 0 : 1;
}
