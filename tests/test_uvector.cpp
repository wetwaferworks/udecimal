// test_uvector.cpp
// Dedicated CTest suite for UVector<T> and USpan<T> (include/UVector.h):
// constructors, growth, alignment, self-aliasing resize/assign/push_back,
// non-trivial element lifetimes, bounds checks, and USpan views.
//
// SPDX-License-Identifier: Apache-2.0

#include "UVector.h"

#include <cstdint>
#include <cstdio>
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

struct Tracked {
	static int live;
	int value;
	std::string label;

	Tracked() : value(0), label("default") { ++live; }
	explicit Tracked(int v, const char* s = "init") : value(v), label(s) { ++live; }
	Tracked(const Tracked& o) : value(o.value), label(o.label) { ++live; }
	Tracked(Tracked&& o) noexcept : value(o.value), label(static_cast<std::string&&>(o.label)) { ++live; }
	Tracked& operator=(const Tracked& o) {
		value = o.value;
		label = o.label;
		return *this;
	}
	Tracked& operator=(Tracked&& o) noexcept {
		value = o.value;
		label = static_cast<std::string&&>(o.label);
		return *this;
	}
	~Tracked() { --live; }
	bool operator==(const Tracked& o) const { return value == o.value && label == o.label; }
};

int Tracked::live = 0;

void test_basic_and_growth() {
	UVector<int32_t> v;
	check(v.empty() && v.size() == 0u && v.capacity() == 0u, "default UVector is empty");
	for (int32_t i = 0; i < 200; ++i) v.push_back(i * 5 - 10);
	check(v.size() == 200u, "push_back 200 elements");
	check((reinterpret_cast<uintptr_t>(v.data()) & 63u) == 0u, "UVector data is 64-byte aligned");
	bool valsOk = true;
	for (int32_t i = 0; i < 200; ++i) {
		if (v[static_cast<size_t>(i)] != i * 5 - 10) valsOk = false;
	}
	check(valsOk, "push_back values preserved across reallocations");
	check(v.front() == -10 && v.back() == 199 * 5 - 10, "front/back match");

	bool threw = false;
	try {
		(void)v.at(200u);
	} catch (const std::out_of_range&) {
		threw = true;
	}
	check(threw, "at(size) throws std::out_of_range");

	v.pop_back();
	check(v.size() == 199u, "pop_back decrements size");
	v.clear();
	check(v.empty() && v.capacity() >= 200u, "clear resets size and preserves capacity");
}

void test_self_alias_trivial() {
	// Self-aliasing resize that forces reallocation
	UVector<int32_t> v;
	v.push_back(42);
	v.push_back(99);
	const size_t targetSize = v.capacity() + 32u;
	v.resize(targetSize, v[0]);
	check(v.size() == targetSize, "resize(grow, v[0]) sets expected size");
	bool ok = (v[0] == 42 && v[1] == 99);
	for (size_t i = 2; i < targetSize; ++i) {
		if (v[i] != 42) ok = false;
	}
	check(ok, "resize(grow, v[0]) preserves self-aliased fill value");

	// Self-aliasing assign within existing capacity
	v.assign(5u, v[1]);
	check(v.size() == 5u, "assign(within cap, v[1]) sets size");
	ok = true;
	for (size_t i = 0; i < 5u; ++i) {
		if (v[i] != 99) ok = false;
	}
	check(ok, "assign(within cap, v[1]) preserves self-aliased value");

	// Self-aliasing assign exceeding capacity
	const size_t bigSize = v.capacity() + 40u;
	v.assign(bigSize, v[0]);
	ok = (v.size() == bigSize);
	for (size_t i = 0; i < bigSize; ++i) {
		if (v[i] != 99) ok = false;
	}
	check(ok, "assign(exceed cap, v[0]) preserves self-aliased value");

	// Self-aliasing range assign
	for (size_t i = 0; i < 6u; ++i) v[i] = static_cast<int32_t>(i + 10u);
	v.assign(v.data() + 1u, v.data() + 5u);
	check(v.size() == 4u && v[0] == 11 && v[1] == 12 && v[2] == 13 && v[3] == 14,
	      "assign(self subrange) copies safely");

	// Self-aliasing push_back at exact capacity boundary
	UVector<int32_t> exact;
	exact.reserve(4u);
	exact.push_back(7);
	exact.push_back(8);
	exact.push_back(9);
	exact.push_back(10);
	exact.push_back(exact[0]);
	check(exact.size() == 5u && exact[4] == 7, "push_back(exact[0]) across reallocation");
}

void test_self_alias_nontrivial() {
	check(Tracked::live == 0, "Tracked starts with 0 live instances");
	{
		UVector<Tracked> v;
		v.push_back(Tracked(11, "alpha_long_string_to_force_heap_allocation"));
		v.push_back(Tracked(22, "beta_long_string_to_force_heap_allocation"));
		const size_t targetSize = v.capacity() + 16u;
		v.resize(targetSize, v[0]);
		bool ok = (v.size() == targetSize && v[0].value == 11 && v[1].value == 22);
		for (size_t i = 2; i < targetSize; ++i) {
			if (v[i].value != 11 || v[i].label != "alpha_long_string_to_force_heap_allocation") ok = false;
		}
		check(ok, "non-trivial resize(grow, v[0]) safe from UAF");

		// assign within capacity with self-aliased element
		v.assign(4u, v[1]);
		ok = (v.size() == 4u);
		for (size_t i = 0; i < 4u; ++i) {
			if (v[i].value != 22 || v[i].label != "beta_long_string_to_force_heap_allocation") ok = false;
		}
		check(ok, "non-trivial assign(within cap, v[1]) safe from destroyed-element read");

		// shrink resize destroys excess elements cleanly
		v.resize(2u, Tracked(99, "unused"));
		check(v.size() == 2u && Tracked::live == 2, "shrink resize destroys excess elements");

		// copy, move, self-assignment
		UVector<Tracked> copyV(v);
		check(copyV == v && Tracked::live == 4, "copy constructor duplicates elements");
		UVector<Tracked>& copyRef = copyV;
		copyV = copyRef;
		check(copyV == v && Tracked::live == 4, "self copy-assignment is a safe no-op");
		UVector<Tracked> movedV(u_move(copyV));
		check(copyV.empty() && movedV == v && Tracked::live == 4, "move constructor transfers ownership");
	}
	check(Tracked::live == 0, "all Tracked instances destroyed with zero leaks");
}

void test_uspan() {
	USpan<int32_t> emptySpan;
	check(emptySpan.empty() && emptySpan.size() == 0u && emptySpan.data() == nullptr, "default USpan is empty");

	UVector<int32_t> v(8u, 0);
	for (size_t i = 0; i < v.size(); ++i) v[i] = static_cast<int32_t>(i * 3u + 1u);

	USpan<int32_t> sp = v.span();
	check(!sp.empty() && sp.size() == 8u && sp.data() == v.data(), "mutable USpan from UVector");
	sp[3] = 777;
	check(v[3] == 777, "USpan mutation reflects in backing UVector");

	USpan<const int32_t> csp(sp);
	check(csp.size() == 8u && csp[3] == 777, "USpan<T> converts to USpan<const T>");
	int32_t sum = 0;
	for (const int32_t x : csp) sum += x;
	check(sum == 1 + 4 + 7 + 777 + 13 + 16 + 19 + 22, "USpan begin/end iteration");
}

} // namespace

int main() {
	std::printf("=== UDecimal UVector & USpan Test Suite ===\n");
	test_basic_and_growth();
	test_self_alias_trivial();
	test_self_alias_nontrivial();
	test_uspan();
	std::printf("Summary: %d checks, %d failures\n", g_checks, g_fails);
	return g_fails == 0 ? 0 : 1;
}
