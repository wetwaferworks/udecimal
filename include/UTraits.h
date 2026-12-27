// UTraits.h
// Lightweight C-style compile-time type traits, limits, and move/forward
// primitives for UDecimal with zero C++ STL <type_traits>/<utility>/<limits>
// dependencies and full CUDA __host__ __device__ support.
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

#ifndef UDECIMAL_INCLUDE_UTRAITS_H_
#define UDECIMAL_INCLUDE_UTRAITS_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__CUDACC__)
#  define U_TRAITS_HD __host__ __device__
#else
#  define U_TRAITS_HD
#endif

template <typename T, T V>
struct u_integral_constant
{
	static constexpr T value = V;
	using value_type = T;
	using type = u_integral_constant<T, V>;
	U_TRAITS_HD constexpr operator value_type() const noexcept { return value; }
	U_TRAITS_HD constexpr value_type operator()() const noexcept { return value; }
};

using u_true_type  = u_integral_constant<bool, true>;
using u_false_type = u_integral_constant<bool, false>;

template <bool B, typename T = void> struct u_enable_if {};
template <typename T> struct u_enable_if<true, T> { using type = T; };
template <bool B, typename T = void> using u_enable_if_t = typename u_enable_if<B, T>::type;

template <typename T, typename U> struct u_is_same : u_false_type {};
template <typename T> struct u_is_same<T, T> : u_true_type {};
template <typename T, typename U> inline constexpr bool u_is_same_v = u_is_same<T, U>::value;

template <typename T> struct u_remove_const { using type = T; };
template <typename T> struct u_remove_const<const T> { using type = T; };
template <typename T> struct u_remove_volatile { using type = T; };
template <typename T> struct u_remove_volatile<volatile T> { using type = T; };
template <typename T> struct u_remove_cv { using type = typename u_remove_volatile<typename u_remove_const<T>::type>::type; };
template <typename T> using u_remove_cv_t = typename u_remove_cv<T>::type;

template <typename T> struct u_remove_reference { using type = T; };
template <typename T> struct u_remove_reference<T&> { using type = T; };
template <typename T> struct u_remove_reference<T&&> { using type = T; };
template <typename T> using u_remove_reference_t = typename u_remove_reference<T>::type;

namespace u_traits_detail
{
template <typename T> struct is_integral_base : u_false_type {};
template <> struct is_integral_base<bool>               : u_true_type {};
template <> struct is_integral_base<char>               : u_true_type {};
template <> struct is_integral_base<signed char>        : u_true_type {};
template <> struct is_integral_base<uint8_t>            : u_true_type {};
template <> struct is_integral_base<short>              : u_true_type {};
template <> struct is_integral_base<unsigned short>     : u_true_type {};
template <> struct is_integral_base<int>                : u_true_type {};
template <> struct is_integral_base<unsigned int>       : u_true_type {};
template <> struct is_integral_base<long>               : u_true_type {};
template <> struct is_integral_base<unsigned long>      : u_true_type {};
template <> struct is_integral_base<long long>          : u_true_type {};
template <> struct is_integral_base<unsigned long long> : u_true_type {};

template <typename T> struct is_floating_base : u_false_type {};
template <> struct is_floating_base<float>       : u_true_type {};
template <> struct is_floating_base<double>      : u_true_type {};
template <> struct is_floating_base<long double> : u_true_type {};

template <typename T, bool IsInt = is_integral_base<u_remove_cv_t<T>>::value>
struct is_signed_impl : u_false_type {};

template <typename T>
struct is_signed_impl<T, true> : u_integral_constant<bool, (static_cast<T>(-1) < static_cast<T>(0))> {};

template <>
struct is_signed_impl<float, false> : u_true_type {};
template <>
struct is_signed_impl<double, false> : u_true_type {};
template <>
struct is_signed_impl<long double, false> : u_true_type {};
} // namespace u_traits_detail

template <typename T> struct u_is_integral : u_traits_detail::is_integral_base<u_remove_cv_t<T>> {};
template <typename T> inline constexpr bool u_is_integral_v = u_is_integral<T>::value;

template <typename T> struct u_is_floating_point : u_traits_detail::is_floating_base<u_remove_cv_t<T>> {};
template <typename T> inline constexpr bool u_is_floating_point_v = u_is_floating_point<T>::value;

template <typename T> struct u_is_signed : u_traits_detail::is_signed_impl<u_remove_cv_t<T>> {};
template <typename T> inline constexpr bool u_is_signed_v = u_is_signed<T>::value;

template <typename T>
struct u_is_trivially_copyable : u_integral_constant<bool, __is_trivially_copyable(T)> {};
template <typename T> inline constexpr bool u_is_trivially_copyable_v = u_is_trivially_copyable<T>::value;

#if defined(__clang__) || defined(_MSC_VER)
template <typename T>
struct u_is_trivially_destructible : u_integral_constant<bool, __is_trivially_destructible(T)> {};
#elif defined(__GNUC__) && __GNUC__ >= 5
template <typename T>
struct u_is_trivially_destructible : u_integral_constant<bool, __has_trivial_destructor(T)> {};
#else
template <typename T>
struct u_is_trivially_destructible : u_is_trivially_copyable<T> {};
#endif
template <typename T> inline constexpr bool u_is_trivially_destructible_v = u_is_trivially_destructible<T>::value;

template <typename T>
U_TRAITS_HD constexpr u_remove_reference_t<T>&& u_move(T&& x) noexcept
{
	return static_cast<u_remove_reference_t<T>&&>(x);
}

template <typename T>
U_TRAITS_HD constexpr T&& u_forward(u_remove_reference_t<T>& x) noexcept
{
	return static_cast<T&&>(x);
}

template <typename T>
U_TRAITS_HD constexpr T&& u_forward(u_remove_reference_t<T>&& x) noexcept
{
	return static_cast<T&&>(x);
}

class UTraits
{
public:
	template <typename T>
	U_TRAITS_HD static constexpr u_remove_reference_t<T>&& move(T&& x) noexcept
	{
		return u_move(x);
	}

	template <typename T>
	U_TRAITS_HD static constexpr T&& forward(u_remove_reference_t<T>& x) noexcept
	{
		return u_forward<T>(x);
	}

	U_TRAITS_HD static constexpr size_t maxSize() noexcept { return SIZE_MAX; }
	U_TRAITS_HD static constexpr int32_t maxI32() noexcept { return INT32_MAX; }
	U_TRAITS_HD static constexpr int32_t minI32() noexcept { return INT32_MIN; }
	U_TRAITS_HD static constexpr int64_t maxI64() noexcept { return INT64_MAX; }
	U_TRAITS_HD static constexpr int64_t minI64() noexcept { return INT64_MIN; }
	U_TRAITS_HD static constexpr uint64_t maxU64() noexcept { return UINT64_MAX; }
};

#undef U_TRAITS_HD

#endif // UDECIMAL_INCLUDE_UTRAITS_H_
