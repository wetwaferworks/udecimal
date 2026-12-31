// UVector.h
// Lightweight C-backed dynamic array (zero <vector>) with 64-byte SIMD-aligned
// C allocation, inline AVX-512 / AVX2 bulk copy/zero/fill for trivially
// copyable types, and a CUDA __host__ __device__ USpan<T> device-view helper.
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

#ifndef UDECIMAL_INCLUDE_UVECTOR_H_
#define UDECIMAL_INCLUDE_UVECTOR_H_

#include "UAlgorithm.h"
#include "UMemory.h"
#include "UTraits.h"

#include <new>
#include <stddef.h>
#include <stdexcept>
#include <stdint.h>

#if defined(__CUDACC__)
#  define U_VEC_HD __host__ __device__
#else
#  define U_VEC_HD
#endif

// Lightweight non-owning view for passing contiguous UVector<T> buffers into
// CUDA __host__ __device__ kernels and scalar/SIMD routines.
template <typename T>
struct USpan
{
	T* ptr{nullptr};
	size_t count{0};

	U_VEC_HD constexpr USpan() noexcept {}
	U_VEC_HD constexpr USpan(T* p, size_t n) noexcept : ptr(p), count(n) {}
	template <typename U, u_enable_if_t<u_is_same_v<const U, T>, int> = 0>
	U_VEC_HD constexpr USpan(USpan<U> o) noexcept : ptr(o.ptr), count(o.count) {}

	[[nodiscard]] U_VEC_HD constexpr T* data() const noexcept { return ptr; }
	[[nodiscard]] U_VEC_HD constexpr size_t size() const noexcept { return count; }
	[[nodiscard]] U_VEC_HD constexpr bool empty() const noexcept { return count == 0u; }
	[[nodiscard]] U_VEC_HD constexpr T& operator[](size_t i) const noexcept { return ptr[i]; }
	[[nodiscard]] U_VEC_HD constexpr T* begin() const noexcept { return ptr; }
	[[nodiscard]] U_VEC_HD constexpr T* end() const noexcept { return ptr + count; }
};

template <typename T, size_t Alignment = 64u>
class UVector
{
	static_assert(Alignment >= alignof(T) && ((Alignment & (Alignment - 1u)) == 0u),
	              "UVector Alignment must be a power of two >= alignof(T)");

	T* data_{nullptr};
	size_t size_{0};
	size_t cap_{0};

	static inline T* allocRaw(size_t count)
	{
		if (count == 0u) return nullptr;
		if (count > SIZE_MAX / sizeof(T)) throw std::length_error("UVector size overflow");
		void* p = UMemory::alignedAlloc(count * sizeof(T), Alignment);
		if (p == nullptr) throw std::bad_alloc();
		return static_cast<T*>(p);
	}

	static inline void destroyRange(T* p, size_t n) noexcept
	{
		if constexpr (!u_is_trivially_destructible_v<T>)
		{
			for (size_t i = n; i-- > 0;) p[i].~T();
		}
		else
		{
			(void)p;
			(void)n;
		}
	}

	static inline void defaultConstructRange(T* p, size_t n)
	{
		if (n == 0u) return;
		if constexpr (u_is_integral_v<T> || u_is_floating_point_v<T>)
		{
			UMemory::zeroBytes(p, n * sizeof(T));
		}
		else
		{
			size_t constructed = 0u;
			try
			{
				for (; constructed < n; ++constructed) ::new (static_cast<void*>(p + constructed)) T();
			}
			catch (...)
			{
				destroyRange(p, constructed);
				throw;
			}
		}
	}

	static inline void fillConstructRange(T* p, size_t n, const T& val)
	{
		if (n == 0u) return;
		if constexpr (u_is_trivially_copyable_v<T>)
		{
			UAlgorithm::fillN(p, n, val);
		}
		else
		{
			size_t constructed = 0u;
			try
			{
				for (; constructed < n; ++constructed) ::new (static_cast<void*>(p + constructed)) T(val);
			}
			catch (...)
			{
				destroyRange(p, constructed);
				throw;
			}
		}
	}

	static inline void copyConstructRange(T* dst, const T* src, size_t n)
	{
		if (n == 0u) return;
		if constexpr (u_is_trivially_copyable_v<T>)
		{
			UMemory::copyBytes(dst, src, n * sizeof(T));
		}
		else
		{
			size_t constructed = 0u;
			try
			{
				for (; constructed < n; ++constructed) ::new (static_cast<void*>(dst + constructed)) T(src[constructed]);
			}
			catch (...)
			{
				destroyRange(dst, constructed);
				throw;
			}
		}
	}

	static inline void moveConstructRange(T* dst, T* src, size_t n)
	{
		if (n == 0u) return;
		if constexpr (u_is_trivially_copyable_v<T>)
		{
			UMemory::copyBytes(dst, src, n * sizeof(T));
		}
		else
		{
			size_t constructed = 0u;
			try
			{
				for (; constructed < n; ++constructed) ::new (static_cast<void*>(dst + constructed)) T(u_move(src[constructed]));
			}
			catch (...)
			{
				destroyRange(dst, constructed);
				throw;
			}
		}
	}

public:
	using value_type = T;
	using size_type = size_t;

	UVector() noexcept = default;

	explicit UVector(size_t n)
	{
		if (n > 0u)
		{
			T* p = allocRaw(n);
			try
			{
				defaultConstructRange(p, n);
			}
			catch (...)
			{
				UMemory::alignedFree(p);
				throw;
			}
			data_ = p;
			size_ = n;
			cap_ = n;
		}
	}

	UVector(size_t n, const T& val)
	{
		if (n > 0u)
		{
			T* p = allocRaw(n);
			try
			{
				fillConstructRange(p, n, val);
			}
			catch (...)
			{
				UMemory::alignedFree(p);
				throw;
			}
			data_ = p;
			size_ = n;
			cap_ = n;
		}
	}

	UVector(const T* first, const T* last)
	{
		if (last > first)
		{
			const size_t n = static_cast<size_t>(last - first);
			T* p = allocRaw(n);
			try
			{
				copyConstructRange(p, first, n);
			}
			catch (...)
			{
				UMemory::alignedFree(p);
				throw;
			}
			data_ = p;
			size_ = n;
			cap_ = n;
		}
	}

	UVector(const UVector& other)
	{
		if (other.size_ > 0u)
		{
			T* p = allocRaw(other.size_);
			try
			{
				copyConstructRange(p, other.data_, other.size_);
			}
			catch (...)
			{
				UMemory::alignedFree(p);
				throw;
			}
			data_ = p;
			size_ = other.size_;
			cap_ = other.size_;
		}
	}

	UVector(UVector&& other) noexcept
		: data_(other.data_), size_(other.size_), cap_(other.cap_)
	{
		other.data_ = nullptr;
		other.size_ = 0u;
		other.cap_ = 0u;
	}

	~UVector() noexcept
	{
		if (data_ != nullptr)
		{
			destroyRange(data_, size_);
			UMemory::alignedFree(data_);
		}
	}

	UVector& operator=(const UVector& other)
	{
		if (this == &other) return *this;
		UVector tmp(other);
		swap(tmp);
		return *this;
	}

	UVector& operator=(UVector&& other) noexcept
	{
		if (this == &other) return *this;
		if (data_ != nullptr)
		{
			destroyRange(data_, size_);
			UMemory::alignedFree(data_);
		}
		data_ = other.data_;
		size_ = other.size_;
		cap_ = other.cap_;
		other.data_ = nullptr;
		other.size_ = 0u;
		other.cap_ = 0u;
		return *this;
	}

	void swap(UVector& other) noexcept
	{
		UAlgorithm::swap(data_, other.data_);
		UAlgorithm::swap(size_, other.size_);
		UAlgorithm::swap(cap_, other.cap_);
	}

	[[nodiscard]] T* data() noexcept { return data_; }
	[[nodiscard]] const T* data() const noexcept { return data_; }
	[[nodiscard]] size_t size() const noexcept { return size_; }
	[[nodiscard]] size_t capacity() const noexcept { return cap_; }
	[[nodiscard]] bool empty() const noexcept { return size_ == 0u; }
	[[nodiscard]] constexpr size_t max_size() const noexcept { return SIZE_MAX / sizeof(T); }

	[[nodiscard]] T* begin() noexcept { return data_; }
	[[nodiscard]] T* end() noexcept { return data_ + size_; }
	[[nodiscard]] const T* begin() const noexcept { return data_; }
	[[nodiscard]] const T* end() const noexcept { return data_ + size_; }
	[[nodiscard]] const T* cbegin() const noexcept { return data_; }
	[[nodiscard]] const T* cend() const noexcept { return data_ + size_; }

	[[nodiscard]] USpan<T> span() noexcept { return USpan<T>(data_, size_); }
	[[nodiscard]] USpan<const T> span() const noexcept { return USpan<const T>(data_, size_); }

	[[nodiscard]] T& operator[](size_t i) noexcept { return data_[i]; }
	[[nodiscard]] const T& operator[](size_t i) const noexcept { return data_[i]; }

	[[nodiscard]] T& at(size_t i)
	{
		if (i >= size_) throw std::out_of_range("UVector::at index out of range");
		return data_[i];
	}
	[[nodiscard]] const T& at(size_t i) const
	{
		if (i >= size_) throw std::out_of_range("UVector::at index out of range");
		return data_[i];
	}

	[[nodiscard]] T& front() noexcept { return data_[0]; }
	[[nodiscard]] const T& front() const noexcept { return data_[0]; }
	[[nodiscard]] T& back() noexcept { return data_[size_ - 1u]; }
	[[nodiscard]] const T& back() const noexcept { return data_[size_ - 1u]; }

	void clear() noexcept
	{
		destroyRange(data_, size_);
		size_ = 0u;
	}

	void reserve(size_t newCap)
	{
		if (newCap <= cap_) return;
		T* p = allocRaw(newCap);
		try
		{
			moveConstructRange(p, data_, size_);
		}
		catch (...)
		{
			UMemory::alignedFree(p);
			throw;
		}
		if (data_ != nullptr)
		{
			destroyRange(data_, size_);
			UMemory::alignedFree(data_);
		}
		data_ = p;
		cap_ = newCap;
	}

	void resize(size_t newSize)
	{
		if (newSize < size_)
		{
			destroyRange(data_ + newSize, size_ - newSize);
			size_ = newSize;
			return;
		}
		if (newSize > size_)
		{
			if (newSize > cap_) reserve(newSize);
			defaultConstructRange(data_ + size_, newSize - size_);
			size_ = newSize;
		}
	}

	void resize(size_t newSize, const T& val)
	{
		if (newSize < size_)
		{
			destroyRange(data_ + newSize, size_ - newSize);
			size_ = newSize;
			return;
		}
		if (newSize > size_)
		{
			T copyVal = val; // safe if val aliases into *this
			if (newSize > cap_) reserve(newSize);
			fillConstructRange(data_ + size_, newSize - size_, copyVal);
			size_ = newSize;
		}
	}

	void assign(size_t n, const T& val)
	{
		if (n > cap_)
		{
			UVector tmp(n, val);
			swap(tmp);
			return;
		}
		T copyVal = val; // safe if val aliases into *this
		destroyRange(data_, size_);
		size_ = 0u;
		fillConstructRange(data_, n, copyVal);
		size_ = n;
	}

	void assign(const T* first, const T* last)
	{
		UVector tmp(first, last);
		swap(tmp);
	}

	void push_back(const T& val)
	{
		if (size_ == cap_)
		{
			const size_t nextCap = (cap_ == 0u) ? 8u : ((cap_ <= SIZE_MAX / 2u) ? (cap_ * 2u) : (size_ + 1u));
			T copyVal = val; // safe if val aliases into *this
			reserve(nextCap);
			::new (static_cast<void*>(data_ + size_)) T(u_move(copyVal));
			++size_;
			return;
		}
		::new (static_cast<void*>(data_ + size_)) T(val);
		++size_;
	}

	void push_back(T&& val)
	{
		if (size_ == cap_)
		{
			const size_t nextCap = (cap_ == 0u) ? 8u : ((cap_ <= SIZE_MAX / 2u) ? (cap_ * 2u) : (size_ + 1u));
			T movedVal = u_move(val);
			reserve(nextCap);
			::new (static_cast<void*>(data_ + size_)) T(u_move(movedVal));
			++size_;
			return;
		}
		::new (static_cast<void*>(data_ + size_)) T(u_move(val));
		++size_;
	}

	void pop_back() noexcept
	{
		if (size_ > 0u)
		{
			--size_;
			if constexpr (!u_is_trivially_destructible_v<T>) data_[size_].~T();
		}
	}

	[[nodiscard]] bool operator==(const UVector& other) const
	{
		if (size_ != other.size_) return false;
		return UAlgorithm::equal(data_, data_ + size_, other.data_);
	}

	[[nodiscard]] bool operator!=(const UVector& other) const
	{
		return !(*this == other);
	}
};

#undef U_VEC_HD

#endif // UDECIMAL_INCLUDE_UVECTOR_H_
