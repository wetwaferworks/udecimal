// UMatrix.h
// Compact contiguous row-major matrix container for UDecimal<L, R> with
// overflow-checked allocation, strong exception-safe resize, zero-allocation
// *Into() math overloads, full operator overloads, cache-friendly i-k-j matmul,
// tiled 32x32 transpose, lossless wide-accumulator dot/matmul (*Wide),
// single-step RNE quantizeInto(), residual-conserving applyDeltaInto(), and
// runtime-gated AVX-512 batch dispatch for UDecimal<2, 2>.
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

#ifndef UDECIMAL_INCLUDE_UMATRIX_H_
#define UDECIMAL_INCLUDE_UMATRIX_H_

#include "UDecimal.h"

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

template <size_t L, size_t R = L>
class UMatrix
{
public:
	using Scalar = UDecimal<L, R>;
	static constexpr size_t WIDE_L = 2 * L + 2;
	static constexpr size_t WIDE_R = 2 * R;
	using WideScalar = UDecimal<WIDE_L, WIDE_R>;
	using WideMatrix = UMatrix<WIDE_L, WIDE_R>;
#ifndef __CUDA_ARCH__
	using Exact = UDecimalExact;
#endif

private:
	size_t rows_{0};
	size_t cols_{0};
	std::vector<Scalar> data_{};

	static size_t checkedProduct(size_t r, size_t c)
	{
		if (r != 0 && c > std::numeric_limits<size_t>::max() / r)
			throw std::length_error("UMatrix: rows * cols overflows size_t");
		return r * c;
	}

	void checkSameShape(const UMatrix& o, const char* op) const
	{
		if (rows_ != o.rows_ || cols_ != o.cols_)
			throw std::invalid_argument(op);
	}

#ifndef __CUDA_ARCH__
	static void addU128(uint64_t& hi, uint64_t& lo, uint64_t val) noexcept
	{
		const uint64_t nextLo = lo + val;
		if (nextLo < lo) ++hi;
		lo = nextLo;
	}

	static UDecimal<6, 4> u128SignedToWide64(
		uint64_t posHi, uint64_t posLo, uint64_t negHi, uint64_t negLo) noexcept
	{
		bool neg = false;
		uint64_t hi = 0, lo = 0;
		if (posHi > negHi || (posHi == negHi && posLo >= negLo))
		{
			hi = posHi - negHi;
			lo = posLo - negLo;
			if (posLo < negLo) --hi;
		}
		else
		{
			neg = true;
			hi = negHi - posHi;
			lo = negLo - posLo;
			if (negLo < posLo) --hi;
		}
		UDecimal<6, 4> out;
		if (hi == 0 && lo == 0) return out;
		uint8_t limbs[10]{};
		for (int p = 0; p < 10; ++p)
		{
			uint64_t rem = 0;
			uint32_t w[4] = {
				static_cast<uint32_t>(hi >> 32),
				static_cast<uint32_t>(hi & 0xFFFFFFFFULL),
				static_cast<uint32_t>(lo >> 32),
				static_cast<uint32_t>(lo & 0xFFFFFFFFULL)
			};
			for (int k = 0; k < 4; ++k)
			{
				const uint64_t cur = (rem << 32) | static_cast<uint64_t>(w[k]);
				w[k] = static_cast<uint32_t>(cur / 100ULL);
				rem = cur % 100ULL;
			}
			hi = (static_cast<uint64_t>(w[0]) << 32) | static_cast<uint64_t>(w[1]);
			lo = (static_cast<uint64_t>(w[2]) << 32) | static_cast<uint64_t>(w[3]);
			limbs[p] = static_cast<uint8_t>(rem);
		}
		if (hi != 0 || lo != 0)
		{
			for (size_t i = 0; i < 6; ++i) out.setLeftPair(i, 99);
			for (size_t i = 0; i < 4; ++i) out.setRightPair(i, 99);
			out.setSignRaw(neg);
			return out;
		}
		for (size_t i = 0; i < 4; ++i) out.setRightPair(3 - i, limbs[i]);
		for (size_t i = 0; i < 6; ++i) out.setLeftPair(5 - i, limbs[4 + i]);
		out.setSignRaw(neg);
		return out;
	}

	static int64_t udec2ToTick64(const UDecimal<2, 2>& v) noexcept
	{
		const int64_t mag = ((static_cast<int64_t>(v.leftPair(0)) * 100LL
			+ static_cast<int64_t>(v.leftPair(1))) * 100LL
			+ static_cast<int64_t>(v.rightPair(0))) * 100LL
			+ static_cast<int64_t>(v.rightPair(1));
		return v.getSign() ? -mag : mag;
	}
#endif

public:
	UMatrix() = default;
	UMatrix(size_t rows, size_t cols)
		: rows_(rows), cols_(cols), data_(checkedProduct(rows, cols), Scalar{})
	{
	}
	UMatrix(size_t rows, size_t cols, const Scalar& fillVal)
		: rows_(rows), cols_(cols), data_(checkedProduct(rows, cols), fillVal)
	{
	}

	[[nodiscard]] size_t rows() const noexcept { return rows_; }
	[[nodiscard]] size_t cols() const noexcept { return cols_; }
	[[nodiscard]] size_t size() const noexcept { return data_.size(); }
	[[nodiscard]] size_t byteSize() const noexcept { return data_.size() * sizeof(Scalar); }
	[[nodiscard]] bool empty() const noexcept { return data_.empty(); }

	[[nodiscard]] Scalar* data() noexcept { return data_.data(); }
	[[nodiscard]] const Scalar* data() const noexcept { return data_.data(); }

	[[nodiscard]] Scalar& operator()(size_t r, size_t c) noexcept { return data_[r * cols_ + c]; }
	[[nodiscard]] const Scalar& operator()(size_t r, size_t c) const noexcept { return data_[r * cols_ + c]; }

	[[nodiscard]] Scalar& at(size_t r, size_t c)
	{
		if (r >= rows_ || c >= cols_)
			throw std::out_of_range("UMatrix::at: index out of range");
		return data_[r * cols_ + c];
	}
	[[nodiscard]] const Scalar& at(size_t r, size_t c) const
	{
		if (r >= rows_ || c >= cols_)
			throw std::out_of_range("UMatrix::at: index out of range");
		return data_[r * cols_ + c];
	}

	void fill(const Scalar& val) noexcept
	{
		const Scalar sv = val;
		for (size_t i = 0; i < data_.size(); ++i) data_[i] = sv;
	}

	// Strong exception-safe resize: allocates before mutating object state.
	void resize(size_t rows, size_t cols, const Scalar& val = Scalar{})
	{
		std::vector<Scalar> tmp(checkedProduct(rows, cols), val);
		rows_ = rows;
		cols_ = cols;
		data_.swap(tmp);
	}

	// ---------- Elementwise ops (zero allocation when output is pre-sized) ----------
	void addInto(const UMatrix& rhs, UMatrix& out) const
	{
		checkSameShape(rhs, "UMatrix::addInto: rhs shape mismatch");
		checkSameShape(out, "UMatrix::addInto: out shape mismatch");
#if defined(UDEC_ENABLE_AVX512) && !defined(__CUDA_ARCH__)
		if constexpr (L == 2 && R == 2)
		{
			udec2_add_batch(data_.data(), rhs.data_.data(), out.data_.data(), data_.size());
			return;
		}
#endif
		for (size_t i = 0; i < data_.size(); ++i) out.data_[i] = data_[i] + rhs.data_[i];
	}
	[[nodiscard]] UMatrix add(const UMatrix& rhs) const
	{
		checkSameShape(rhs, "UMatrix::add: shape mismatch");
		UMatrix out(rows_, cols_);
		addInto(rhs, out);
		return out;
	}

	void subInto(const UMatrix& rhs, UMatrix& out) const
	{
		checkSameShape(rhs, "UMatrix::subInto: rhs shape mismatch");
		checkSameShape(out, "UMatrix::subInto: out shape mismatch");
#if defined(UDEC_ENABLE_AVX512) && !defined(__CUDA_ARCH__)
		if constexpr (L == 2 && R == 2)
		{
			udec2_sub_batch(data_.data(), rhs.data_.data(), out.data_.data(), data_.size());
			return;
		}
#endif
		for (size_t i = 0; i < data_.size(); ++i) out.data_[i] = data_[i] - rhs.data_[i];
	}
	[[nodiscard]] UMatrix sub(const UMatrix& rhs) const
	{
		checkSameShape(rhs, "UMatrix::sub: shape mismatch");
		UMatrix out(rows_, cols_);
		subInto(rhs, out);
		return out;
	}

	void hadamardInto(const UMatrix& rhs, UMatrix& out) const
	{
		checkSameShape(rhs, "UMatrix::hadamardInto: rhs shape mismatch");
		checkSameShape(out, "UMatrix::hadamardInto: out shape mismatch");
#if defined(UDEC_ENABLE_AVX512) && !defined(__CUDA_ARCH__)
		if constexpr (L == 2 && R == 2)
		{
			udec2_mul_batch(data_.data(), rhs.data_.data(), out.data_.data(), data_.size());
			return;
		}
#endif
		for (size_t i = 0; i < data_.size(); ++i) out.data_[i] = data_[i] * rhs.data_[i];
	}
	[[nodiscard]] UMatrix hadamard(const UMatrix& rhs) const
	{
		checkSameShape(rhs, "UMatrix::hadamard: shape mismatch");
		UMatrix out(rows_, cols_);
		hadamardInto(rhs, out);
		return out;
	}

	void scaleInto(const Scalar& s, UMatrix& out) const
	{
		checkSameShape(out, "UMatrix::scaleInto: out shape mismatch");
		const Scalar sv = s;  // Guard self-aliasing (e.g., m.scaleInto(m(0,0), m)).
#if defined(UDEC_ENABLE_AVX512) && !defined(__CUDA_ARCH__)
		if constexpr (L == 2 && R == 2)
		{
			if (udec_effective_backend() == UDecBackend::Avx512)
			{
				Scalar s16[16];
				for (size_t k = 0; k < 16; ++k) s16[k] = sv;
				const size_t n = data_.size();
				size_t i = 0;
				while (i < n)
				{
					const size_t chunk = (n - i >= 16) ? 16 : (n - i);
					udec2_mul_batch(data_.data() + i, s16, out.data_.data() + i, chunk);
					i += chunk;
				}
				return;
			}
		}
#endif
		for (size_t i = 0; i < data_.size(); ++i) out.data_[i] = data_[i] * sv;
	}
	[[nodiscard]] UMatrix scale(const Scalar& s) const
	{
		UMatrix out(rows_, cols_);
		scaleInto(s, out);
		return out;
	}

	// ---------- Cache-friendly 32x32 tiled transpose ----------
	void transposeInto(UMatrix& out) const
	{
		if (&out == this)
			throw std::invalid_argument("UMatrix::transposeInto: output aliases input");
		if (out.rows_ != cols_ || out.cols_ != rows_)
			throw std::invalid_argument("UMatrix::transposeInto: out shape mismatch");
		constexpr size_t kTile = 32;
		for (size_t r0 = 0; r0 < rows_; r0 += kTile)
		{
			const size_t rEnd = (r0 + kTile < rows_) ? (r0 + kTile) : rows_;
			for (size_t c0 = 0; c0 < cols_; c0 += kTile)
			{
				const size_t cEnd = (c0 + kTile < cols_) ? (c0 + kTile) : cols_;
				for (size_t r = r0; r < rEnd; ++r)
				{
					const size_t rowBase = r * cols_;
					for (size_t c = c0; c < cEnd; ++c)
						out.data_[c * rows_ + r] = data_[rowBase + c];
				}
			}
		}
	}
	[[nodiscard]] UMatrix transpose() const
	{
		UMatrix out(cols_, rows_);
		transposeInto(out);
		return out;
	}

	// ---------- Matrix-vector multiply: y = A * x ----------
	void matVecInto(const std::vector<Scalar>& x, std::vector<Scalar>& y) const
	{
		if (&y == &x)
			throw std::invalid_argument("UMatrix::matVecInto: output aliases input");
		if (x.size() != cols_ || y.size() != rows_)
			throw std::invalid_argument("UMatrix::matVecInto: dimension mismatch");
		for (size_t r = 0; r < rows_; ++r)
		{
			const size_t rowBase = r * cols_;
			Scalar acc{};
			for (size_t c = 0; c < cols_; ++c)
			{
				const Scalar wrc = data_[rowBase + c];
				if (wrc.isZero()) continue;
				acc += wrc * x[c];
			}
			y[r] = acc;
		}
	}
	[[nodiscard]] std::vector<Scalar> matVec(const std::vector<Scalar>& x) const
	{
		if (x.size() != cols_)
			throw std::invalid_argument("UMatrix::matVec: dimension mismatch");
		std::vector<Scalar> y(rows_, Scalar{});
		matVecInto(x, y);
		return y;
	}

	// ---------- Cache-friendly i-k-j matrix multiply: out = A * rhs ----------
	void matMulInto(const UMatrix& rhs, UMatrix& out) const
	{
		if (&out == this || &out == &rhs)
			throw std::invalid_argument("UMatrix::matMulInto: output aliases input");
		if (cols_ != rhs.rows_ || out.rows_ != rows_ || out.cols_ != rhs.cols_)
			throw std::invalid_argument("UMatrix::matMulInto: dimension mismatch");
		out.fill(Scalar{});
		for (size_t i = 0; i < rows_; ++i)
		{
			const size_t aBase = i * cols_;
			const size_t cBase = i * rhs.cols_;
			for (size_t k = 0; k < cols_; ++k)
			{
				const Scalar aik = data_[aBase + k];
				if (aik.isZero()) continue;
				const size_t bBase = k * rhs.cols_;
				for (size_t j = 0; j < rhs.cols_; ++j)
					out.data_[cBase + j] += aik * rhs.data_[bBase + j];
			}
		}
	}
	[[nodiscard]] UMatrix matMul(const UMatrix& rhs) const
	{
		if (cols_ != rhs.rows_)
			throw std::invalid_argument("UMatrix::matMul: dimension mismatch");
		UMatrix out(rows_, rhs.cols_);
		matMulInto(rhs, out);
		return out;
	}

	// ---------- Lossless wide-accumulator matrix-vector & matrix-matrix multiply ----------
	// For L == 2 && R == 2, BOTH Scalar and AVX-512 paths accumulate split positive and
	// negative exact 128-bit tick sums (identical even for K > 10,000 cancelling terms!).
	void matVecWideInto(const UMatrix& x, WideMatrix& out) const
	{
		if (x.rows_ != cols_ || x.cols_ != 1)
			throw std::invalid_argument("UMatrix::matVecWideInto: x must be (cols x 1)");
		if (out.rows() != rows_ || out.cols() != 1)
			throw std::invalid_argument("UMatrix::matVecWideInto: out must be (rows x 1)");
#if !defined(__CUDA_ARCH__)
		if constexpr (L == 2 && R == 2)
		{
			const bool useAvx =
#if defined(UDEC_ENABLE_AVX512)
				(udec_effective_backend() == UDecBackend::Avx512);
#else
				false;
#endif
			if (useAvx)
			{
#if defined(UDEC_ENABLE_AVX512)
				alignas(64) int64_t prod16[16]{};
				for (size_t r = 0; r < rows_; ++r)
				{
					const size_t rowBase = r * cols_;
					uint64_t posHi = 0, posLo = 0, negHi = 0, negLo = 0;
					size_t c = 0;
					while (c < cols_)
					{
						const size_t chunk = (cols_ - c >= 16) ? 16 : (cols_ - c);
						udec2_mul_ticks64_chunk16(
							data_.data() + rowBase + c, x.data_.data() + c, prod16, chunk);
						for (size_t k = 0; k < chunk; ++k)
						{
							const int64_t pk = prod16[k];
							if (pk > 0) addU128(posHi, posLo, static_cast<uint64_t>(pk));
							else if (pk < 0) addU128(negHi, negLo, 0ULL - static_cast<uint64_t>(pk));
						}
						c += chunk;
					}
					out(r, 0) = u128SignedToWide64(posHi, posLo, negHi, negLo);
				}
				return;
#endif
			}
			for (size_t r = 0; r < rows_; ++r)
			{
				const size_t rowBase = r * cols_;
				uint64_t posHi = 0, posLo = 0, negHi = 0, negLo = 0;
				for (size_t c = 0; c < cols_; ++c)
				{
					const int64_t pk = udec2ToTick64(data_[rowBase + c]) * udec2ToTick64(x.data_[c]);
					if (pk > 0) addU128(posHi, posLo, static_cast<uint64_t>(pk));
					else if (pk < 0) addU128(negHi, negLo, 0ULL - static_cast<uint64_t>(pk));
				}
				out(r, 0) = u128SignedToWide64(posHi, posLo, negHi, negLo);
			}
			return;
		}
#endif
		for (size_t r = 0; r < rows_; ++r)
		{
			const size_t rowBase = r * cols_;
			WideScalar acc{};
			for (size_t c = 0; c < cols_; ++c)
			{
				const Scalar wrc = data_[rowBase + c];
				if (wrc.isZero()) continue;
				const Scalar xc = x.data_[c];
				if (xc.isZero()) continue;
				acc += wrc.mulWide(xc).template widen<WIDE_L, WIDE_R>();
			}
			out(r, 0) = acc;
		}
	}
	[[nodiscard]] WideMatrix matVecWide(const UMatrix& x) const
	{
		if (x.rows_ != cols_ || x.cols_ != 1)
			throw std::invalid_argument("UMatrix::matVecWide: x must be (cols x 1)");
		WideMatrix out(rows_, 1);
		matVecWideInto(x, out);
		return out;
	}

	void matMulWideInto(const UMatrix& rhs, WideMatrix& out) const
	{
		if (cols_ != rhs.rows_ || out.rows() != rows_ || out.cols() != rhs.cols_)
			throw std::invalid_argument("UMatrix::matMulWideInto: dimension mismatch");
#if !defined(__CUDA_ARCH__)
		if constexpr (L == 2 && R == 2)
		{
			const bool useAvx =
#if defined(UDEC_ENABLE_AVX512)
				(udec_effective_backend() == UDecBackend::Avx512);
#else
				false;
#endif
			WideScalar* outData = out.data();
			const size_t nCols = rhs.cols_;
			if (useAvx)
			{
#if defined(UDEC_ENABLE_AVX512)
				alignas(64) int64_t prod16[16]{};
				Scalar b16[16];
				for (size_t i = 0; i < rows_; ++i)
				{
					const size_t aBase = i * cols_;
					const size_t cBase = i * nCols;
					for (size_t j = 0; j < nCols; ++j)
					{
						uint64_t posHi = 0, posLo = 0, negHi = 0, negLo = 0;
						size_t k = 0;
						while (k < cols_)
						{
							const size_t chunk = (cols_ - k >= 16) ? 16 : (cols_ - k);
							for (size_t t = 0; t < chunk; ++t)
								b16[t] = rhs.data_[(k + t) * nCols + j];
							udec2_mul_ticks64_chunk16(data_.data() + aBase + k, b16, prod16, chunk);
							for (size_t t = 0; t < chunk; ++t)
							{
								const int64_t pk = prod16[t];
								if (pk > 0) addU128(posHi, posLo, static_cast<uint64_t>(pk));
								else if (pk < 0) addU128(negHi, negLo, 0ULL - static_cast<uint64_t>(pk));
							}
							k += chunk;
						}
						outData[cBase + j] = u128SignedToWide64(posHi, posLo, negHi, negLo);
					}
				}
				return;
#endif
			}
			for (size_t i = 0; i < rows_; ++i)
			{
				const size_t aBase = i * cols_;
				const size_t cBase = i * nCols;
				for (size_t j = 0; j < nCols; ++j)
				{
					uint64_t posHi = 0, posLo = 0, negHi = 0, negLo = 0;
					for (size_t k = 0; k < cols_; ++k)
					{
						const int64_t pk = udec2ToTick64(data_[aBase + k]) * udec2ToTick64(rhs.data_[k * nCols + j]);
						if (pk > 0) addU128(posHi, posLo, static_cast<uint64_t>(pk));
						else if (pk < 0) addU128(negHi, negLo, 0ULL - static_cast<uint64_t>(pk));
					}
					outData[cBase + j] = u128SignedToWide64(posHi, posLo, negHi, negLo);
				}
			}
			return;
		}
#endif
		out.fill(WideScalar{});
		WideScalar* outData = out.data();
		for (size_t i = 0; i < rows_; ++i)
		{
			const size_t aBase = i * cols_;
			const size_t cBase = i * rhs.cols_;
			for (size_t k = 0; k < cols_; ++k)
			{
				const Scalar aik = data_[aBase + k];
				if (aik.isZero()) continue;
				const size_t bBase = k * rhs.cols_;
				for (size_t j = 0; j < rhs.cols_; ++j)
				{
					const Scalar bkj = rhs.data_[bBase + j];
					if (bkj.isZero()) continue;
					outData[cBase + j] += aik.mulWide(bkj).template widen<WIDE_L, WIDE_R>();
				}
			}
		}
	}
	[[nodiscard]] WideMatrix matMulWide(const UMatrix& rhs) const
	{
		if (cols_ != rhs.rows_)
			throw std::invalid_argument("UMatrix::matMulWide: dimension mismatch");
		WideMatrix out(rows_, rhs.cols_);
		matMulWideInto(rhs, out);
		return out;
	}

	// Single-step exact RNE quantization to UMatrix<L2, R2> (zero heap allocations).
	template <size_t L2, size_t R2>
	void quantizeInto(UMatrix<L2, R2>& out) const
	{
		if (rows_ != out.rows() || cols_ != out.cols())
			throw std::invalid_argument("UMatrix::quantizeInto: shape mismatch");
		using Dst = UDecimal<L2, R2>;
		for (size_t idx = 0; idx < data_.size(); ++idx)
		{
			const Scalar& v = data_[idx];
			Dst dst{};
			if constexpr (L2 >= L && R2 >= R)
			{
				dst = v.template widen<L2, R2>();
			}
			else
			{
				bool ovf = false;
				const size_t copyL = (L < L2) ? L : L2;
				for (size_t k = 0; k < copyL; ++k)
					dst.setLeftPair(L2 - 1 - k, v.leftPair(L - 1 - k));
				if constexpr (L > L2)
				{
					for (size_t k = 0; k < L - L2; ++k)
						if (v.leftPair(k) != 0) ovf = true;
				}
				const size_t copyR = (R < R2) ? R : R2;
				for (size_t k = 0; k < copyR; ++k)
					dst.setRightPair(k, v.rightPair(k));
				bool up = false;
				if constexpr (R > R2)
				{
					const uint8_t guard = v.rightPair(R2);
					if (guard > 50u) up = true;
					else if (guard == 50u)
					{
						bool sticky = false;
						for (size_t k = R2 + 1; k < R; ++k)
							if (v.rightPair(k) != 0) { sticky = true; break; }
						const uint8_t lsb = (R2 > 0) ? dst.rightPair(R2 - 1) : dst.leftPair(L2 - 1);
						if (sticky || (lsb % 2u != 0u)) up = true;
					}
				}
				if (up && !ovf)
				{
					uint8_t carry = 1;
					for (size_t k = R2; k-- > 0 && carry != 0;)
					{
						uint8_t s = static_cast<uint8_t>(dst.rightPair(k) + carry);
						if (s >= 100u) { dst.setRightPair(k, 0); carry = 1; }
						else { dst.setRightPair(k, s); carry = 0; }
					}
					for (size_t k = L2; k-- > 0 && carry != 0;)
					{
						uint8_t s = static_cast<uint8_t>(dst.leftPair(k) + carry);
						if (s >= 100u) { dst.setLeftPair(k, 0); carry = 1; }
						else { dst.setLeftPair(k, s); carry = 0; }
					}
					if (carry != 0) ovf = true;
				}
				if (ovf)
				{
					for (size_t k = 0; k < L2; ++k) dst.setLeftPair(k, 99);
					for (size_t k = 0; k < R2; ++k) dst.setRightPair(k, 99);
				}
				dst.setSignRaw(v.getSign());
			}
			out.data()[idx] = dst;
		}
	}

	// ---------- Operator overloads (including hidden-friend left scalar multiply) ----------
	[[nodiscard]] UMatrix operator+(const UMatrix& rhs) const { return add(rhs); }
	UMatrix& operator+=(const UMatrix& rhs) { addInto(rhs, *this); return *this; }

	[[nodiscard]] UMatrix operator-(const UMatrix& rhs) const { return sub(rhs); }
	UMatrix& operator-=(const UMatrix& rhs) { subInto(rhs, *this); return *this; }

	[[nodiscard]] UMatrix operator-() const
	{
		UMatrix out(rows_, cols_);
		for (size_t i = 0; i < data_.size(); ++i) out.data_[i] = -data_[i];
		return out;
	}

	[[nodiscard]] UMatrix operator*(const UMatrix& rhs) const { return matMul(rhs); }
	[[nodiscard]] UMatrix operator*(const Scalar& s) const { return scale(s); }
	[[nodiscard]] friend UMatrix operator*(const Scalar& s, const UMatrix& m) { return m.scale(s); }

	UMatrix& operator*=(const Scalar& s)
	{
		const Scalar sv = s;
		scaleInto(sv, *this);
		return *this;
	}
	UMatrix& operator*=(const UMatrix& rhs)
	{
		UMatrix tmp = matMul(rhs);
		*this = std::move(tmp);
		return *this;
	}

	[[nodiscard]] bool operator==(const UMatrix& rhs) const noexcept
	{
		if (rows_ != rhs.rows_ || cols_ != rhs.cols_) return false;
		for (size_t i = 0; i < data_.size(); ++i)
			if (data_[i] != rhs.data_[i]) return false;
		return true;
	}
	[[nodiscard]] bool operator!=(const UMatrix& rhs) const noexcept { return !(*this == rhs); }

#ifndef __CUDA_ARCH__
	// ---------- Residual-conserving exact weight-space delta update ----------
	void applyDeltaInto(const std::vector<Exact>& deltas,
						std::vector<Exact>& residuals,
						std::vector<UDecimalQuantizationStatus>* statuses = nullptr)
	{
		if (deltas.size() != data_.size() || residuals.size() != data_.size())
			throw std::invalid_argument("UMatrix::applyDeltaInto: buffer size mismatch");
		if (statuses != nullptr && statuses->size() != data_.size())
			throw std::invalid_argument("UMatrix::applyDeltaInto: status size mismatch");
		for (size_t i = 0; i < data_.size(); ++i)
		{
			UDecimalQuantizationStatus st = data_[i].applyExactUpdate(deltas[i], residuals[i]);
			if (statuses != nullptr) (*statuses)[i] = st;
		}
	}
#endif  // __CUDA_ARCH__

#ifndef __CUDA_ARCH__
	// ---------- Versioned C FILE* binary checkpoint I/O with 64-bit FNV-1a checksum ----------
	static constexpr uint64_t fnv1a64(const uint8_t* bytes, size_t len) noexcept
	{
		uint64_t h = 14695981039346656037ULL;
		for (size_t i = 0; i < len; ++i)
		{
			h ^= static_cast<uint64_t>(bytes[i]);
			h *= 1099511628211ULL;
		}
		return h;
	}

	[[nodiscard]] bool saveBinary(const char* path) const noexcept
	{
		if (path == nullptr) return false;
		FILE* fp = std::fopen(path, "wb");
		if (fp == nullptr) return false;
		const uint8_t magic[4] = { 'U', 'M', 'A', 'T' };
		const uint32_t version = 1u;
		const uint64_t hdrL = static_cast<uint64_t>(L);
		const uint64_t hdrR = static_cast<uint64_t>(R);
		const uint64_t hdrRows = static_cast<uint64_t>(rows_);
		const uint64_t hdrCols = static_cast<uint64_t>(cols_);
		const size_t payloadBytes = data_.size() * sizeof(Scalar);
		const uint8_t* raw = data_.empty() ? nullptr : reinterpret_cast<const uint8_t*>(data_.data());
		const uint64_t checksum = (payloadBytes > 0 && raw != nullptr) ? fnv1a64(raw, payloadBytes) : 14695981039346656037ULL;
		bool ok =
			(std::fwrite(magic, 1, 4, fp) == 4) &&
			(std::fwrite(&version, sizeof(version), 1, fp) == 1) &&
			(std::fwrite(&hdrL, sizeof(hdrL), 1, fp) == 1) &&
			(std::fwrite(&hdrR, sizeof(hdrR), 1, fp) == 1) &&
			(std::fwrite(&hdrRows, sizeof(hdrRows), 1, fp) == 1) &&
			(std::fwrite(&hdrCols, sizeof(hdrCols), 1, fp) == 1) &&
			(std::fwrite(&checksum, sizeof(checksum), 1, fp) == 1) &&
			(payloadBytes == 0 || std::fwrite(raw, 1, payloadBytes, fp) == payloadBytes);
		if (std::fclose(fp) != 0) ok = false;
		return ok;
	}

	[[nodiscard]] bool loadBinary(const char* path)
	{
		if (path == nullptr) return false;
		FILE* fp = std::fopen(path, "rb");
		if (fp == nullptr) return false;
		uint8_t magic[4]{};
		uint32_t version = 0u;
		uint64_t hdrL = 0, hdrR = 0, hdrRows = 0, hdrCols = 0, expectedSum = 0;
		const bool hdrOk =
			(std::fread(magic, 1, 4, fp) == 4) &&
			(magic[0] == 'U' && magic[1] == 'M' && magic[2] == 'A' && magic[3] == 'T') &&
			(std::fread(&version, sizeof(version), 1, fp) == 1) && (version == 1u) &&
			(std::fread(&hdrL, sizeof(hdrL), 1, fp) == 1) && (hdrL == static_cast<uint64_t>(L)) &&
			(std::fread(&hdrR, sizeof(hdrR), 1, fp) == 1) && (hdrR == static_cast<uint64_t>(R)) &&
			(std::fread(&hdrRows, sizeof(hdrRows), 1, fp) == 1) &&
			(std::fread(&hdrCols, sizeof(hdrCols), 1, fp) == 1) &&
			(std::fread(&expectedSum, sizeof(expectedSum), 1, fp) == 1);
		if (!hdrOk) { std::fclose(fp); return false; }
		if (hdrRows > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
			hdrCols > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
		{
			std::fclose(fp);
			return false;
		}
		const size_t newRows = static_cast<size_t>(hdrRows);
		const size_t newCols = static_cast<size_t>(hdrCols);
		size_t count = 0;
		try { count = checkedProduct(newRows, newCols); }
		catch (const std::length_error&) { std::fclose(fp); return false; }
		if (sizeof(Scalar) > 0 && count > std::numeric_limits<size_t>::max() / sizeof(Scalar))
		{
			std::fclose(fp);
			return false;
		}
		const size_t payloadBytes = count * sizeof(Scalar);
		std::vector<Scalar> next(count);
		uint8_t* raw = next.empty() ? nullptr : reinterpret_cast<uint8_t*>(next.data());
		if (payloadBytes > 0 && std::fread(raw, 1, payloadBytes, fp) != payloadBytes)
		{
			std::fclose(fp);
			return false;
		}
		uint8_t extra = 0;
		const bool exactEof = (std::fread(&extra, 1, 1, fp) == 0) && (std::feof(fp) != 0);
		std::fclose(fp);
		if (!exactEof) return false;
		const uint64_t actualSum = (payloadBytes > 0 && raw != nullptr) ? fnv1a64(raw, payloadBytes) : 14695981039346656037ULL;
		if (actualSum != expectedSum) return false;
		rows_ = newRows;
		cols_ = newCols;
		data_.swap(next);
		return true;
	}
#endif  // __CUDA_ARCH__
};

#endif  // UDECIMAL_INCLUDE_UMATRIX_H_
