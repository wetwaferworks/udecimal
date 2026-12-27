// UMatrix.h
// Compact contiguous row-major matrix container for UDecimal<L, R> with
// zero-allocation *Into() math overloads, cache-friendly i-k-j matmul,
// residual-conserving applyDeltaInto(), and optional AVX-512 batch dispatch
// for UDecimal<2, 2>.
//
// Credits:
// David Rittenhouse - Jaydee Wetwork
// ELFIE - Meta Muse Wonder AI
// GIZMO - OpenAI ChatGPT Sol 6.2
// GADGET - OpenAI ChatGPT Astra 6.3
// CORTANA - Grok Bot by SpaceX SI
// HELIUM - Google Gemini

#ifndef UDECIMAL_INCLUDE_UMATRIX_H_
#define UDECIMAL_INCLUDE_UMATRIX_H_

#include "UDecimal.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

template <size_t L, size_t R = L>
class UMatrix
{
public:
	using Scalar = UDecimal<L, R>;
#ifndef __CUDA_ARCH__
	using Exact = UDecimalExact;
#endif

private:
	size_t rows_{0};
	size_t cols_{0};
	std::vector<Scalar> data_{};

	void checkSameShape(const UMatrix& o, const char* op) const
	{
		if (rows_ != o.rows_ || cols_ != o.cols_)
			throw std::invalid_argument(op);
	}

public:
	UMatrix() = default;
	UMatrix(size_t rows, size_t cols)
		: rows_(rows), cols_(cols), data_(rows * cols, Scalar{})
	{
	}
	UMatrix(size_t rows, size_t cols, const Scalar& fillVal)
		: rows_(rows), cols_(cols), data_(rows * cols, fillVal)
	{
	}

	size_t rows() const noexcept { return rows_; }
	size_t cols() const noexcept { return cols_; }
	size_t size() const noexcept { return data_.size(); }
	size_t byteSize() const noexcept { return data_.size() * sizeof(Scalar); }
	bool empty() const noexcept { return data_.empty(); }

	Scalar* data() noexcept { return data_.data(); }
	const Scalar* data() const noexcept { return data_.data(); }

	Scalar& operator()(size_t r, size_t c) noexcept { return data_[r * cols_ + c]; }
	const Scalar& operator()(size_t r, size_t c) const noexcept { return data_[r * cols_ + c]; }

	Scalar& at(size_t r, size_t c)
	{
		if (r >= rows_ || c >= cols_)
			throw std::out_of_range("UMatrix::at: index out of range");
		return data_[r * cols_ + c];
	}
	const Scalar& at(size_t r, size_t c) const
	{
		if (r >= rows_ || c >= cols_)
			throw std::out_of_range("UMatrix::at: index out of range");
		return data_[r * cols_ + c];
	}

	void fill(const Scalar& val) noexcept
	{
		for (size_t i = 0; i < data_.size(); ++i) data_[i] = val;
	}

	void resize(size_t rows, size_t cols)
	{
		rows_ = rows;
		cols_ = cols;
		data_.assign(rows * cols, Scalar{});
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
	UMatrix add(const UMatrix& rhs) const
	{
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
	UMatrix sub(const UMatrix& rhs) const
	{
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
	UMatrix hadamard(const UMatrix& rhs) const
	{
		UMatrix out(rows_, cols_);
		hadamardInto(rhs, out);
		return out;
	}

	void scaleInto(const Scalar& s, UMatrix& out) const
	{
		checkSameShape(out, "UMatrix::scaleInto: out shape mismatch");
#if defined(UDEC_ENABLE_AVX512) && !defined(__CUDA_ARCH__)
		if constexpr (L == 2 && R == 2)
		{
			if (udec_effective_backend() == UDecBackend::Avx512)
			{
				Scalar s16[16];
				for (size_t k = 0; k < 16; ++k) s16[k] = s;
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
		for (size_t i = 0; i < data_.size(); ++i) out.data_[i] = data_[i] * s;
	}
	UMatrix scale(const Scalar& s) const
	{
		UMatrix out(rows_, cols_);
		scaleInto(s, out);
		return out;
	}

	// ---------- Transpose ----------
	void transposeInto(UMatrix& out) const
	{
		if (&out == this)
			throw std::invalid_argument("UMatrix::transposeInto: output aliases input");
		if (out.rows_ != cols_ || out.cols_ != rows_)
			throw std::invalid_argument("UMatrix::transposeInto: out shape mismatch");
		for (size_t r = 0; r < rows_; ++r)
		{
			const size_t rowBase = r * cols_;
			for (size_t c = 0; c < cols_; ++c)
				out.data_[c * rows_ + r] = data_[rowBase + c];
		}
	}
	UMatrix transpose() const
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
				acc += data_[rowBase + c] * x[c];
			y[r] = acc;
		}
	}
	std::vector<Scalar> matVec(const std::vector<Scalar>& x) const
	{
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
	UMatrix matMul(const UMatrix& rhs) const
	{
		UMatrix out(rows_, rhs.cols_);
		matMulInto(rhs, out);
		return out;
	}

#ifndef __CUDA_ARCH__
	// ---------- Residual-conserving exact weight-space delta update ----------
	// Applies exact rational deltas to every element while conserving rounding
	// error inside caller-owned residuals (zero vector reallocation).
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
};

#endif  // UDECIMAL_INCLUDE_UMATRIX_H_
