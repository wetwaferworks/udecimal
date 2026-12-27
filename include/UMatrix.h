// UMatrix.h
// Compact contiguous row-major matrix container for UDecimal<L, R> with
// zero-allocation *Into() math overloads, full operator overloads, cache-friendly
// i-k-j matmul, lossless wide-accumulator dot/matmul (*Wide), single-step RNE
// quantizeInto(), residual-conserving applyDeltaInto(), and opt-in AVX-512 ZMM
// batch dispatch for UDecimal<2, 2>.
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
#endif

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
			{
				const Scalar wrc = data_[rowBase + c];
				if (wrc.isZero()) continue;
				acc += wrc * x[c];
			}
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

	// ---------- Lossless wide-accumulator matrix-vector & matrix-matrix multiply ----------
	void matVecWideInto(const UMatrix& x, WideMatrix& out) const
	{
		if (x.rows_ != cols_ || x.cols_ != 1)
			throw std::invalid_argument("UMatrix::matVecWideInto: x must be (cols x 1)");
		if (out.rows() != rows_ || out.cols() != 1)
			throw std::invalid_argument("UMatrix::matVecWideInto: out must be (rows x 1)");
#if defined(UDEC_ENABLE_AVX512) && !defined(__CUDA_ARCH__)
		if constexpr (L == 2 && R == 2)
		{
			if (udec_effective_backend() == UDecBackend::Avx512)
			{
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
			}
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
	WideMatrix matVecWide(const UMatrix& x) const
	{
		WideMatrix out(rows_, 1);
		matVecWideInto(x, out);
		return out;
	}

	void matMulWideInto(const UMatrix& rhs, WideMatrix& out) const
	{
		if (cols_ != rhs.rows_ || out.rows() != rows_ || out.cols() != rhs.cols_)
			throw std::invalid_argument("UMatrix::matMulWideInto: dimension mismatch");
#if defined(UDEC_ENABLE_AVX512) && !defined(__CUDA_ARCH__)
		if constexpr (L == 2 && R == 2)
		{
			if (udec_effective_backend() == UDecBackend::Avx512)
			{
				alignas(64) int64_t prod16[16]{};
				Scalar b16[16];
				WideScalar* outData = out.data();
				const size_t nCols = rhs.cols_;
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
			}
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
	WideMatrix matMulWide(const UMatrix& rhs) const
	{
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

	// ---------- Operator overloads ----------
	UMatrix operator+(const UMatrix& rhs) const { return add(rhs); }
	UMatrix& operator+=(const UMatrix& rhs) { addInto(rhs, *this); return *this; }

	UMatrix operator-(const UMatrix& rhs) const { return sub(rhs); }
	UMatrix& operator-=(const UMatrix& rhs) { subInto(rhs, *this); return *this; }

	UMatrix operator-() const
	{
		UMatrix out(rows_, cols_);
		for (size_t i = 0; i < data_.size(); ++i) out.data_[i] = -data_[i];
		return out;
	}

	UMatrix operator*(const UMatrix& rhs) const { return matMul(rhs); }
	UMatrix operator*(const Scalar& s) const { return scale(s); }
	UMatrix& operator*=(const Scalar& s) { scaleInto(s, *this); return *this; }
	UMatrix& operator*=(const UMatrix& rhs)
	{
		UMatrix tmp = matMul(rhs);
		*this = std::move(tmp);
		return *this;
	}

	bool operator==(const UMatrix& rhs) const noexcept
	{
		if (rows_ != rhs.rows_ || cols_ != rhs.cols_) return false;
		for (size_t i = 0; i < data_.size(); ++i)
			if (data_[i] != rhs.data_[i]) return false;
		return true;
	}
	bool operator!=(const UMatrix& rhs) const noexcept { return !(*this == rhs); }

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
};

template <size_t L, size_t R>
inline UMatrix<L, R> operator*(const UDecimal<L, R>& s, const UMatrix<L, R>& m)
{
	return m.scale(s);
}

#endif  // UDECIMAL_INCLUDE_UMATRIX_H_
