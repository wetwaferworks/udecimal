// udecimal_captcha_demo.cpp
// Standalone, zero-dependency procedural noisy CAPTCHA learner using UDecimal<4, 8>
// and UMatrix<4, 8> weights (sizeof == 13 bytes, 8 integer digits, 16 decimal places).
//
// Generates 1,024 random noisy 4-8 character alphanumeric CAPTCHAs (896 train /
// 128 held-out test, 37 classes = '0'..'9', 'A'..'Z', <BLANK>), trains a shared-weight
// per-slot UMatrix<4, 8> classifier with zero loop-internal heap allocations, and
// prints per-epoch metrics plus ASCII previews of held-out test predictions.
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

#include "UMatrix.h"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using Dec = UDecimal<4, 8>;
using Mat = UMatrix<4, 8>;

static_assert(sizeof(Dec) == 13, "UDecimal<4, 8> must be 13 bytes");

constexpr size_t kSlotW = 8;
constexpr size_t kSlotH = 10;
constexpr size_t kInputSize = kSlotW * kSlotH;  // 80 pixels per slot
constexpr size_t kMaxLen = 8;
constexpr size_t kMinLen = 4;
constexpr size_t kBlankClass = 36;
constexpr size_t kNumClasses = 37;  // '0'..'9' (0..9), 'A'..'Z' (10..35), <BLANK> (36)
constexpr size_t kCanvasW = kMaxLen * kSlotW;  // 64 pixels
constexpr size_t kNumTrain = 896;
constexpr size_t kNumTest = 128;
constexpr size_t kNumTotal = kNumTrain + kNumTest;  // 1024 CAPTCHAs

// Compact 5x7 bitmap font for '0'..'9' and 'A'..'Z' (each byte holds 5 bits: bit4=left..bit0=right).
constexpr uint8_t kGlyphs[36][7] = {
	{0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E},  // 0
	{0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E},  // 1
	{0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F},  // 2
	{0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E},  // 3
	{0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02},  // 4
	{0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E},  // 5
	{0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E},  // 6
	{0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08},  // 7
	{0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E},  // 8
	{0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C},  // 9
	{0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11},  // A
	{0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E},  // B
	{0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E},  // C
	{0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C},  // D
	{0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F},  // E
	{0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10},  // F
	{0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F},  // G
	{0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11},  // H
	{0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E},  // I
	{0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C},  // J
	{0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11},  // K
	{0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F},  // L
	{0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11},  // M
	{0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11},  // N
	{0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E},  // O
	{0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10},  // P
	{0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D},  // Q
	{0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11},  // R
	{0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E},  // S
	{0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04},  // T
	{0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E},  // U
	{0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04},  // V
	{0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11},  // W
	{0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11},  // X
	{0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04},  // Y
	{0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F},  // Z
};

char classToChar(size_t cls) noexcept
{
	if (cls < 10) return static_cast<char>('0' + cls);
	if (cls < 36) return static_cast<char>('A' + (cls - 10));
	return ' ';
}

struct XorShift64
{
	uint64_t state;
	uint64_t next() noexcept
	{
		state ^= state << 13;
		state ^= state >> 7;
		state ^= state << 17;
		return state;
	}
};

// Fast exact conversion from signed integer hundredths (1e-2) -> Dec (no string parsing).
Dec fromCenti(int32_t c) noexcept
{
	Dec out;
	const bool neg = (c < 0);
	uint32_t m = neg ? (0u - static_cast<uint32_t>(c)) : static_cast<uint32_t>(c);
	out.setRightPair(0, static_cast<uint8_t>(m % 100u));
	m /= 100u;
	size_t li = 4;
	while (m > 0u && li > 0)
	{
		--li;
		out.setLeftPair(li, static_cast<uint8_t>(m % 100u));
		m /= 100u;
	}
	out.setSignRaw(neg);
	return out;
}

// Fast exact conversion from signed integer millionths (1e-6) -> Dec (no string parsing).
Dec fromMicro(int64_t u) noexcept
{
	Dec out;
	const bool neg = (u < 0);
	uint64_t m = neg ? (0ULL - static_cast<uint64_t>(u)) : static_cast<uint64_t>(u);
	// 1e-6 fills rightPair(2), rightPair(1), rightPair(0), then left limbs.
	for (size_t i = 3; i-- > 0;)
	{
		out.setRightPair(i, static_cast<uint8_t>(m % 100ULL));
		m /= 100ULL;
	}
	for (size_t i = 4; i-- > 0 && m > 0ULL;)
	{
		out.setLeftPair(i, static_cast<uint8_t>(m % 100ULL));
		m /= 100ULL;
	}
	out.setSignRaw(neg);
	return out;
}

// Convert Dec -> double solely for log/exp softmax evaluation & metric printing.
double decToDouble(const Dec& v) noexcept
{
	double mag = 0.0;
	for (size_t i = 0; i < 4; ++i) mag = mag * 100.0 + static_cast<double>(v.leftPair(i));
	double frac = 0.0;
	double scale = 0.01;
	for (size_t i = 0; i < 8; ++i)
	{
		frac += static_cast<double>(v.rightPair(i)) * scale;
		scale *= 0.01;
	}
	const double r = mag + frac;
	return v.getSign() ? -r : r;
}

// Exact compact representation of a CAPTCHA sample (pixels stored as quantized centis).
struct CaptchaSample
{
	size_t length{0};
	uint8_t labels[kMaxLen]{};
	uint8_t pixels[kMaxLen * kInputSize]{};  // 0..100 grayscale intensity
};

void generateDataset(std::vector<CaptchaSample>& samples, uint64_t seed)
{
	XorShift64 rng{seed};
	samples.resize(kNumTotal);
	for (size_t idx = 0; idx < kNumTotal; ++idx)
	{
		CaptchaSample& s = samples[idx];
		s.length = kMinLen + static_cast<size_t>(rng.next() % (kMaxLen - kMinLen + 1));
		for (size_t i = 0; i < kMaxLen * kInputSize; ++i) s.pixels[i] = 0;

		for (size_t slot = 0; slot < kMaxLen; ++slot)
		{
			const size_t base = slot * kInputSize;
			if (slot < s.length)
			{
				const uint8_t cls = static_cast<uint8_t>(rng.next() % 36ULL);
				s.labels[slot] = cls;
				// Per-character jitter within 8x10 slot (5x7 glyph -> dx in [0..2], dy in [0..2]).
				const size_t dx = static_cast<size_t>(rng.next() % 3ULL);
				const size_t dy = static_cast<size_t>(rng.next() % 3ULL);
				const uint8_t ink = static_cast<uint8_t>(75 + (rng.next() % 26ULL));  // 0.75..1.00
				for (size_t gy = 0; gy < 7; ++gy)
				{
					const uint8_t rowBits = kGlyphs[cls][gy];
					for (size_t gx = 0; gx < 5; ++gx)
					{
						if ((rowBits & static_cast<uint8_t>(1u << (4u - gx))) != 0)
						{
							const uint8_t jitter = static_cast<uint8_t>(rng.next() % 11ULL);
							const uint8_t val = (ink > jitter) ? static_cast<uint8_t>(ink - jitter) : 65;
							s.pixels[base + (dy + gy) * kSlotW + (dx + gx)] = val;
						}
					}
				}
			}
			else
			{
				s.labels[slot] = static_cast<uint8_t>(kBlankClass);
			}
			// Light background speckle noise across every slot (incl. BLANK).
			for (size_t p = 0; p < kInputSize; ++p)
			{
				if (s.pixels[base + p] == 0 && (rng.next() % 100ULL) < 4ULL)
					s.pixels[base + p] = static_cast<uint8_t>(6 + (rng.next() % 18ULL));
			}
		}
	}
}

void loadSlotInput(const CaptchaSample& s, size_t slot, std::vector<Dec>& xBuf) noexcept
{
	const size_t base = slot * kInputSize;
	for (size_t p = 0; p < kInputSize; ++p)
		xBuf[p] = fromCenti(static_cast<int32_t>(s.pixels[base + p]));
}

void printAsciiCaptcha(const CaptchaSample& s)
{
	static constexpr char kRamp[] = " .:-=+*#%@";
	for (size_t y = 0; y < kSlotH; ++y)
	{
		std::printf("    |");
		for (size_t slot = 0; slot < kMaxLen; ++slot)
		{
			const size_t base = slot * kInputSize + y * kSlotW;
			for (size_t x = 0; x < kSlotW; ++x)
			{
				const uint8_t px = s.pixels[base + x];
				size_t bi = static_cast<size_t>(px) * 9u / 100u;
				if (bi > 9u) bi = 9u;
				std::putchar(kRamp[bi]);
			}
		}
		std::printf("|\n");
	}
}

std::string labelString(const CaptchaSample& s)
{
	std::string out;
	out.reserve(kMaxLen);
	for (size_t i = 0; i < kMaxLen; ++i)
	{
		if (s.labels[i] == kBlankClass) break;
		out.push_back(classToChar(s.labels[i]));
	}
	return out;
}

std::string predString(const uint8_t preds[kMaxLen])
{
	std::string out;
	out.reserve(kMaxLen);
	for (size_t i = 0; i < kMaxLen; ++i)
	{
		if (preds[i] == kBlankClass)
		{
			bool more = false;
			for (size_t j = i + 1; j < kMaxLen; ++j)
				if (preds[j] != kBlankClass) { more = true; break; }
			if (!more) break;
			out.push_back('_');
			continue;
		}
		out.push_back(classToChar(preds[i]));
	}
	return out;
}

}  // namespace

int main()
{
	const auto tStart = std::chrono::steady_clock::now();
	std::printf("=================================================================\n");
	std::printf("  UDecimal<4, 8> / UMatrix<4, 8> Noisy CAPTCHA Learner Demo\n");
	std::printf("=================================================================\n");

	// Quick UMatrix<4, 8> operator smoke check (+, -, *, s*m, ==).
	{
		Mat a(2, 2), b(2, 2);
		a(0, 0) = fromCenti(125); a(0, 1) = fromCenti(-250);
		a(1, 0) = fromCenti(300); a(1, 1) = fromCenti(50);
		b(0, 0) = fromCenti(200); b(0, 1) = fromCenti(400);
		b(1, 0) = fromCenti(-100); b(1, 1) = fromCenti(300);
		Mat sum = a + b;
		Mat diff = sum - b;
		Mat prod = a * b;
		Mat scaled = fromCenti(200) * a;
		const bool opOk = (diff == a) && (prod(0, 0) == fromCenti(500))
			&& (prod(1, 1) == fromCenti(1350)) && (scaled(0, 1) == fromCenti(-500));
		std::printf("  [%s] UMatrix<4,8> operators (+, -, *, s*m, ==) verified\n",
			opOk ? "PASS" : "FAIL");
		if (!opOk) return 1;
	}

	// 1. Procedural dataset: 1,024 noisy 4-8 char CAPTCHAs (896 train / 128 held-out test).
	std::vector<CaptchaSample> dataset;
	generateDataset(dataset, 0xC497C401D3C1A1ULL);

	// 2. Shared-weight per-slot UMatrix<4, 8> linear softmax classifier (37 x 80 + 37 bias).
	Mat W(kNumClasses, kInputSize);  // 37 x 80 = 2,960 UDecimal<4,8> weights (38,480 B)
	std::vector<Dec> b(kNumClasses, Dec{});
	const size_t totalParams = W.size() + b.size();
	const size_t totalBytes = W.byteSize() + b.size() * sizeof(Dec);

	// Small deterministic initialization in UDecimal<4, 8>.
	XorShift64 initRng{0x123456789ABCDEF0ULL};
	for (size_t i = 0; i < W.size(); ++i)
		W.data()[i] = fromMicro(static_cast<int64_t>(initRng.next() % 2001ULL) - 1000LL);

	std::printf("  Dataset       : %zu CAPTCHAs (%zu train / %zu held-out test)\n",
		kNumTotal, kNumTrain, kNumTest);
	std::printf("  Format        : length %zu-%zu chars, charset [0-9, A-Z, <BLANK>]=%zu classes\n",
		kMinLen, kMaxLen, kNumClasses);
	std::printf("  Canvas        : %zu x %zu px (%zu slots x %zux%zu, jitter+speckle noise)\n",
		kCanvasW, kSlotH, kMaxLen, kSlotW, kSlotH);
	std::printf("  Model Weights : UMatrix<4,8> (%zu x %zu) + bias (%zu) = %zu params\n",
		kNumClasses, kInputSize, kNumClasses, totalParams);
	std::printf("  Footprint     : %zu bytes (%.2f KiB, sizeof(UDecimal<4,8>)=%zu)\n",
		totalBytes, static_cast<double>(totalBytes) / 1024.0, sizeof(Dec));
	std::printf("-----------------------------------------------------------------\n");

	// Hoist all loop scratch buffers once at function scope (zero loop heap allocations!).
	std::vector<Dec> xBuf(kInputSize, Dec{});
	std::vector<Dec> logits(kNumClasses, Dec{});
	std::vector<double> probs(kNumClasses, 0.0);
	std::vector<size_t> activePx;
	activePx.reserve(kInputSize);
	std::vector<size_t> order(kNumTrain, 0);
	for (size_t i = 0; i < kNumTrain; ++i) order[i] = i;
	XorShift64 shufRng{0xCAFEBABE5EED1234ULL};

	const int epochs = 10;
	const double baseLr = 0.25;
	const double decay = 0.90;
	double lr = baseLr;
	uint8_t preds[kMaxLen]{};

	std::printf("  Epoch | OnlineLoss | OnlineAcc   | TestCharAcc | TestExactMatch | TimeMs\n");
	std::printf("  ------+-----------+--------------+-------------+----------------+-------\n");

	for (int ep = 1; ep <= epochs; ++ep)
	{
		const auto ep0 = std::chrono::steady_clock::now();
		// Fisher-Yates shuffle train indices (zero alloc).
		for (size_t i = kNumTrain; i > 1; --i)
		{
			const size_t j = static_cast<size_t>(shufRng.next() % i);
			const size_t tmp = order[i - 1];
			order[i - 1] = order[j];
			order[j] = tmp;
		}

		double trainLossSum = 0.0;
		size_t trainCorrect = 0;
		size_t trainSlots = 0;

		for (size_t oi = 0; oi < kNumTrain; ++oi)
		{
			const CaptchaSample& s = dataset[order[oi]];
			for (size_t slot = 0; slot < kMaxLen; ++slot)
			{
				const size_t target = s.labels[slot];
				loadSlotInput(s, slot, xBuf);
				activePx.clear();
				for (size_t p = 0; p < kInputSize; ++p)
					if (!xBuf[p].isZero()) activePx.push_back(p);

				// Forward: logits = W * x + b (using UMatrix<4,8>::matVecInto).
				W.matVecInto(xBuf, logits);
				double maxLogit = -1e30;
				size_t bestCls = 0;
				for (size_t c = 0; c < kNumClasses; ++c)
				{
					logits[c] += b[c];
					const double lv = decToDouble(logits[c]);
					probs[c] = lv;
					if (lv > maxLogit) { maxLogit = lv; bestCls = c; }
				}
				double sumExp = 0.0;
				for (size_t c = 0; c < kNumClasses; ++c)
				{
					probs[c] = std::exp(probs[c] - maxLogit);
					sumExp += probs[c];
				}
				const double invSum = 1.0 / sumExp;
				for (size_t c = 0; c < kNumClasses; ++c) probs[c] *= invSum;

				const double pt = (probs[target] > 1e-12) ? probs[target] : 1e-12;
				trainLossSum -= std::log(pt);
				if (bestCls == target) ++trainCorrect;
				++trainSlots;

				// Micro-quantized SGD update (lr * g quantized to 1e-6 in double, applied exactly in UDecimal<4,8>); skip tiny gradients and zero pixels.
				for (size_t c = 0; c < kNumClasses; ++c)
				{
					const double g = probs[c] - ((c == target) ? 1.0 : 0.0);
					const int64_t stepMicro = static_cast<int64_t>(std::llround(lr * g * 1000000.0));
					if (stepMicro == 0) continue;
					const Dec stepDec = fromMicro(stepMicro);
					b[c] -= stepDec;
					for (size_t ai = 0; ai < activePx.size(); ++ai)
					{
						const size_t p = activePx[ai];
						W(c, p) -= stepDec * xBuf[p];
					}
				}
			}
		}

		// Evaluate held-out test set (128 unseen CAPTCHAs).
		size_t testCorrect = 0;
		size_t testSlots = 0;
		size_t testExact = 0;
		for (size_t idx = kNumTrain; idx < kNumTotal; ++idx)
		{
			const CaptchaSample& s = dataset[idx];
			bool allOk = true;
			for (size_t slot = 0; slot < kMaxLen; ++slot)
			{
				loadSlotInput(s, slot, xBuf);
				W.matVecInto(xBuf, logits);
				size_t bestCls = 0;
				Dec bestVal = logits[0] + b[0];
				for (size_t c = 1; c < kNumClasses; ++c)
				{
					const Dec v = logits[c] + b[c];
					if (v > bestVal) { bestVal = v; bestCls = c; }
				}
				if (bestCls == s.labels[slot]) ++testCorrect;
				else allOk = false;
				++testSlots;
			}
			if (allOk) ++testExact;
		}

		const auto ep1 = std::chrono::steady_clock::now();
		const double epMs = std::chrono::duration<double, std::milli>(ep1 - ep0).count();
		std::printf("  %2d/%-2d | %9.4f | %11.2f%% | %10.2f%% | %4zu/%3zu (%5.1f%%) | %6.1f\n",
			ep, epochs,
			trainLossSum / static_cast<double>(trainSlots),
			100.0 * static_cast<double>(trainCorrect) / static_cast<double>(trainSlots),
			100.0 * static_cast<double>(testCorrect) / static_cast<double>(testSlots),
			testExact, kNumTest,
			100.0 * static_cast<double>(testExact) / static_cast<double>(kNumTest),
			epMs);
		lr *= decay;
	}

	// 3. Print ASCII previews for 10 held-out test CAPTCHAs.
	std::printf("-----------------------------------------------------------------\n");
	std::printf("  Held-Out Test CAPTCHA Predictions (10 samples):\n");
	size_t shownExact = 0;
	for (size_t i = 0; i < 10; ++i)
	{
		const CaptchaSample& s = dataset[kNumTrain + i];
		bool exact = true;
		for (size_t slot = 0; slot < kMaxLen; ++slot)
		{
			loadSlotInput(s, slot, xBuf);
			W.matVecInto(xBuf, logits);
			size_t bestCls = 0;
			Dec bestVal = logits[0] + b[0];
			for (size_t c = 1; c < kNumClasses; ++c)
			{
				const Dec v = logits[c] + b[c];
				if (v > bestVal) { bestVal = v; bestCls = c; }
			}
			preds[slot] = static_cast<uint8_t>(bestCls);
			if (bestCls != s.labels[slot]) exact = false;
		}
		if (exact) ++shownExact;
		const std::string tgt = labelString(s);
		const std::string prd = predString(preds);
		std::printf("  Sample #%zu (len=%zu): Target=\"%s\"  Pred=\"%s\"  [%s]\n",
			i + 1, s.length, tgt.c_str(), prd.c_str(), exact ? "EXACT MATCH" : "DIFF");
		printAsciiCaptcha(s);
	}

	const auto tEnd = std::chrono::steady_clock::now();
	std::printf("-----------------------------------------------------------------\n");
	std::printf("  Shown exact matches: %zu/10 | Total elapsed: %.2f s\n",
		shownExact, std::chrono::duration<double>(tEnd - tStart).count());
	std::printf("=================================================================\n");
	return 0;
}
