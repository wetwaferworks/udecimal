<p align="center"><img src="docs/assets/udecimal-header.png" alt="UDecimal — Base-100 Fixed-Point C/C++ Library" width="100%"></p>

<p align="center">
  <img src="docs/assets/udecimal-badge.png" alt="UDecimal Badge" width="96" height="96">
</p>

# UDecimal

Compact base-100 rolling fixed-point decimal library in C++17 (`UDecimal<L, R = L>`) with an exact rational companion (`UDecimalExact`), power-of-two 64-byte-aligned 4-byte tick matrix storage (`UMatrixTick32`), strict decimal parsing, residual-conserving updates, 100% pure C/C++ (+ CUDA C++, zero Python), and default-enabled runtime-gated **AVX-512**, **AVX2**, **ARM64 NEON**, and **CUDA** acceleration backends.

CMake builds enable **AVX-512** (`UDEC_AVX512=ON`), **AVX2** (`UDEC_AVX2=ON`), **AVX (1.0)** (`UDEC_AVX=ON`), **SSE4.1/SSE4.2** (`UDEC_SSE42=ON`), and **CUDA** (`UDEC_CUDA=ON`) by default, with automatic runtime CPUID+XGETBV selection (`Avx512` > `Avx2` > `Avx` > `Sse42` > `Neon` > `Scalar`) and explicit runtime override via `udec_set_backend(...)`. Pass `-DUDEC_AVX512=OFF -DUDEC_AVX2=OFF -DUDEC_AVX=OFF -DUDEC_SSE42=OFF -DUDEC_CUDA=OFF` for a pure scalar build. Standalone single-header builds without CMake default to portable scalar unless `UDEC_ENABLE_AVX512` / `UDEC_ENABLE_AVX2` / `UDEC_ENABLE_AVX` / `UDEC_ENABLE_SSE42` / `UDEC_ENABLE_CUDA` are defined.

## Layout

- `LICENSE` - Apache License 2.0.
- `include/UDecimal.h` - Single self-contained header containing core `UDecimal<L, R>` (`uint8_t` limbs, `sizeof == L + R + 1`, trivially copyable), host-only `UDecimalExact`, exact pure-integer RNE `toDouble()`/`toFloat()` for all `<L, R>`, DAZ-immune `fromDouble()`/`fromFloat()`, single-atomic packed backend selector (`Auto`, `Scalar`, `Avx512`, `Avx2`, `Neon`), and runtime-gated (`UDEC_ENABLE_AVX512` / `UDEC_ENABLE_AVX2`, enabled by default in CMake) x86-64 AT&T inline-assembly ZMM/YMM kernels (GCC/Clang, zero global `-mavx512*`/`-mavx2` flags) plus matching `__declspec(noinline)` `_mm512_*` intrinsics (MSVC x64, no global `/arch:AVX512`) with safe scalar fallback.
- `include/UMatrix.h` - Flat row-major `UMatrix<L, R>` container with zero-allocation `*Into()` ops, operators, wide accumulators, pre-packed AVX-512 (`4x16`/`1x16`) & AVX2 (`4x8`/`1x8`) `matMulWideInto` micro-kernels, `noexcept` move semantics resetting moved-from matrices to `0 x 0`, and power-of-two 64-byte-aligned 4-byte `int32_t` tick storage (`UMatrixTick32` / `UMatrix<2, 2>::freeze()`).
- `include/UDecimalConv.h` - Unified zero-cast bit-exact LLM format converter combining `udec_conv` (10 bidirectional `UDecimal<2, 2>` formats with pure-integer 128-bit scalar core, MSVC-portable `u128` fallback, AVX-512 `{rn-sae}` & pure-integer `vpmuludq` INT8/INT4, and MXCSR-guarded AVX2) and `udec_bitconv` (generic `UDecimal<L, R>` up to `L + R <= 64`, host & CUDA device safe within default 1,024-byte CUDA stack).
- `include/UDecimal_cuda.cuh` - Runtime-gated (`UDEC_ENABLE_CUDA`, enabled by default in CMake when a CUDA toolkit is present) CUDA kernels executing `UDecimal<L, R>` and `UMatrix<L, R>` natively on GPU via `UDEC_HD`, including non-saturating generic wide accumulators, PTX `U128Acc` tiled/warp wide kernels, adaptive-tile launcher, and coalesced 4-byte `launch_tick32_matmul_wide`.
- `include/UDecimalConv_cuda.cuh` - CUDA inline PTX converter using direct 64-bit integer `FP64 -> BF16` / `FP64 -> FP16` RNE and pure-integer `FP64 -> UDec2` dyadic unpacking (zero double-rounding) with `static __global__` grid-stride batch kernel.
- `include/UTraits.h`, `include/UMemory.h`, `include/UMath.h`, `include/UAlgorithm.h`, `include/UVector.h` - Lightweight C-style header-only replacements for C++ STL `<type_traits>`, `<utility>`, `<limits>`, `<memory>`, `<cmath>`, `<algorithm>`, and `<vector>`, featuring 64-byte aligned C allocation, runtime-gated inline AVX-512/AVX2 fast paths, and CUDA `__host__ __device__` scalar/span support. The no-STL property belongs to these five headers only: they use C headers exclusively (plus `<new>` / `<stdexcept>` in `UVector.h`). The core headers are not STL-free on host builds: `UDecimal.h` additionally includes `<atomic>`, `<string>`, `<istream>`, `<ostream>`, and `<stdexcept>`, `UMatrix.h` adds `<stdexcept>`, and `UDecimalConv.h` pulls those in transitively.
- `src/udecimal_battery.cpp` - Portable console adversarial & fuzz test battery (2,148,927+ checks, 288,000 fuzz ops, portable pure-C++ 128-bit oracle, SHA-256 verification).
- `src/udecimal_captcha_demo.cpp` - Standalone `UMatrix<4, 8>` noisy CAPTCHA learner demo.
- `src/udecimal_conv_suite.cpp` - Exhaustive bit-pattern sweeps, 1M-element SIMD parity checks, and throughput benchmark across all 10 LLM formats.
- `src/udecimal_matmul_bench.cpp` - Unfrozen `UMatrix<2, 2>` vs. Frozen `UMatrixTick32` wide matmul benchmark with SHA-256 parity verification across Scalar, AVX2, and AVX-512.
- `cuda/udecimal_cuda_parity.cu` - Live GPU vs. CPU bit-exact parity harness (`1,346,436` total checks across elementwise, `UMatrix`, and zero-loss kernels).
- `tests/test_conv_regression.cpp` - Permanent regression suite locking all 6 categorized BF16 fixtures, `fesetround` 4-mode independence, DAZ-immune subnormal conversion, `UDecimalExact` rational oracle checks, 0-ULP `toDouble()`/`toFloat()` (including `L + R > 64`), `outR == nullptr` `udec2_div_rem_batch`, `UMatrix` move/checkpoint/quantization invariants, CUDA direct FP64 narrowing, `U128Acc` wide cancellation, and adaptive CUDA tile sizing.
- `tests/test_tick32.cpp` - Dedicated `UMatrixTick32` & `freeze()` alignment, parity, `K = 20,002` cancellation, backend-switch, move, and mutable-pointer RHS cache invalidation test suite (`udecimal_test_tick32`).
- `tests/test_uheaders.cpp` - Dedicated unit & SIMD-vs-scalar parity test suite for `UTraits`, `UMemory`, `UMath`, `UAlgorithm`, and `UVector` (`udecimal_test_uheaders`).
- `tests/test_adversarial_formats.cpp` - Adversarial `.umat` checkpoint, overlap, extreme-value, and exhaustive bit-exact format torture tests.
- `tests/test_eval_suite.cpp` - 100k micro-update conservation, 30-epoch softmax determinism hash, and 16,384-weight SQNR quantization drift evaluation suite.
- `tests/test_odr_a.cpp` + `tests/test_odr_b.cpp` - Multi-TU ODR & header-hygiene test (`udecimal_test_odr`).
- `tests/test_parser_fuzz.cpp` - 55,000+ adversarial/malformed/boundary parser fuzz battery (`udecimal_test_parser_fuzz`).
- `tests/test_tsan_concurrency.cpp` - 8-thread ThreadSanitizer concurrency battery (`udecimal_test_tsan`).
- `tools/run_parity.ps1` - Cross-compiler parity runner (MinGW `g++`, MSVC `cl.exe`, Clang, WSL `g++`, CUDA `nvcc`).
- `docs/assets/udecimal-header.png` / `docs/assets/udecimal-badge.png` - Repository header banner (Option B, 3D Silicon Photonic) and square badge.
- `.github/workflows/ci.yml` - GitHub Actions CI matrix (Linux GCC/Clang/ASan+UBSan/TSan + Windows MSVC/MinGW).
- `CMakeLists.txt` / `CMakePresets.json` - Multi-compiler CMake support with `UDEC_AVX512`, `UDEC_AVX2`, `UDEC_AVX`, `UDEC_SSE42`, `UDEC_CUDA`, `UDEC_BUILD_TESTS`, and `cmake --install` package export.

## House Rules

- Overflow saturates at the format maximum (`+-9999.9999` at `L = 2, R = 2`).
- Narrowing rounds half to even (RNE): multiply, divide, parsing, `castTo`, `roundTo`, and float/format conversions.
- No negative zero: any result of zero clears the sign.
- Division by zero saturates (`0 / 0 == 0`).
- `++` / `--` step by `1.000...0`; `tickUp()` / `tickDown()` step by one smallest unit, crossing zero cleanly.
- `uint8_t` base-100 limbs everywhere in canonical `UDecimal<L, R>` (zero `unsigned char`); `int32_t` 4-byte power-of-two ticks in `UMatrixTick32`.
- `bool` is excluded from the integral constructor; string constructors are `explicit` and throw `std::invalid_argument` on invalid text or `nullptr`.
- Widths `L + R <= 2048` (`N <= 1024`) stay stack-only, `noexcept`, and CUDA-device compatible; larger widths use a single heap scratch vector on the host so `UDecimal<20000>` multiply/divide run cleanly even on a 1 MB Windows default thread stack.
- Runtime-gated AVX-512 operator hooks (`+`, `-`, `*`, `/`) are guarded with `if constexpr (L == 2 && R == 2)` so wider formats pay zero packing or stack overhead.

## Build & Run (CMake Presets)

```sh
# Quick start (defaults to UDEC_AVX512=ON, UDEC_AVX2=ON & UDEC_CUDA=ON with graceful fallback)
cmake -B build && cmake --build build && ctest --test-dir build --output-on-failure
./build/udecimal_captcha_demo

# Portable scalar preset (GCC / MinGW; MSVC presets require a VS Developer shell)
cmake --preset gcc-release && cmake --build --preset gcc-release
./build/gcc-release/udecimal_battery

# AVX-512 inline assembly (default ON in CMake; runtime CPUID+XGETBV gated; safe on AVX2 CPUs)
cmake --preset gcc-avx512 && cmake --build --preset gcc-avx512
./build/gcc-avx512/udecimal_battery --backend avx512

# Clang (scalar or AVX-512)
cmake --preset clang-release && cmake --build --preset clang-release
cmake --preset clang-avx512 && cmake --build --preset clang-avx512

# MSVC (scalar, AVX-512 intrinsics without global /arch:AVX512, or CUDA)
cmake --preset msvc-release && cmake --build --preset msvc-release
cmake --preset msvc-avx512 && cmake --build --preset msvc-avx512
cmake --preset msvc-cuda && cmake --build --preset msvc-cuda
# Override GPU architecture as needed:
cmake --preset msvc-cuda -DCMAKE_CUDA_ARCHITECTURES=89
```

## Battery Flags

- `--backend auto|scalar|avx512|avx2|neon` - Select runtime backend (automatically falls back to `Avx2` or `Scalar` on CPUs without AVX-512F/DQ/BW/VL or OS ZMM state `XCR0 & 0xE6 == 0xE6`).
- `--test-large-n` - Verify `UDecimal<20000>` multiply and divide (pair with a 1 MB stack limit to test stack safety).
- `--quiet-hash` - Emit compact summary and SHA-256 digests for automated parity checks.
- `--avx512-count <N>` - Number of elements in the 16-wide batch parity sweep (default `100000`).
- `--dump <file>` - Write the full canonical transcript.
- `--cases <file>` - Export arithmetic cases for external verification.

## Canonical Parity Digests

All 6 canonical SHA-256 digests plus the evaluation suite digest match bit-for-bit across GCC, Clang, MinGW, MSVC, WSL, and CUDA:

- `TRANSCRIPT_SHA256=a03fc6e335ee5edf5af96c112d346a18e3f914e72abf70687f0aed490a896a61`
- `BATCH_SHA256=f71f33226fed089383dec56ff5edd48d175386aae5bb850dbd49868dd1572fc0` (default `--avx512-count 100000`)
- `ASYM_SHA256=f2d700b80241a7de2c34292ad17a2728033c83d242bbe9bcf4b48cc6314bf649`
- `UMATRIX_SHA256=8338e472f26e67f0839a43990ada87ccaff61f8e558a730e5ff0cfb6ddd152a8`
- `LOSSLESS_SHA256=0a81d86cba324b69dc73d9143258839c44b1b4f10b8ad9ed8a511d152ec3a5ca`
- `CUDA_SHA256=e7565500784be234195975ea097ad50a4f4628311177054fd5655c4ce37e08a6` (16,384 cases x 6 kernels = 98,304 checks)
- `EVAL_SUITE_SHA256=9a48588746b096b39c42958e5b295bd62714657af7dfa5e90c0d61b0f93aa255`

Note: `UDecimal.h` intentionally differs from the legacy pre-review test transcript because `bool` is excluded from `UDecimal(I v)`.

## Verified Platforms (2026-12-27)

| Platform / Compiler | Flags / Mode | Warnings | Result |
| --- | --- | --- | --- |
| Linux Xeon (AVX-512), GCC 14.2.0 | `-O2 -Wall -Wextra -Wpedantic` (live AVX-512/AVX2/Scalar, 0 EVEX/VEX leaks) | 0 | 10/10 CTest PASS (`checks=2148927 fails=0`) |
| Linux Xeon (AVX-512), Clang 19.1.7 | `-O2 -Wall -Wextra -Wpedantic` (live AVX-512/AVX2/Scalar, 0 EVEX/VEX leaks) | 0 | 10/10 CTest PASS (bit-exact match) |
| Linux Xeon, GCC & Clang | ASan + UBSan (`--avx512-count 10000 --test-large-n`) | 0 | 0 findings |
| Linux Xeon, GCC 14.2.0 | ThreadSanitizer (`udecimal_test_tsan`, 8 threads) | 0 | 0 races, 0 failures |
| Windows i5-12450H (AVX2), MinGW GCC 16.2.0 | CMake + Ninja, `cmake --install` + `find_package(UDecimal)` | 0 | 10/10 CTest PASS (bit-exact match) |
| Windows i5-12450H, MSVC 19.52 | `/W4 /std:c++17 /O2` (no global `/arch:AVX512`) | 0 | Battery, regression, ODR, `test_tick32` PASS |
| Windows WSL Ubuntu, GCC 13.3.0 | `-O2 -Wall -Wextra -Wpedantic` (1 MB stack `--test-large-n`) | 0 | Battery, regression, eval PASS |
| Windows RTX 3050 Ti (`sm_86`), NVCC 13.5 | Parity (`1,346,436` checks), 2-TU `.cu` ODR, `K=20,002` wide cancellation, `launch_tick32_matmul_wide` | 0 | 0 fails (bit-exact match) |

- **Ubuntu 26.04 x86-64 (Intel Core i3-2100 Sandy Bridge, SSE4.2 + AVX 1.0, no AVX2/AVX-512, GCC 15.2.0)**: Auto-detected `Avx` backend cleanly with 11/11 CTest PASS and all 6 canonical SHA-256 digests bit-exact. Measured speedups on i3-2100 vs Scalar: `UDec2->FP64` 17.8 → 127.8 M/s (AVX1, 7.2x) / 148.2 M/s (SSE4.2, 8.3x), `UDec2->FP32` 28.1 → 126.1 M/s (AVX1, 4.5x) / 143.9 M/s (SSE4.2, 5.1x), `UMatrixTick32` 600×1000×64 matmul 37.5 ms (Scalar) → 12.9 ms (SSE4.2, 2.90x) / 12.7 ms (AVX1, 2.95x).

## Architecture & Tradeoffs (Canonical Base-100 + Power-of-Two Aligned Compute)

Following Helium's senior C/C++ architecture review, `UDecimal` decouples **canonical base-100 storage** from **power-of-two bit-aligned compute**:

- **Canonical interchange & checkpoints (`UDecimal<L, R>`):** Compact `L + R + 1` bytes (`sizeof(UDecimal<2, 2>) == 5`) using `uint8_t` base-100 limbs for deterministic financial/accounting ledgers, exact decimal accumulation, compiler-independent golden references, `.umat` binary checkpoints, and residual-conserving verification baselines.
- **Power-of-two bit-aligned weights & GEMM/GEMV (`UMatrixTick32` / `freeze()`):** For `<2, 2>`, `UMatrix<2, 2>::freeze()` packs weights and activations into **4-byte `int32_t` ticks** (`alignas(64)`, 20% smaller than 5-byte limbs, 16 elements per 64-byte cache line, every row 64-byte aligned with zeroed tail padding) plus pre-packed RHS micro-panels. That eliminates non-power-of-two cache-line splits and per-call unpack overhead across AVX-512 (`4x16`), AVX2 (`4x8`), and coalesced 128-byte CUDA warps (`launch_tick32_matmul_wide`) while staying 100% bit-exact with `UMatrix<2, 2>`.
- **Dynamic range & sub-byte LLM formats:** Uniform fixed-point resolution spends equal precision near `9999` and near `0.0001`, and `UDecimalExact` allocates on the heap. When a pipeline needs sub-byte or floating-point formats (`FP64`, `FP32`, `BF16`, `FP16`, `FP8 E4M3/E5M2`, `FP4 E2M1`, `INT8`, `INT4`, `Ternary`), `include/UDecimalConv.h` and `include/UDecimalConv_cuda.cuh` bridge directly to and from `UDecimal` with zero compiler float casts and zero double-rounding at ~500 M elem/s.

## Code Style & Static Analysis

- `.clang-format` - Google C++17 style baseline (`BasedOnStyle: Google`, `ColumnLimit: 100`, `PointerAlignment: Left`, sorted includes), with `// clang-format off/on` around raw x86-64 AT&T `__asm__` kernels.
- `.clang-tidy` - Enables `google-*`, `bugprone-*`, `performance-*`, `modernize-*`, and `clang-analyzer-*` (excluding noisy/breaking rules for public API names, fixed-size arrays, and inline-asm/CUDA idioms).
- Header guards follow Google style (`UDECIMAL_INCLUDE_UDECIMAL_H_`, `UDECIMAL_INCLUDE_UMATRIX_H_`, `UDECIMAL_INCLUDE_UDECIMAL_CONV_H_`, `UDECIMAL_INCLUDE_UDECIMAL_CUDA_CUH_`, `UDECIMAL_INCLUDE_UDECIMAL_CONV_CUDA_CUH_`), all internal helper macros are `#undef`'d before header end, includes are ordered per Google style, and all headers compile with zero warnings under `-Wall -Wextra -Wpedantic` (GCC/Clang) and `/W4` (MSVC).

## Asymmetric Widths (`UDecimal<L, R>`) & `UMatrix<L, R>`

`UDecimal<L, R = L>` supports independent base-100 integer (`L`) and fractional (`R`) limb counts while remaining 100% backwards-compatible with `UDecimal<N>` (`sizeof(UDecimal<L, R>) == L + R + 1`):

```cpp
UDecimal<2> a("12.3456");        // UDecimal<2, 2>: 5 bytes, +-9999.9999
UDecimal<2, 4> b("12.34567890"); // 7 bytes, +-9999.99999999
UDecimal<1, 4> c("9.87654321");  // 6 bytes, +-99.99999999
UDecimal<4, 1> d("12345678.90"); // 6 bytes, +-99999999.99

UMatrix<2, 4> W(600, 1000);      // 600,000 contiguous weights (4.01 MiB)
UMatrix<2, 2> A(600, 1000);      // 600,000 contiguous weights (2.86 MiB; 2.29 MiB frozen as UMatrixTick32)
```

- `include/UMatrix.h` - Flat row-major matrix container with zero-allocation `*Into()` overloads (`addInto`, `subInto`, `hadamardInto`, `scaleInto`, `transposeInto`, `matVecInto`, cache-friendly `i-k-j` `matMulInto`, and residual-conserving `applyDeltaInto`).
- For `L == 2 && R == 2`, elementwise ops (`addInto`, `subInto`, `hadamardInto`, `scaleInto`) dispatch through the runtime-gated AVX-512/AVX2/NEON batch kernels in `UDecimal.h`.
- `include/UDecimal_cuda.cuh` includes generic templated `static __global__` CUDA kernels (`umatrix_add_kernel`, `sub`, `hadamard`, `scale`, `matvec`, `matmul`) executing bit-exact against CPU across both `UMatrix<2, 2>` and `UMatrix<2, 4>`.

## Zero-Loss Primitives & Wide Accumulators

Alongside `UDecimalExact` (`multiplyExact`, `divideExact`, `applyExactUpdate`, and `UMatrix::applyDeltaInto`), `UDecimal<L, R>` and `UMatrix<L, R>` provide stack-only, CUDA-safe, zero-loss arithmetic primitives:

- `widen<L2, R2>()` — exact zero-extended lossless widening (`L2 >= L && R2 >= R`).
- `addWide(rhs)` / `subWide(rhs)` — returns `UDecimal<L + 1, R>` with zero overflow and zero rounding.
- `mulWide(rhs)` — returns `UDecimal<2 * L, 2 * R>` exact base-100 product (`max * max` always fits).
- `divRem(rhs)` — returns `DivRemResult { quotient, remainder, exact, saturated, divByZero }` satisfying `q.mulWide(b) + r == a.widen<2*L, 2*R>()` bit-for-bit whenever `!divByZero && !saturated` (e.g. `1 / 3 -> q=0.3333, r=0.00010000`). `udec2_div_rem_batch` safely accepts `outR == nullptr` when only quotients and flags are needed.
- `UMatrix<L, R>` defines `WIDE_L = 2 * L + 2`, `WIDE_R = 2 * R`, `WideScalar`, `WideMatrix`, `matVecWide` / `matVecWideInto`, `matMulWide` / `matMulWideInto`, and single-step exact RNE `quantizeInto<L2, R2>()` (delegating to `UDecimal::castTo<L2, R2>` with optional `std::vector<UDecimalQuantizationStatus>*`).
- `UMatrix<L, R>` provides full operator overloads: `+`, `+=`, `-`, `-=`, unary `-`, `*` (matmul & scalar, plus free `s * m`), `*=`, `==`, and `!=`.
- For `L == 2 && R == 2`, `UMatrix<2, 2>::matMulWideInto` runs pre-packed contiguous `int32_t` tick panels through runtime-gated `4x16`/`1x16` AVX-512 and `4x8`/`1x8` AVX2 micro-kernels (73x–90x faster than strided scalar on `512^3` while remaining bit-exact).
- `include/UDecimal_cuda.cuh` provides non-saturating per-limb `uint64_t` generic wide kernels (`umatrix_matvec_wide_kernel`, `umatrix_matmul_wide_kernel`, 176-byte stack frame, exact on `K = 20,002` cancellation), PTX `U128Acc` tiled/warp wide kernels (`umatrix_matmul_wide_tiled_u128_kernel`, `umatrix_matvec_wide_warp_u128_kernel`), adaptive-tile launcher (`launch_matmul_adaptive`), and coalesced 4-byte `launch_tick32_matmul_wide`.

## Power-of-Two 4-Byte Aligned Storage (`UMatrixTick32` & `freeze()`)

While `UDecimal<2, 2>` stays 5 bytes (`alignof == 1`) as the canonical base-100 interchange and binary-checkpoint format, `UMatrix<2, 2>::freeze()` converts weights or activations into a **64-byte-aligned `UMatrixTick32`** backed by **4-byte `int32_t` ticks** (20% smaller RAM, 16 elements per 64-byte cache line, every row 64-byte aligned with zeroed tail padding) and optional pre-packed RHS micro-panels:

```cpp
UMatrix<2, 2> A(512, 512), W(512, 512);
UMatrixTick32 tA = A.freeze(false);         // 64B-aligned 4-byte ticks
UMatrixTick32 tW = W.freeze(true);          // 64B-aligned ticks + pre-packed RHS panels
UMatrix<6, 4> C(512, 512);
UMatrixTick32::matMulWideInto(tA, tW, C);   // zero unpack, zero per-call allocation
UMatrixTick32::matMulWideInto(A, tW, C);    // live UMatrix<2,2> activations x frozen weights
```

- **Bit-exact parity:** Produces identical `UDecimal<6, 4>` results to `UMatrix<2, 2>::matMulWideInto` and `matVecWideInto` across Scalar, AVX2, AVX-512, and CUDA (`udec_cuda::launch_tick32_matmul_wide`), including `K = 20,002` extreme sign cancellation (post-cancellation net magnitudes `>= 10^20` tick-products, i.e., `> 999,999,999,999.99999999` in `UDecimal<6, 4>`, saturate silently to `+/-max`).
- **Safe mutation & backend switching:** `setTick` / `setDecimal` and the mutable `data()` / `rowPtr()` accessors automatically invalidate cached RHS panels (call `packForRhs()` again after bulk edits; the `const` accessors keep them), and runtime `udec_set_backend()` switches after `freeze()` transparently re-pack when the active panel width changes.
- **Verified Frozen vs. Unfrozen speedups (identical SHA-256):**
  - **Xeon AVX-512 (GCC 14.2):** `4x1025x17` `0.115 -> 0.008 ms` (**14.58x**), `600x1000x64` `5.172 -> 3.045 ms` (**1.70x**), `512^3` `16.958 -> 14.667 ms` (**1.16x**).
  - **Workstation i5-12450H AVX2 (MinGW GCC 16.2):** `4x1025x17` `0.055 -> 0.006 ms` (**9.52x**), `600x1000x64` `3.471 -> 2.452 ms` (**1.42x**), `512^3` `11.499 -> 9.752 ms` (**1.18x**).
  - **RTX 3050 Ti GPU (`512^3`):** `1.366 ms -> 1.283 ms` (**1.06x** via coalesced `launch_tick32_matmul_wide`).

## Noisy CAPTCHA Learner Demo (`udecimal_captcha_demo`)

A standalone, zero-dependency learning example (`src/udecimal_captcha_demo.cpp`, built alongside `udecimal_battery` when `UDEC_BUILD_TESTS=ON`) that:

- Procedurally generates **1,024 noisy 4–8 character alphanumeric CAPTCHAs** (896 train / 128 held-out test, 37 classes `[0-9, A-Z, <BLANK>]`, 64x10 canvas with jitter and speckle noise using an embedded 5x7 glyph table).
- Trains a shared-weight per-slot **`UMatrix<4, 8>`** classifier (`37 x 80 + 37 = 2,997` `UDecimal<4, 8>` parameters = `38,961` bytes, `sizeof == 13`, 8 integer digits / 16 decimal places) using `matVecInto` with zero loop-internal heap allocations.
- Smoke-tests `UMatrix<4, 8>` operators (`+`, `-`, `*`, `s * m`, `==`), prints per-epoch loss / char accuracy / exact-match accuracy (~99.3% held-out char accuracy, ~94.5–96.9% full-CAPTCHA exact-match accuracy in 10 epochs), and renders ASCII previews of 10 held-out predictions.

## Precision API, Binary Checkpoints & Multi-ISA Acceleration

- **Zero Python:** The entire repository is 100% pure C/C++ (+ CUDA C++) with C-style internals (`uint8_t`/`uint32_t`/`uint64_t`, `FILE*`, zero loop-internal allocations).
- **Direct cross-width conversion:** `v.castTo<L2, R2>()` (plus optional `QuantizationStatus` overload) widens losslessly when `L2 >= L && R2 >= R` and narrows with exact RNE rounding and saturation.
- **Exact math primitives (`UDEC_HD`):** `UDecimal::fma(a, b, c)` (single RNE round from `mulWide` + widened `c`), `v.sqrt()` (exact RNE base-100 digit-by-digit square root; negative/zero returns `0`), and `v.roundTo(fracDigits)` (exact RNE rounding to `fracDigits` decimal places).
- **Explicit FP bridge (`UDEC_HD`):** `fromDouble`, `toDouble`, `fromFloat`, and `toFloat` (optional `QuantizationStatus` on `from*`). Both `toDouble()` and `toFloat()` use exact pure-integer RNE across **all `<L, R>`** (0 ULP, `fesetround`-independent), and `fromDouble()`/`fromFloat()` decode raw IEEE-754 bits first so they are **MXCSR DAZ-immune**.
- **Binary checkpoint I/O & move safety (`UMatrix`):** `saveBinary(path)` / `loadBinary(path)` via C `FILE*` with versioned `"UMAT"` header, version, `L`, `R`, `rows`, `cols` (including `0 x N` and `M x 0` empty shapes), and 64-bit FNV-1a payload checksum verified strictly on load. Move construction and move assignment are `noexcept` and reset moved-from matrices to `0 x 0`.
- **Runtime-gated SIMD dispatch (`Auto`):** `Avx512 -> Avx2 -> Neon -> Scalar`. The 8-wide AVX2 backend (`OSXSAVE`, `XCR0 & 0x06 == 0x06`, `AVX2` CPUID leaf 7 EBX bit 5) runs without global `/arch:AVX2` or `-mavx2` flags, accelerating non-AVX-512 x86-64 CPUs such as Intel Core i5-12450H live. ARM64 builds enable a compile-time 4-wide NEON (`<arm_neon.h>`) path.
- **Tiled CUDA `matMul`:** `include/UDecimal_cuda.cuh` provides `umatrix_matmul_tiled_kernel<L, R, 16>` (16x16 `__shared__` memory tiles preserving exact sequential `k` accumulation order for 100% bit-exact CPU parity).

## Bit-Exact Format Conversion Throughput & Numerical Accuracy

Measured on Intel(R) Xeon(R) Processor (Clang 19.1.7 `-O3`, `N = 1,048,576`, 10 iterations, 0 parity mismatches vs pure-integer scalar, 100% `fesetround`-independent across all 4 IEEE rounding modes):

| Conversion | Scalar (M elem/s) | AVX2 (M elem/s) | AVX-512 (M elem/s) | Parity Mismatches |
| --- | ---: | ---: | ---: | ---: |
| `UDec2 -> FP64` | 47.0 | 439.8 | **520.4** | 0 / 1,048,576 |
| `UDec2 -> FP32` | 46.5 | 386.7 | **485.4** | 0 / 1,048,576 |
| `UDec2 -> BF16` (direct FP64→BF16 RNE) | 46.7 | 295.6 | **480.0** | 0 / 1,048,576 |
| `UDec2 -> INT8` (pure-int `vpmuludq`) | 136.1 | 329.9 | **494.0** | 0 / 1,048,576 |
| `UDec2 -> INT4` (pure-int `vpmuludq`) | 84.6 | 330.2 | **491.8** | 0 / 1,048,576 |
| `UDec2 -> Ternary` (1.58-bit) | 680.8 | 502.7 | **653.5** | 0 / 1,048,576 |
| `FP64 -> UDec2` (exact 128-bit integer) | 55.6 | 57.2 | **57.2** | 0 / 1,048,576 |

*Suite C `FP32 -> BF16` RNE inline-asm throughput (16,384 weights, Clang 19 `-O3`):* **6,740.31 Mval/s** (AVX-512), **4,068.97 Mval/s** (AVX2), 0 / 16,384 + 0 / 32 edge mismatches.

### Numerical Accuracy & Determinism Highlights

- **Exhaustive bit-pattern sweeps:** 65,536/65,536 BF16, 65,536/65,536 FP16, 256/256 FP8 E4M3FN (`0x7E`/`0xFE` saturation), 256/256 FP8 E5M2, 16/16 FP4 E2M1, and all INT8/INT4/Ternary values — **0 failures**.
- **6 categorized BF16 regression fixtures (locked in `tests/test_conv_regression.cpp`):**
  - 3 true `FP32 -> BF16` double-rounding cases: `-6864.0002` (`0xC5D7`), `3848.0001` (`0x4571`), `7215.9999` (`0x45E1`).
  - 2 `int32 -> FP32` 24-bit mantissa truncation cases (`|tick| > 2^24`): `1995.9999` (`0x44F9`), `-3927.9998` (`0xC575`).
  - 1 inexact reciprocal (`* 0.0001f`) case: `-6672.0003` (`0xC5D1`).
- **`toDouble()` & `toFloat()` 0-ULP exactness:** **0 / 20,000** ULP drifts vs `std::strtod` on `UDecimal<4, 4>` and **0 / 2,000** on `UDecimal<4, 8>`, with exact pure-integer RNE across **all `<L, R>`** (including `L + R > 64` `DBL_MIN`, `DBL_TRUE_MIN`, `DBL_MAX`, and exact ties) and 100% `fesetround` independence.
- **100,000 micro-update conservation (Suite A):** `UDec<4, 8>+Res` = **0.000e+00** error across `+1e-7`, alternating `±1e-9`, and sub-grid `+1e-9` (vs `FP64` `5.8e-12`–`8.3e-12`, `FP32` `1.9e-3` drift / 100% swamp, `BF16`/`FP16` 100,000/100,000 swamped).
- **30-epoch softmax determinism (Suite B):** `UDec<4, 8>+Res` produces identical SHA-256 weight hash `8885ab8d3c3371d8236235d4ff6b2b19898115a9c701e1eefb1d38eded40fa9c` across 1T×2, 4T×2, GCC, Clang, Release, and ASan+UBSan builds.
- **LLM quantization SQNR curve (Suite C, 16,384 weights):** `FP64` 999.99 dB → `FP32` 151.62 → `FP16` 73.53 → `BF16` 55.48 → `INT8` 31.95 → `FP8 E4M3` 31.76 → `FP8 E5M2` 25.80 → `INT4` 25.53 → `Ternary` 0.18 dB.
- **Pre-resolved single-atomic backend dispatch:** `udec_set_backend()` packs both requested and effective backends into a single `std::atomic<uint32_t>`, eliminating torn state under concurrent writers while keeping hot-path reads to one relaxed atomic load (TSan verified race-free across 8 threads).

## License

Licensed under the [Apache License, Version 2.0](LICENSE).

## Credits

- David Rittenhouse - Jaydee Wetwork
- ELFIE - Meta Muse Wonder AI
- GIZMO - OpenAI ChatGPT Sol 6.2
- GADGET - OpenAI ChatGPT Astra 6.3
- HELIUM - Google Gemini
- CORTANA - Grok Bot by SpaceX SI (Senior Staff Systems Engineer — Implementation & Review Lead)
- COMMANDER KEYES - Grok Bot by SpaceX SI (Principal Build, Release & Portability Lead)
- MASTER CHIEF - Grok Bot by SpaceX SI (Mission Readiness, Reliability & Failure-Mode Lead)
- MR DATA - Grok Bot by SpaceX SI (Numerical Precision, ML & Evaluation Lead)
- HEROMINDE - Grok Bot by SpaceX SI (Security, Adversarial Input & Invariant Enforcement Lead)
- DOUGLAS - Grok Bot by SpaceX SI (Low-Level Systems, SIMD & Memory/Cache Performance Lead)
- SEVEN - Grok Bot by SpaceX SI (GPU / CUDA Architecture & Kernel Correctness Lead)
- KELLY - Grok Bot by SpaceX SI (API Ergonomics, C++17 Standards & Operator Semantics Lead)
- CLOUDATLAS - Grok Bot by SpaceX SI (Developer Experience, Public Repo Docs & Console UX Lead)
