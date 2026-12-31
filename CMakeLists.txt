cmake_minimum_required(VERSION 3.20)

project(UDecimal
    VERSION 1.1.0
    DESCRIPTION "Compact base-100 rolling fixed-point C/C++ decimal library with exact rational, AVX-512, AVX2, AVX, SSE4.2, NEON, and CUDA backends"
    LANGUAGES CXX
)

option(UDEC_AVX512 "Enable AVX-512 inline-asm / intrinsics backend for UDecimal<2, 2>" ON)
option(UDEC_AVX2   "Enable AVX2 8-wide runtime-gated backend for UDecimal<2, 2>" ON)
option(UDEC_AVX    "Enable AVX (1.0) 256-bit FP / 128-bit VEX runtime-gated backend for UDecimal<2, 2>" ON)
option(UDEC_SSE42  "Enable SSE4.1/SSE4.2 4-wide runtime-gated backend for UDecimal<2, 2>" ON)
option(UDEC_CUDA   "Enable CUDA kernels and GPU parity harness" ON)
option(UDEC_BUILD_TESTS "Build pure C/C++ test batteries and demos" ON)
set(UDEC_SANITIZERS "OFF" CACHE STRING "Optional sanitizer instrumentation for test targets: OFF, ASAN_UBSAN, or TSAN")
set_property(CACHE UDEC_SANITIZERS PROPERTY STRINGS OFF ASAN_UBSAN TSAN)

set(UDEC_GIT_COMMIT "unknown")
find_package(Git QUIET)
if(Git_FOUND)
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" rev-parse --short HEAD
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        OUTPUT_VARIABLE UDEC_GIT_COMMIT_RAW
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(UDEC_GIT_COMMIT_RAW)
        set(UDEC_GIT_COMMIT "${UDEC_GIT_COMMIT_RAW}")
    endif()
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(udecimal INTERFACE)
add_library(UDecimal::udecimal ALIAS udecimal)
target_compile_features(udecimal INTERFACE cxx_std_17)
target_include_directories(udecimal INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    if(UDEC_AVX512)
        target_compile_definitions(udecimal INTERFACE UDEC_ENABLE_AVX512=1)
        message(STATUS "UDecimal: AVX-512 ENABLED (runtime CPUID+XGETBV gated, no global /arch:AVX512)")
    endif()
    if(UDEC_AVX2)
        target_compile_definitions(udecimal INTERFACE UDEC_ENABLE_AVX2=1)
        message(STATUS "UDecimal: AVX2 ENABLED (runtime CPUID+XGETBV gated, no global /arch:AVX2)")
    endif()
    if(UDEC_AVX)
        target_compile_definitions(udecimal INTERFACE UDEC_ENABLE_AVX=1)
        message(STATUS "UDecimal: AVX (1.0) ENABLED (runtime CPUID+XGETBV gated, no global /arch:AVX)")
    endif()
    if(UDEC_SSE42)
        target_compile_definitions(udecimal INTERFACE UDEC_ENABLE_SSE42=1)
        message(STATUS "UDecimal: SSE4.1/SSE4.2 ENABLED (runtime CPUID gated, no global -msse4.2)")
    endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|ARM64|arm64)$")
    message(STATUS "UDecimal: ARM64 NEON ENABLED (4-wide <arm_neon.h>)")
else()
    message(STATUS "UDecimal: Portable scalar C/C++ backend")
endif()

find_package(Threads QUIET)

if(UDEC_BUILD_TESTS)
    function(udec_add_cpp_exe target_name)
        add_executable(${target_name} ${ARGN})
        target_link_libraries(${target_name} PRIVATE udecimal)
        if(MSVC)
            target_compile_options(${target_name} PRIVATE /W4 /EHsc)
        else()
            target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic)
            if(UDEC_SANITIZERS STREQUAL "ASAN_UBSAN")
                target_compile_options(${target_name} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
                target_link_options(${target_name} PRIVATE -fsanitize=address,undefined)
            elseif(UDEC_SANITIZERS STREQUAL "TSAN")
                target_compile_options(${target_name} PRIVATE -fsanitize=thread -fno-omit-frame-pointer)
                target_link_options(${target_name} PRIVATE -fsanitize=thread)
            endif()
        endif()
    endfunction()

    udec_add_cpp_exe(udecimal_battery src/udecimal_battery.cpp)
    udec_add_cpp_exe(udecimal_captcha_demo src/udecimal_captcha_demo.cpp)
    udec_add_cpp_exe(udecimal_conv_suite src/udecimal_conv_suite.cpp)
    udec_add_cpp_exe(udecimal_matmul_bench src/udecimal_matmul_bench.cpp)
    udec_add_cpp_exe(udecimal_test_odr tests/test_odr_a.cpp tests/test_odr_b.cpp)
    udec_add_cpp_exe(udecimal_test_parser_fuzz tests/test_parser_fuzz.cpp)
    udec_add_cpp_exe(udecimal_test_conv_regression tests/test_conv_regression.cpp)
    udec_add_cpp_exe(udecimal_test_adversarial_formats tests/test_adversarial_formats.cpp)
    udec_add_cpp_exe(udecimal_test_eval_suite tests/test_eval_suite.cpp)
    target_compile_definitions(udecimal_test_eval_suite PRIVATE UDEC_GIT_COMMIT="${UDEC_GIT_COMMIT}")
    # The eval suite prints its build type from these injected values, never
    # inferred from NDEBUG (a plain build is not a sanitizer build).
    target_compile_definitions(udecimal_test_eval_suite PRIVATE
        UDEC_BUILD_TYPE="$<CONFIG>" UDEC_SANITIZERS_MODE="${UDEC_SANITIZERS}")
    udec_add_cpp_exe(udecimal_test_tsan tests/test_tsan_concurrency.cpp)
    udec_add_cpp_exe(udecimal_test_tick32 tests/test_tick32.cpp)
    udec_add_cpp_exe(udecimal_test_uheaders tests/test_uheaders.cpp)
    udec_add_cpp_exe(udecimal_test_uvector tests/test_uvector.cpp)
    udec_add_cpp_exe(udecimal_test_uconvert tests/test_uconvert.cpp)
    udec_add_cpp_exe(udecimal_test_umatrix tests/test_umatrix.cpp)
    if(Threads_FOUND)
        target_link_libraries(udecimal_test_tsan PRIVATE Threads::Threads)
        target_link_libraries(udecimal_test_eval_suite PRIVATE Threads::Threads)
    endif()
endif()

set(UDEC_CUDA_ACTIVE OFF)
if(UDEC_CUDA AND UDEC_BUILD_TESTS)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
                set(CMAKE_CUDA_ARCHITECTURES native)
            else()
                set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90")
            endif()
        endif()
        add_executable(udecimal_cuda_parity cuda/udecimal_cuda_parity.cu)
        target_link_libraries(udecimal_cuda_parity PRIVATE udecimal)
        target_compile_definitions(udecimal_cuda_parity PRIVATE UDEC_ENABLE_CUDA=1)
        set(UDEC_CUDA_ACTIVE ON)
        message(STATUS "UDecimal: CUDA ENABLED (CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES})")
    else()
        message(STATUS "UDecimal: CUDA enabled by default, but no CUDA compiler found - continuing with CPU build")
    endif()
elseif(UDEC_CUDA)
    message(STATUS "UDecimal: UDEC_BUILD_TESTS=OFF - skipping CUDA parity harness build")
else()
    message(STATUS "UDecimal: CUDA OFF")
endif()

if(PROJECT_IS_TOP_LEVEL)
    enable_testing()
    if(UDEC_BUILD_TESTS)
        add_test(NAME udecimal_battery COMMAND udecimal_battery --quiet-hash)
        add_test(NAME udecimal_large_n_stack COMMAND udecimal_battery --test-large-n --quiet-hash)
        # Force the AVX (1.0) and SSE4.2 core batch kernels through the full
        # battery so those rungs have executed in-tree coverage (they resolve
        # down gracefully on hardware that lacks them).
        if(UDEC_AVX)
            add_test(NAME udecimal_battery_avx COMMAND udecimal_battery --backend avx --quiet-hash)
        endif()
        if(UDEC_SSE42)
            add_test(NAME udecimal_battery_sse42 COMMAND udecimal_battery --backend sse42 --quiet-hash)
        endif()
        add_test(NAME udecimal_test_odr COMMAND udecimal_test_odr)
        add_test(NAME udecimal_test_parser_fuzz COMMAND udecimal_test_parser_fuzz)
        add_test(NAME udecimal_conv_suite COMMAND udecimal_conv_suite)
        add_test(NAME udecimal_test_conv_regression COMMAND udecimal_test_conv_regression)
        add_test(NAME udecimal_test_adversarial_formats COMMAND udecimal_test_adversarial_formats)
        add_test(NAME udecimal_test_eval_suite COMMAND udecimal_test_eval_suite)
        add_test(NAME udecimal_test_tsan COMMAND udecimal_test_tsan)
        add_test(NAME udecimal_test_tick32 COMMAND udecimal_test_tick32)
        add_test(NAME udecimal_test_uheaders COMMAND udecimal_test_uheaders)
        add_test(NAME udecimal_test_uvector COMMAND udecimal_test_uvector)
        add_test(NAME udecimal_test_uconvert COMMAND udecimal_test_uconvert)
        add_test(NAME udecimal_test_umatrix COMMAND udecimal_test_umatrix)
    endif()
    if(UDEC_CUDA_ACTIVE)
        add_test(NAME udecimal_cuda_parity COMMAND udecimal_cuda_parity)
    endif()
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(TARGETS udecimal EXPORT UDecimalTargets)
install(EXPORT UDecimalTargets
    FILE UDecimalTargets.cmake
    NAMESPACE UDecimal::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/UDecimal
)

set(_udec_cfg_in "${CMAKE_CURRENT_BINARY_DIR}/UDecimalConfig.cmake.in")
file(WRITE "${_udec_cfg_in}" [[@PACKAGE_INIT@
include("${CMAKE_CURRENT_LIST_DIR}/UDecimalTargets.cmake")
check_required_components(UDecimal)
]])
configure_package_config_file(
    "${_udec_cfg_in}"
    "${CMAKE_CURRENT_BINARY_DIR}/UDecimalConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/UDecimal
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/UDecimalConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
    ARCH_INDEPENDENT
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/UDecimalConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/UDecimalConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/UDecimal
)
