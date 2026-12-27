cmake_minimum_required(VERSION 3.20)

project(UDecimal
    VERSION 1.0.0
    DESCRIPTION "Compact base-100 rolling fixed-point decimal with optional exact rational, AVX-512, and CUDA backends"
    LANGUAGES CXX
)

# Acceleration backends enabled by default (with runtime CPUID+XGETBV scalar fallback
# on x86-64 CPUs without AVX-512, and graceful CPU fallback if CUDA is unavailable).
option(UDEC_AVX512 "Enable AVX-512 inline-asm / intrinsics backend for UDecimal<2, 2>" ON)
option(UDEC_CUDA   "Enable CUDA kernels and GPU parity harness" ON)
option(UDEC_BUILD_TESTS "Build udecimal_battery and udecimal_captcha_demo executables" ON)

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

if(UDEC_AVX512 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    target_compile_definitions(udecimal INTERFACE UDEC_ENABLE_AVX512=1)
    if(MSVC)
        # Intentionally do NOT pass global /arch:AVX512: MSVC emits _mm512 intrinsics
        # inside __declspec(noinline) runtime-gated kernels without allowing EVEX codegen
        # in caller code, so binaries run safely on non-AVX-512 CPUs (no 0xC000001D crash).
        message(STATUS "UDecimal: AVX-512 ENABLED (MSVC x64 _mm512 intrinsics, no global /arch:AVX512, runtime CPUID+XGETBV gated)")
    else()
        message(STATUS "UDecimal: AVX-512 ENABLED (x86-64 AT&T inline asm ZMM, runtime CPUID+XGETBV gated)")
    endif()
elseif(UDEC_AVX512)
    message(STATUS "UDecimal: AVX-512 requested, but target '${CMAKE_SYSTEM_PROCESSOR}' (${CMAKE_SIZEOF_VOID_P}-byte ptr) is not x86-64 - using portable scalar C++")
else()
    message(STATUS "UDecimal: AVX-512 OFF (portable scalar C++ backend)")
endif()

if(UDEC_BUILD_TESTS)
    add_executable(udecimal_battery src/udecimal_battery.cpp)
    target_link_libraries(udecimal_battery PRIVATE udecimal)
    if(MSVC)
        target_compile_options(udecimal_battery PRIVATE /W4 /EHsc)
    else()
        target_compile_options(udecimal_battery PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    add_executable(udecimal_captcha_demo src/udecimal_captcha_demo.cpp)
    target_link_libraries(udecimal_captcha_demo PRIVATE udecimal)
    if(MSVC)
        target_compile_options(udecimal_captcha_demo PRIVATE /W4 /EHsc)
    else()
        target_compile_options(udecimal_captcha_demo PRIVATE -Wall -Wextra -Wpedantic)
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
    endif()
    if(UDEC_CUDA_ACTIVE)
        add_test(NAME udecimal_cuda_parity COMMAND udecimal_cuda_parity)
    endif()
endif()

# ---------- Install & CMake Package Config Export ----------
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
file(WRITE "${_udec_cfg_in}" "@PACKAGE_INIT@\ninclude(\"${CMAKE_CURRENT_LIST_DIR}/UDecimalTargets.cmake\")\ncheck_required_components(UDecimal)\n")
configure_package_config_file(
    "${_udec_cfg_in}"
    "${CMAKE_CURRENT_BINARY_DIR}/UDecimalConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/UDecimal
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/UDecimalConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/UDecimalConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/UDecimalConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/UDecimal
)
