cmake_minimum_required(VERSION 3.25)
project(simd_mc VERSION 0.6.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
find_package(simd_mc_sobol 0.5.0 CONFIG REQUIRED)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
add_library(simd_mc INTERFACE)
add_library(simd_mc::simd_mc ALIAS simd_mc)
target_compile_features(simd_mc INTERFACE cxx_std_23)
target_link_libraries(simd_mc INTERFACE simd_mc_sobol::simd_mc_sobol)
if(DEFINED SIMD_MC_ENABLE_OPENMP AND NOT SIMD_MC_ENABLE_OPENMP)
    message(FATAL_ERROR "simd_mc requires OpenMP. Remove -DSIMD_MC_ENABLE_OPENMP=OFF.")
endif()
find_package(OpenMP REQUIRED COMPONENTS CXX)
target_link_libraries(simd_mc INTERFACE OpenMP::OpenMP_CXX)
target_include_directories(simd_mc INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_options(simd_mc INTERFACE
    $<BUILD_INTERFACE:-O3;-march=native;-ffast-math;-Wall;-Wextra;-Wpedantic;-std=c++23>
)

install(TARGETS simd_mc EXPORT simd_mcTargets)
install(DIRECTORY src/simd_mc DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/simd_mc)
install(EXPORT simd_mcTargets NAMESPACE simd_mc::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/simd_mc)
configure_package_config_file(cmake/simd_mcConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/simd_mcConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/simd_mc)
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/simd_mcConfigVersion.cmake
    COMPATIBILITY SameMinorVersion
    ARCH_INDEPENDENT)
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/simd_mcConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/simd_mcConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/simd_mc)

add_executable(main src/main.cpp)
target_link_libraries(main PRIVATE simd_mc)

# Vectorised structured pricing demo: simd::price_phoenix / simd::price_rainbow.
# Compiled to assembly in CI to verify no scalar libm calls survive.
add_executable(structured_simd examples/structured_simd.cpp)
target_link_libraries(structured_simd PRIVATE simd_mc)


add_executable(basic_barrier benchmarks/basic_barrier.cpp )
target_link_libraries(basic_barrier PRIVATE simd_mc)
add_executable(benchmark_crossover benchmarks/benchmark_crossover.cpp )
target_link_libraries(benchmark_crossover PRIVATE simd_mc)
add_executable(benchmark_threshold benchmarks/benchmark_threshold.cpp)
target_link_libraries(benchmark_threshold PRIVATE simd_mc)
add_executable(benchmark_optimisations benchmarks/benchmark_optimisations.cpp)
target_link_libraries(benchmark_optimisations PRIVATE simd_mc)
add_executable(benchmark_sustained benchmarks/benchmark_sustained.cpp)
target_link_libraries(benchmark_sustained PRIVATE simd_mc)
add_executable(benchmark_structured_simd benchmarks/benchmark_structured_simd.cpp)
target_link_libraries(benchmark_structured_simd PRIVATE simd_mc)
enable_testing()
add_executable(test_vanilla src/tests/test_vanilla.cpp )
target_link_libraries(test_vanilla PRIVATE simd_mc)
add_test(NAME vanilla_convergence COMMAND test_vanilla)
add_executable(test_barrier src/tests/test_barrier.cpp )
target_link_libraries(test_barrier PRIVATE simd_mc)
add_test(NAME barrier_convergence COMMAND test_barrier)
add_executable(test_knock_in src/tests/test_knock_in.cpp)
target_link_libraries(test_knock_in PRIVATE simd_mc)
add_test(NAME knock_in_parity COMMAND test_knock_in)
add_executable(test_engine_invariants src/tests/test_engine_invariants.cpp)
target_link_libraries(test_engine_invariants PRIVATE simd_mc)
add_test(NAME engine_invariants COMMAND test_engine_invariants)
add_executable(test_batch src/tests/test_batch.cpp)
target_link_libraries(test_batch PRIVATE simd_mc)
add_test(NAME batch_pricing COMMAND test_batch)
add_executable(test_conditional src/tests/test_conditional.cpp)
target_link_libraries(test_conditional PRIVATE simd_mc)
add_test(NAME conditional_final_step COMMAND test_conditional)
add_executable(test_american src/tests/test_american.cpp)
target_link_libraries(test_american PRIVATE simd_mc)
add_test(NAME american_lattice COMMAND test_american)

add_executable(test_analytic src/tests/test_analytic.cpp)
target_link_libraries(test_analytic PRIVATE simd_mc)
add_test(NAME analytic_closed_form COMMAND test_analytic)

add_executable(test_structured src/tests/test_structured.cpp)
target_link_libraries(test_structured PRIVATE simd_mc)
add_test(NAME structured_products COMMAND test_structured)

add_executable(test_structured_simd src/tests/test_structured_simd.cpp)
target_link_libraries(test_structured_simd PRIVATE simd_mc)
add_test(NAME structured_simd COMMAND test_structured_simd)

add_executable(test_sobol src/tests/test_sobol.cpp)
target_link_libraries(test_sobol PRIVATE simd_mc)
add_test(NAME sobol_rng COMMAND test_sobol)

add_executable(test_simd_kernels src/tests/test_simd_kernels.cpp)
target_link_libraries(test_simd_kernels PRIVATE simd_mc)
add_test(NAME simd_kernels COMMAND test_simd_kernels)

# Exercise the same SIMD pricing and RNG paths at the four-lane SSE2 baseline.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND
   CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64)$")
    add_executable(test_engine_invariants_sse2 src/tests/test_engine_invariants.cpp)
    target_include_directories(test_engine_invariants_sse2 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(test_engine_invariants_sse2 PRIVATE simd_mc_sobol::simd_mc_sobol OpenMP::OpenMP_CXX)
    target_compile_options(test_engine_invariants_sse2 PRIVATE -O3 -march=x86-64 -ffast-math -UNDEBUG)
    add_test(NAME engine_invariants_sse2 COMMAND test_engine_invariants_sse2)
    add_executable(test_batch_sse2 src/tests/test_batch.cpp)
    target_include_directories(test_batch_sse2 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(test_batch_sse2 PRIVATE simd_mc_sobol::simd_mc_sobol OpenMP::OpenMP_CXX)
    target_compile_options(test_batch_sse2 PRIVATE -O3 -march=x86-64 -ffast-math -UNDEBUG)
    add_test(NAME batch_pricing_sse2 COMMAND test_batch_sse2)
    add_executable(test_sobol_sse2 src/tests/test_sobol.cpp)
    target_include_directories(test_sobol_sse2 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(test_sobol_sse2 PRIVATE simd_mc_sobol::simd_mc_sobol OpenMP::OpenMP_CXX)
    target_compile_options(test_sobol_sse2 PRIVATE -O3 -march=x86-64 -ffast-math -UNDEBUG)
    add_test(NAME sobol_rng_sse2 COMMAND test_sobol_sse2)
    add_executable(test_american_sse2 src/tests/test_american.cpp)
    target_include_directories(test_american_sse2 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(test_american_sse2 PRIVATE simd_mc_sobol::simd_mc_sobol OpenMP::OpenMP_CXX)
    target_compile_options(test_american_sse2 PRIVATE -O3 -march=x86-64 -ffast-math -UNDEBUG)
    add_test(NAME american_lattice_sse2 COMMAND test_american_sse2)
    add_executable(test_structured_simd_sse2 src/tests/test_structured_simd.cpp)
    target_include_directories(test_structured_simd_sse2 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(test_structured_simd_sse2 PRIVATE simd_mc_sobol::simd_mc_sobol OpenMP::OpenMP_CXX)
    target_compile_options(test_structured_simd_sse2 PRIVATE -O3 -march=x86-64 -ffast-math -UNDEBUG)
    add_test(NAME structured_simd_sse2 COMMAND test_structured_simd_sse2)
endif()

# These tests assert(); Release adds -DNDEBUG which would turn them into no-ops.
foreach(test_target test_american test_vanilla test_barrier test_knock_in test_engine_invariants test_batch test_conditional test_analytic test_structured test_structured_simd test_sobol test_simd_kernels)
    target_compile_options(${test_target} PRIVATE -UNDEBUG)
endforeach()

# Compile the wider ISA without executing instructions unsupported by this host.
# This must be a real compile (-c), not -fsyntax-only: the latter parses the
# templates without instantiating them, so a missing 16-lane implementation
# would pass unnoticed.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND
   CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64)$")
    set(SOBOL_INCLUDE_FLAGS "-I$<JOIN:$<TARGET_PROPERTY:simd_mc_sobol::simd_mc_sobol,INTERFACE_INCLUDE_DIRECTORIES>,;-I>")
    add_test(NAME american_avx512_compile COMMAND "${CMAKE_CXX_COMPILER}"
        -std=c++23 -O3 -march=skylake-avx512 -fopenmp -c
        -I "${CMAKE_CURRENT_SOURCE_DIR}/src" "${SOBOL_INCLUDE_FLAGS}"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/tests/test_american.cpp"
        -o "${CMAKE_CURRENT_BINARY_DIR}/american_avx512_compile.o" COMMAND_EXPAND_LISTS)
    add_test(NAME batch_avx512_compile COMMAND "${CMAKE_CXX_COMPILER}"
        -std=c++23 -O3 -march=skylake-avx512 -fopenmp -ffast-math -c
        -I "${CMAKE_CURRENT_SOURCE_DIR}/src" "${SOBOL_INCLUDE_FLAGS}"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/tests/test_batch.cpp"
        -o "${CMAKE_CURRENT_BINARY_DIR}/batch_avx512_compile.o" COMMAND_EXPAND_LISTS)
    add_test(NAME structured_avx512_compile COMMAND "${CMAKE_CXX_COMPILER}"
        -std=c++23 -O3 -march=skylake-avx512 -fopenmp -ffast-math -c
        -I "${CMAKE_CURRENT_SOURCE_DIR}/src" "${SOBOL_INCLUDE_FLAGS}"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/tests/test_structured_simd.cpp"
        -o "${CMAKE_CURRENT_BINARY_DIR}/structured_avx512_compile.o" COMMAND_EXPAND_LISTS)
    add_test(NAME avx512_compile COMMAND "${CMAKE_CXX_COMPILER}"
        -std=c++23 -O3 -march=skylake-avx512 -fopenmp -c
        -I "${CMAKE_CURRENT_SOURCE_DIR}/src" "${SOBOL_INCLUDE_FLAGS}"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/tests/test_engine_invariants.cpp"
        -o "${CMAKE_CURRENT_BINARY_DIR}/avx512_compile.o" COMMAND_EXPAND_LISTS)
endif()

add_executable(test_lifecycle src/tests/test_lifecycle.cpp)
target_link_libraries(test_lifecycle PRIVATE simd_mc)
target_compile_options(test_lifecycle PRIVATE -UNDEBUG)
add_test(NAME phoenix_lifecycle COMMAND test_lifecycle)
