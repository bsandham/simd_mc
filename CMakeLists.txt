cmake_minimum_required(VERSION 3.25)
project(simd_mc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
add_library(simd_mc INTERFACE)
option(SIMD_MC_ENABLE_OPENMP "Enable OpenMP pricing workers" ON)
if(SIMD_MC_ENABLE_OPENMP)
    find_package(OpenMP COMPONENTS CXX)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(simd_mc INTERFACE OpenMP::OpenMP_CXX)
    endif()
endif()
target_include_directories(simd_mc INTERFACE src/)
target_compile_options(simd_mc INTERFACE
    -O3
    -march=native
    -ffast-math
    -Wall -Wextra -Wpedantic
    -std=c++23
)

add_executable(main src/main.cpp)
target_link_libraries(main PRIVATE simd_mc)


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
enable_testing()
add_executable(test_vanilla src/tests/test_vanilla.cpp )
target_link_libraries(test_vanilla PRIVATE simd_mc)
add_test(NAME vanilla_convergence COMMAND test_vanilla)
add_executable(test_barrier src/tests/test_barrier.cpp )
target_link_libraries(test_barrier PRIVATE simd_mc)
add_test(NAME barrier_convergence COMMAND test_barrier)
add_executable(test_engine_invariants src/tests/test_engine_invariants.cpp)
target_link_libraries(test_engine_invariants PRIVATE simd_mc)
add_test(NAME engine_invariants COMMAND test_engine_invariants)
add_executable(test_batch src/tests/test_batch.cpp)
target_link_libraries(test_batch PRIVATE simd_mc)
add_test(NAME batch_pricing COMMAND test_batch)
add_executable(test_conditional src/tests/test_conditional.cpp)
target_link_libraries(test_conditional PRIVATE simd_mc)
add_test(NAME conditional_final_step COMMAND test_conditional)
add_executable(test_analytic src/tests/test_analytic.cpp)
target_link_libraries(test_analytic PRIVATE simd_mc)
add_test(NAME analytic_closed_form COMMAND test_analytic)

# Three of these tests assert(); Release adds -DNDEBUG which would turn them into no-ops.
foreach(test_target test_vanilla test_barrier test_engine_invariants test_batch test_conditional test_analytic)
    target_compile_options(${test_target} PRIVATE -UNDEBUG)
endforeach()

# Compile the wider ISA without executing instructions unsupported by this host.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND
   CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|X86_64)$")
    add_test(NAME avx512_compile COMMAND "${CMAKE_CXX_COMPILER}"
        -std=c++23 -O3 -march=skylake-avx512 -fsyntax-only
        -I "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/tests/test_engine_invariants.cpp")
endif()
